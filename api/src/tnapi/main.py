"""Then & Now API — sample gallery, photo upload, location guess (VLM), hybrid pose."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import time
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import (
    APIRouter,
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Path as PathParam,
    Request,
    UploadFile,
)
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError
from thennow import icefront
from thennow import locate as vlm
from thennow.camera import Pose
from thennow.pose import ClickInput, PoseEngine, PoseError, station_key

from .config import Settings
from .limits import (
    DAY_S,
    Busy,
    DailyBudget,
    Gate,
    RateLimiter,
    client_ip,
    parse_networks,
)
from .models import (
    HTTP_URL_RE,
    ClicksRequest,
    GalleryDetail,
    GalleryItem,
    Health,
    IceFrontOut,
    LocateOut,
    PhotoOut,
    PoseRequest,
    PoseResult,
    RenderRequest,
    RenderResult,
    RetreatRequest,
    RetreatResult,
    StabilityResult,
)
from .storage import (
    StoredPhoto,
    UploadRejected,
    get_photo,
    ice_front_calls,
    purge_expired,
    save_clicked_pin,
    save_locate,
    save_stability,
    stability_calls,
    update_meta,
    save_upload,
)

log = logging.getLogger("tnapi")

PhotoId = Annotated[str, PathParam(pattern=r"^[0-9a-f]{32}$")]
GalleryId = Annotated[str, PathParam(pattern=r"^[a-z0-9_]{1,64}$")]
POSE_RETRY_AFTER_S = 10
LOCATE_RETRY_AFTER_S = 15
RENDER_RETRY_AFTER_S = 10
# file responses: no MIME sniffing, no caching (they are overwritten per photo)
FILE_HEADERS = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}


def _too_many(detail: str, retry_after: int) -> HTTPException:
    return HTTPException(429, detail, headers={"Retry-After": str(retry_after)})


async def _cleanup_loop(s: Settings) -> None:
    while True:
        await asyncio.sleep(s.cleanup_interval_s)
        try:
            n = await asyncio.to_thread(
                purge_expired, s.uploads_dir, s.upload_ttl_hours * 3600
            )
        except OSError:
            log.exception("periodic upload cleanup failed")
            continue
        if n:
            log.info("removed %d expired uploads", n)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    s: Settings = app.state.settings
    s.uploads_dir.mkdir(parents=True, exist_ok=True)
    n = await asyncio.to_thread(purge_expired, s.uploads_dir, s.upload_ttl_hours * 3600)
    if n:
        log.info("removed %d expired uploads at startup", n)
    app.state.engine = PoseEngine(s.data_dir, pano_cache_max=s.pano_cache_max)
    app.state.pose_gate = Gate(
        s.max_concurrent_pose, s.pose_max_queue, POSE_RETRY_AFTER_S
    )
    # retreat runs inside the pose gate but may hold at most all slots but one, so a pose
    # request always finds a free slot (with a single slot, retreat and pose share it)
    app.state.retreat_gate = Gate(
        max(1, s.max_concurrent_pose - 1), s.pose_max_queue, POSE_RETRY_AFTER_S
    )
    # pin-stability checks (~30 s each, `stability_workers` threads) have their own gate, so they
    # neither hold a pose slot nor block /retreat
    app.state.stability_gate = Gate(1, s.stability_max_queue, POSE_RETRY_AFTER_S)
    app.state.stability_inflight = {}  # (photo_id, station key) → asyncio.Event
    app.state.stability_budget = DailyBudget(s.stability_daily_budget)
    # render has its own gate (it does not take pose slots): 1 running + 2 queued by default
    app.state.render_gate = Gate(
        s.max_concurrent_render, s.render_max_queue, RENDER_RETRY_AFTER_S
    )
    app.state.locate_gate = Gate(s.max_concurrent_locate, 0, LOCATE_RETRY_AFTER_S)
    app.state.locate_inflight = {}  # photo_id → owner token
    app.state.ice_front_inflight = {}
    app.state.vlm_budget = DailyBudget(s.vlm_daily_budget)
    app.state.limiter = RateLimiter(s.rate_max_keys)
    app.state.trusted_proxies = parse_networks(s.trusted_proxies)
    cleaner = None
    if s.upload_ttl_hours > 0 and s.cleanup_interval_s > 0:
        cleaner = asyncio.create_task(_cleanup_loop(s))
    yield
    if cleaner is not None:
        cleaner.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await cleaner


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_engine(request: Request) -> PoseEngine:
    return request.app.state.engine


SettingsDep = Annotated[Settings, Depends(get_settings)]
EngineDep = Annotated[PoseEngine, Depends(get_engine)]


def rate_limit(bucket: str, setting: str) -> Any:
    """Per-client-IP limit; behind a reverse proxy set TN_TRUST_PROXY / TN_TRUSTED_PROXIES."""

    def check(request: Request) -> None:
        s: Settings = request.app.state.settings
        client = client_ip(
            request.client.host if request.client else None,
            request.headers.getlist("x-forwarded-for"),
            s.trust_proxy,
            request.app.state.trusted_proxies,
        )
        try:
            request.app.state.limiter.hit(bucket, client, getattr(s, setting))
        except Busy as e:
            raise _too_many("Too many requests; please slow down", e.retry_after) from e

    return Depends(check)


def photo_or_404(photo_id: PhotoId, settings: SettingsDep) -> StoredPhoto:
    p = get_photo(settings.uploads_dir, photo_id)
    if p is None:
        raise HTTPException(404, "Photo not found")
    return p


PhotoDep = Annotated[StoredPhoto, Depends(photo_or_404)]

# -- gallery ----------------------------------------------------------------------------
gallery = APIRouter(prefix="/api/gallery", tags=["gallery"])


def _http_url(doc: dict[str, Any], key: str) -> str | None:
    """`doc[key]` if it is an http(s) URL; otherwise None (logged when a value was present)."""
    v = doc.get(key)
    if isinstance(v, str) and HTTP_URL_RE.match(v):
        return v
    if v not in (None, ""):
        log.warning("gallery item %s: ignoring non-http(s) %s", doc.get("id"), key)
    return None


def _gallery_item(request: Request, doc: dict[str, Any]) -> dict[str, Any]:
    url = request.url_for
    return {
        "id": doc["id"],
        "glacier": doc["glacier"],
        "year_then": doc["year_then"],
        "year_now": doc["year_now"],
        "then_url": str(url("gallery_files", path=doc["then_file"])),
        "now_url": str(url("gallery_files", path=doc["now_file"])),
        "credit": doc["credit"],
        # a missing/invalid rights_url fails validation, so the item is skipped (attribution)
        "rights_url": _http_url(doc, "rights_url"),
        "source_url": _http_url(doc, "source_url"),
        "station": doc["station"],
    }


def _gallery_render(
    request: Request, r: dict[str, Any] | None
) -> dict[str, Any] | None:
    """Precomputed render of a gallery item (files under /files/gallery), or None."""
    if r is None:
        return None
    url = request.url_for
    return {"render_url": str(url("gallery_files", path=r["file"])),
            "outline_url": str(url("gallery_files", path=r["outline_file"])),
            "width": r["width"], "height": r["height"], "imagery": r["imagery"],
            "alignment": r["alignment"]}  # fmt: skip


_BAD_DOC = (
    OSError,
    ValueError,
    KeyError,
    TypeError,
)  # ValueError covers JSON/Pydantic errors


def _read_item(request: Request, f: Path, with_pose: bool) -> GalleryItem | None:
    """Gallery item from one JSON file, or None (logged) when the file is broken/incomplete."""
    try:
        doc = json.loads(f.read_text())
        item = _gallery_item(request, doc)
        if not with_pose:
            return GalleryItem(**item)
        overlay = str(request.url_for("gallery_files", path=doc["overlay_file"]))
        return GalleryDetail(**item, pose={**doc["pose"], "overlay_url": overlay},
                             retreat=doc.get("retreat"),
                             render=_gallery_render(request, doc.get("render")))  # fmt: skip
    except (*_BAD_DOC, ValidationError) as e:
        log.warning("skipping invalid gallery file %s: %s", f.name, e)
        return None


@gallery.get("")
def list_gallery(request: Request, settings: SettingsDep) -> list[GalleryItem]:
    d = settings.gallery_dir
    if not d.is_dir():
        return []
    items = (_read_item(request, f, False) for f in sorted(d.glob("*.json")))
    return [i for i in items if i is not None]


@gallery.get("/{gallery_id}")
def gallery_detail(
    request: Request, gallery_id: GalleryId, settings: SettingsDep
) -> GalleryDetail:
    f = settings.gallery_dir / f"{gallery_id}.json"
    item = _read_item(request, f, True) if f.is_file() else None
    if not isinstance(item, GalleryDetail):
        raise HTTPException(404, "Gallery item not found")
    return item


# -- uploaded photos --------------------------------------------------------------------
photos = APIRouter(prefix="/api/photos", tags=["photos"])


def _photo_out(request: Request, p: StoredPhoto) -> PhotoOut:
    url = str(request.url_for("photo_image", photo_id=p.photo_id))
    return PhotoOut(photo_id=p.photo_id, width=p.width, height=p.height, image_url=url)


@photos.post(
    "", status_code=201, dependencies=[rate_limit("upload", "rate_upload_per_min")]
)
async def upload_photo(
    request: Request,
    settings: SettingsDep,
    file: Annotated[UploadFile, File(description="JPEG/PNG/TIFF ≤ 20 MB")],
    caption: Annotated[str | None, Form(max_length=2000)] = None,
) -> PhotoOut:
    data = await file.read(settings.max_upload_bytes + 1)
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(413, "File exceeds the 20 MB limit")
    if not data:
        raise HTTPException(422, "File is empty")
    try:
        p = await asyncio.to_thread(
            save_upload, settings.uploads_dir, data, caption, settings.max_pixels
        )
    except UploadRejected as e:
        raise HTTPException(e.status, e.detail) from e
    return _photo_out(request, p)


@photos.get("/{photo_id}/image", name="photo_image", response_class=FileResponse)
def photo_image(photo: PhotoDep) -> FileResponse:
    return FileResponse(photo.image, media_type="image/jpeg")


@photos.get(
    "/{photo_id}/overlay.png", name="photo_overlay", response_class=FileResponse
)
def photo_overlay(photo: PhotoDep) -> FileResponse:
    if not photo.overlay.is_file():
        raise HTTPException(404, "Overlay not available yet; call /pose first")
    return FileResponse(photo.overlay, media_type="image/png",
                        headers={"Cache-Control": "no-store"})  # fmt: skip


# A failed lookup may be retried once: at most this many VLM calls per photo.
MAX_LOCATE_ATTEMPTS = 2
LOCATE_RETRY_MSG = (
    "Location lookup failed; retry once, or place the camera pin on the map manually"
)
LOCATE_FINAL_MSG = "Location lookup is unavailable for this photo; place the camera pin on the map manually"


def _attempts(doc: dict[str, Any] | None) -> int:
    if doc is None:
        return 0
    n = doc.get("attempts", 1)
    return n if isinstance(n, int) and n > 0 else 1


def _locate_final(doc: dict[str, Any] | None) -> bool:
    """True when the cached outcome must be served without calling the VLM again."""
    if doc is None:
        return False
    return doc.get("status") == "ok" or _attempts(doc) >= MAX_LOCATE_ATTEMPTS


def _locate_out(doc: dict[str, Any]) -> LocateOut:
    if doc.get("status") != "ok":
        final = _attempts(doc) >= MAX_LOCATE_ATTEMPTS
        raise HTTPException(502, LOCATE_FINAL_MSG if final else LOCATE_RETRY_MSG)
    return LocateOut(status="ok", lat=doc["lat"], lon=doc["lon"], radius_km=doc["radius_km"],
                     place_names=doc["place_names"], confidence=doc["confidence"])  # fmt: skip


def _call_vlm(photo: StoredPhoto, prior_attempts: int) -> dict[str, Any] | None:
    """One VLM call. Success is cached for good; a failure records the attempt count."""
    try:
        ans = vlm.locate(photo.image, photo.caption)
    except Exception:  # network/API/answer-format errors: logged, counted as an attempt
        log.exception("VLM locate failed for photo %s", photo.photo_id)
        doc: dict[str, Any] = {"status": "error", "attempts": prior_attempts + 1}
    else:
        if ans is None:  # key removed between checks → skipped, nothing to cache
            return None
        doc = {"status": "ok", **{k: ans[k] for k in
               ("lat", "lon", "radius_km", "place_names", "confidence")}}  # fmt: skip
    save_locate(photo, doc)
    return doc


@photos.post(
    "/{photo_id}/locate", dependencies=[rate_limit("locate", "rate_locate_per_min")]
)
async def locate_photo(
    request: Request, photo: PhotoDep, settings: SettingsDep
) -> LocateOut:
    if photo.locate is not None and _locate_final(photo.locate):
        return _locate_out(photo.locate)
    if vlm.api_key() is None:
        return LocateOut(status="skipped")
    st = request.app.state
    budget: DailyBudget = st.vlm_budget
    if budget.exhausted():
        raise _too_many(VLM_BUDGET_MSG, budget.retry_after())
    with _inflight(st.locate_inflight, photo.photo_id,
                   "A location lookup for this photo is already running"):  # fmt: skip
        gate: Gate = st.locate_gate
        try:
            await gate.acquire()
        except Busy as e:
            raise _too_many(
                "Location service is busy; retry shortly", e.retry_after
            ) from e
        try:
            fresh = get_photo(settings.uploads_dir, photo.photo_id)
            cached = fresh.locate if fresh is not None else photo.locate
            if _locate_final(cached):
                doc: dict[str, Any] | None = cached
            elif not budget.take():
                raise _too_many(VLM_BUDGET_MSG, budget.retry_after())
            else:
                doc = await asyncio.to_thread(_call_vlm, photo, _attempts(cached))
        finally:
            gate.release()
    return LocateOut(status="skipped") if doc is None else _locate_out(doc)


VLM_BUDGET_MSG = (
    "Daily AI lookup budget is used up; try again tomorrow or continue manually"
)


@contextlib.contextmanager
def _inflight(marks: dict[str, object], photo_id: str, busy_msg: str) -> Iterator[None]:
    """Claim the per-photo in-flight mark atomically (no await between check and claim, before
    waiting for the gate); only the owner removes it."""
    if photo_id in marks:
        raise _too_many(busy_msg, LOCATE_RETRY_AFTER_S)
    token = object()
    marks[photo_id] = token
    try:
        yield
    finally:
        if marks.get(photo_id) is token:
            del marks[photo_id]


def _auto_suggest(s: Settings) -> bool:
    """`auto_suggest_enabled` from the eval gate file; False when missing or unreadable."""
    try:
        doc = json.loads(s.ice_front_gate_file.read_text())
    except FileNotFoundError:
        return False
    except (OSError, ValueError) as e:
        log.warning("ignoring unreadable ice-front gate file: %s", e)
        return False
    return isinstance(doc, dict) and doc.get("auto_suggest_enabled") is True


ICE_FRONT_STATUSES = {"ok", "not_visible", "invalid", "failed", "skipped"}
# cached for good; `failed` (transient) and `skipped` are not, so the user can ask again
# while the per-photo call counter (meta.json `ice_front_calls`) still allows it
ICE_FRONT_CACHED = {"ok", "not_visible", "invalid"}
ICE_FRONT_REASONS = {"no_api_key", "vlm_budget_exhausted", "photo_limit_reached"}


def _ice_front_out(
    photo: StoredPhoto, doc: dict[str, Any], s: Settings, calls: int
) -> IceFrontOut:
    status = doc.get("status", "failed")  # older/partial cache entries
    if status not in ICE_FRONT_STATUSES:
        status = "failed"
    reason = doc.get("reason") if doc.get("reason") in ICE_FRONT_REASONS else None
    ok = status == "ok"
    retry = (status == "failed" and calls < icefront.MAX_ATTEMPTS) or (
        reason == "vlm_budget_exhausted")  # fmt: skip
    return IceFrontOut(
        status=status, points_px=(doc.get("points_px") or []) if ok else [],
        points_norm=(doc.get("points_norm") or []) if ok else [], width=photo.width,
        height=photo.height, confidence=doc.get("confidence"), note=doc.get("note"),
        model=doc.get("model"), vlm_calls=calls, reason=reason, retry_allowed=retry,
        auto_suggest=_auto_suggest(s),
    )  # fmt: skip


def _limit_reached() -> dict[str, Any]:
    return {"status": "failed", "reason": "photo_limit_reached"}


def _suggest_ice_front(
    photo: StoredPhoto, budget: DailyBudget
) -> tuple[dict[str, Any], int]:
    """≤ 2 VLM calls per photo in total: every call is reserved first, atomically under the
    meta.json lock (per-photo counter, then the global daily budget). Returns (doc, calls)."""

    def take(m: dict[str, Any]) -> str | None:
        n = ice_front_calls(m)
        if n >= icefront.MAX_ATTEMPTS:
            return "photo_limit_reached"
        if not budget.take():
            return "vlm_budget_exhausted"
        m["ice_front_calls"] = n + 1
        return None

    doc = icefront.suggest_ice_front(
        photo.image, reserve=lambda: update_meta(photo, take)
    )
    if (
        doc.get("reason") == "photo_limit_reached"
    ):  # spent by an earlier/parallel request
        doc = _limit_reached()

    def finish(m: dict[str, Any]) -> int:
        if doc["status"] in ICE_FRONT_CACHED:
            m["ice_front"] = doc
        return ice_front_calls(m)

    return doc, update_meta(photo, finish)


@photos.post(
    "/{photo_id}/ice-front",
    dependencies=[rate_limit("ice_front", "rate_ice_front_per_min")],
)
async def photo_ice_front(
    request: Request, photo: PhotoDep, settings: SettingsDep
) -> IceFrontOut:
    calls = photo.ice_front_calls
    if photo.ice_front is not None:
        return _ice_front_out(photo, photo.ice_front, settings, calls)
    if vlm.api_key() is None:
        return _ice_front_out(photo, {"status": "skipped", "reason": "no_api_key"},
                              settings, calls)  # fmt: skip
    if calls >= icefront.MAX_ATTEMPTS:
        return _ice_front_out(photo, _limit_reached(), settings, calls)
    st = request.app.state
    budget: DailyBudget = st.vlm_budget
    if budget.exhausted():
        return _ice_front_out(photo, {"status": "skipped", "reason": "vlm_budget_exhausted"},
                              settings, calls)  # fmt: skip
    with _inflight(st.ice_front_inflight, photo.photo_id,
                   "An ice-front suggestion for this photo is already running"):  # fmt: skip
        gate: Gate = st.locate_gate  # shares the VLM concurrency with /locate
        try:
            await gate.acquire()
        except Busy as e:
            raise _too_many(
                "Suggestion service is busy; retry shortly", e.retry_after
            ) from e
        try:
            fresh = get_photo(settings.uploads_dir, photo.photo_id) or photo
            if fresh.ice_front is not None:  # finished by a request that held the gate
                doc, calls = fresh.ice_front, fresh.ice_front_calls
            else:
                doc, calls = await asyncio.to_thread(_suggest_ice_front, fresh, budget)
        finally:
            gate.release()
    return _ice_front_out(photo, doc, settings, calls)


def _release_when_done(*gates: Gate) -> Callable[[asyncio.Future[Any]], None]:
    def done(t: asyncio.Future[Any]) -> None:
        for g in gates:
            g.release()
        if not t.cancelled() and t.exception() is not None:
            log.debug("pose task ended with %r", t.exception())

    return done


async def _run_pose(
    request: Request, photo: StoredPhoto, fn: Callable[[], dict[str, Any]]
) -> PoseResult:
    s: Settings = request.app.state.settings
    res = await _run_gated(request, photo, fn, s.pose_timeout_s, "Pose estimation")
    url = request.url_for("photo_overlay", photo_id=photo.photo_id)
    return PoseResult(**res, overlay_url=f"{url}?v={int(time.time() * 1000)}")


async def _acquire(gates: list[Gate]) -> None:
    """Acquire `gates` in order; on `Busy` the ones already held are released again."""
    held: list[Gate] = []
    try:
        for g in gates:
            await g.acquire()  # waiting here does not count towards the timeout
            held.append(g)
    except BaseException:
        for g in held:
            g.release()
        raise


async def _run_gated(
    request: Request,
    photo: StoredPhoto,
    fn: Callable[[], dict[str, Any]],
    timeout_s: float,
    what: str,
    extra_gate: Gate | None = None,
    pose_gate: bool = True,
    service: str = "Pose",
) -> dict[str, Any]:
    """Run DEM work `fn` in a worker thread behind the shared pose gate (queue → 429; an
    optional `extra_gate` is taken first; `pose_gate=False` uses only `extra_gate`), with
    `timeout_s` (504 "`what` exceeded …") and the generic error mapping (422/503)."""
    shared = request.app.state.pose_gate if pose_gate else None
    gates = [g for g in (extra_gate, shared) if g is not None]
    try:
        await _acquire(gates)
    except Busy as e:
        raise _too_many(
            f"{service} service is busy; retry shortly", e.retry_after
        ) from e
    # the slots are held until the worker thread really finishes, even after a timeout
    task = asyncio.ensure_future(asyncio.to_thread(fn))
    task.add_done_callback(_release_when_done(*gates))
    done, _ = await asyncio.wait({task}, timeout=timeout_s)
    if not done:
        log.warning("%s for photo %s exceeded %.0f s", what, photo.photo_id, timeout_s)
        raise HTTPException(504, f"{what} exceeded {timeout_s:.0f} s")
    try:
        res = task.result()
    except PoseError as e:
        raise HTTPException(422, str(e)) from e
    except RuntimeError as e:  # e.g. DEM cache missing on the server
        log.error("%s service unavailable: %s", service.lower(), e)
        raise HTTPException(503, f"{service} service is temporarily unavailable") from e
    return res


def _cached_stability(
    photo: StoredPhoto, lat: float, lon: float
) -> dict[str, Any] | None:
    """Pin-stability result cached in meta.json for the snapped station of (lat, lon). An entry
    of an older or damaged shape counts as a miss (computed again), not as an error."""
    hit = (photo.stability or {}).get(station_key(lat, lon))
    if not isinstance(hit, dict):
        return None
    try:
        StabilityResult.model_validate(hit)
    except ValidationError:
        log.info("ignoring stale stability cache entry of photo %s", photo.photo_id)
        return None
    return hit


class _StabilityQuota(Exception):
    def __init__(self, detail: str, retry_after: int):
        super().__init__(detail)
        self.detail = detail
        self.retry_after = retry_after


def _stability_out(doc: dict[str, Any], cached: bool) -> StabilityResult:
    return StabilityResult.model_validate(doc | {"cached": cached})


@photos.post("/{photo_id}/pose", dependencies=[rate_limit("pose", "rate_pose_per_min")])
async def pose_auto(
    request: Request, photo: PhotoDep, engine: EngineDep, body: PoseRequest
) -> PoseResult:
    def work() -> dict[str, Any]:
        res = engine.pose_auto(
            photo.photo_id, photo.load_rgb(), body.lat, body.lon, photo.overlay
        )
        st = _cached_stability(photo, body.lat, body.lon)
        if res["status"] == "auto" and st is not None and "pin_unstable" in st.get(
                "guard_flags", []):  # fmt: skip
            res |= {"status": "needs_click", "guard_flags": ["pin_unstable"],
                    "guard_reason": "pin_unstable"}  # fmt: skip
        return res

    return await _run_pose(request, photo, work)


@photos.post(
    "/{photo_id}/pose/stability",
    dependencies=[rate_limit("stability", "rate_stability_per_min")],
)
async def pose_stability(
    request: Request,
    photo: PhotoDep,
    engine: EngineDep,
    settings: SettingsDep,
    body: PoseRequest,
) -> StabilityResult:
    """Pin-stability guard: auto pose at the pin and 100 m N/E/S/W of it (~30 s serial; cached
    per photo and snapped pin). Own gate (1 running + small queue), one computation per photo and
    pin at a time, at most `stability_max_per_photo` computations per photo and
    `stability_daily_budget` per day (→ 429)."""
    hit = _cached_stability(photo, body.lat, body.lon)
    if hit is not None:
        return _stability_out(hit, cached=True)
    st = request.app.state
    key = station_key(body.lat, body.lon)
    marks: dict[tuple[str, str], asyncio.Event] = st.stability_inflight
    mark = (photo.photo_id, key)
    # the same photo and pin already being computed: wait for it, then answer from its cache
    while (running := marks.get(mark)) is not None:
        await running.wait()
        fresh = get_photo(settings.uploads_dir, photo.photo_id)
        hit = (
            _cached_stability(fresh, body.lat, body.lon) if fresh is not None else None
        )
        if hit is not None:
            return _stability_out(hit, cached=True)
    done = asyncio.Event()
    marks[mark] = done  # no await between the check above and this claim
    try:
        limit = settings.stability_max_per_photo
        photo_full = (
            f"Pin stability check limit for this photo reached ({limit} checks); "
            "use a pin that was checked already, or confirm the pose with a peak click"
        )
        ttl = int(settings.upload_ttl_hours * 3600)
        photo_retry = ttl if ttl > 0 else DAY_S
        budget: DailyBudget = st.stability_budget
        day_full = "Daily pin stability check budget is used up; try again tomorrow"
        if photo.stability_calls >= limit:  # cheap early answer; reserved below
            raise _too_many(photo_full, photo_retry)
        if budget.exhausted():
            raise _too_many(day_full, budget.retry_after())

        def reserve(m: dict[str, Any]) -> _StabilityQuota | None:
            n = stability_calls(m)
            if n >= limit:
                return _StabilityQuota(photo_full, photo_retry)
            if not budget.take():
                return _StabilityQuota(day_full, budget.retry_after())
            m["stability_calls"] = n + 1
            return None

        def work() -> dict[str, Any]:
            # a request that waited in the gate behind a computation of this pin (e.g. after
            # its client got a 504) is answered from that result without spending quota
            fresh = get_photo(settings.uploads_dir, photo.photo_id)
            cached = _cached_stability(fresh, body.lat, body.lon) if fresh else None
            if cached is not None:
                return cached | {"cached": True}
            if (over := update_meta(photo, reserve)) is not None:
                raise over
            res = engine.pose_stability(photo.photo_id, photo.load_rgb(), body.lat, body.lon,
                                        workers=settings.stability_workers)  # fmt: skip
            res.pop("station_utm", None)
            save_stability(
                photo, key, res
            )  # saved even if the client already got a 504
            return res

        try:
            res = await _run_gated(request, photo, work, settings.stability_timeout_s,
                                   "Pin stability check", st.stability_gate,
                                   pose_gate=False)  # fmt: skip
        except _StabilityQuota as e:
            raise _too_many(e.detail, e.retry_after) from e
    finally:
        done.set()
        if marks.get(mark) is done:
            del marks[mark]
    return _stability_out(res, cached=bool(res.pop("cached", False)))


@photos.post(
    "/{photo_id}/pose/clicks", dependencies=[rate_limit("pose", "rate_pose_per_min")]
)
async def pose_clicks(
    request: Request, photo: PhotoDep, engine: EngineDep, body: ClicksRequest
) -> PoseResult:
    clicks = [ClickInput(c.px[0], c.px[1], c.peak_id) for c in body.clicks]

    def work() -> dict[str, Any]:
        res = engine.pose_clicks(photo.photo_id, photo.load_rgb(), body.lat, body.lon, clicks,
                                 photo.overlay)  # fmt: skip
        if res.get("status") == "clicked":  # lets /retreat trust `clicked` for this pin
            save_clicked_pin(photo, station_key(body.lat, body.lon))
        return res

    return await _run_pose(request, photo, work)


@photos.post(
    "/{photo_id}/retreat",
    dependencies=[rate_limit("retreat", "rate_retreat_per_min")],
)
async def photo_retreat(
    request: Request,
    photo: PhotoDep,
    engine: EngineDep,
    settings: SettingsDep,
    body: RetreatRequest,
) -> RetreatResult:
    if any(x >= photo.width or y >= photo.height for x, y in body.ice_front_px):
        raise HTTPException(422, "ice_front_px points must lie inside the photo")
    p = body.pose
    pose = Pose(p.yaw, p.pitch, p.roll, p.fov_deg)

    # the stability check is never run here (≈ 30 s > retreat timeout): an `auto` pose without
    # a cached /pose/stability result is measured with guard_checked = false
    stability = _cached_stability(photo, body.lat, body.lon)

    def work() -> dict[str, Any]:
        sky = engine.photo_skyline(photo.photo_id, photo.load_rgb, body.lat, body.lon)
        return engine.retreat(body.lat, body.lon, pose, photo.width, photo.height,
                              body.ice_front_px, sky, status=body.pose_status,
                              stability=stability)  # fmt: skip

    # the pin-sensitivity check adds 4 nominal retreats at the jittered pins (DEM panoramas that
    # may not be cached yet), so that path gets its own, longer time limit — only when the server
    # itself recorded the guarded state (a `clicked` pose from /pose/clicks for this pin, or a
    # cached stability check); a client merely claiming `clicked` keeps the normal limit
    server_clicked = station_key(body.lat, body.lon) in photo.clicked_pins
    guarded = (body.pose_status == "clicked" and server_clicked) or (
        body.pose_status == "auto" and stability is not None
    )
    timeout = (
        settings.retreat_guard_timeout_s if guarded else settings.retreat_timeout_s
    )
    res = await _run_gated(request, photo, work, timeout, "Retreat measurement",
                           request.app.state.retreat_gate)  # fmt: skip
    return RetreatResult(**res)


def _cache_bust(url: Any) -> str:
    return f"{url}?v={int(time.time() * 1000)}"


@photos.post(
    "/{photo_id}/render", dependencies=[rate_limit("render", "rate_render_per_min")]
)
async def photo_render(
    request: Request,
    photo: PhotoDep,
    engine: EngineDep,
    settings: SettingsDep,
    body: RenderRequest,
) -> RenderResult:
    p = body.pose
    pose = Pose(p.yaw, p.pitch, p.roll, p.fov_deg)

    def work() -> dict[str, Any]:
        # the photo is decoded only when no cached pose analysis has its skyline
        sky = engine.photo_skyline(photo.photo_id, photo.load_rgb, body.lat, body.lon)
        return engine.render_now(body.lat, body.lon, pose, photo.width, photo.height, sky,
                                 photo.render, photo.render_outline,
                                 max_side=settings.render_max_side)  # fmt: skip

    res = await _run_gated(request, photo, work, settings.render_timeout_s, "Render",
                           request.app.state.render_gate, pose_gate=False,
                           service="Render")  # fmt: skip
    pid = photo.photo_id
    return RenderResult(
        render_url=_cache_bust(request.url_for("photo_render_image", photo_id=pid)),
        outline_url=_cache_bust(request.url_for("photo_render_outline", photo_id=pid)),
        width=res["width"], height=res["height"], imagery=res["imagery"],
        alignment=res["alignment"],
    )  # fmt: skip


@photos.get(
    "/{photo_id}/render.jpg", name="photo_render_image", response_class=FileResponse
)
def photo_render_image(photo: PhotoDep) -> FileResponse:
    if not photo.render.is_file():
        raise HTTPException(404, "Render not available yet; call /render first")
    return FileResponse(photo.render, media_type="image/jpeg", headers=FILE_HEADERS)


@photos.get(
    "/{photo_id}/render_outline.png",
    name="photo_render_outline",
    response_class=FileResponse,
)
def photo_render_outline(photo: PhotoDep) -> FileResponse:
    if not photo.render_outline.is_file():
        raise HTTPException(404, "Render not available yet; call /render first")
    return FileResponse(
        photo.render_outline, media_type="image/png", headers=FILE_HEADERS
    )


# -- application ------------------------------------------------------------------------
async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
    log.exception(
        "unhandled error on %s %s", request.method, request.url.path, exc_info=exc
    )
    return JSONResponse({"detail": "Internal server error"}, status_code=500)


def _finite(v: Any) -> Any:
    """Replace NaN/±Infinity (not valid JSON) with their string form, recursively."""
    if isinstance(v, float) and not math.isfinite(v):
        return str(v)
    if isinstance(v, dict):
        return {k: _finite(x) for k, x in v.items()}
    if isinstance(v, list | tuple):
        return [_finite(x) for x in v]
    return v


async def _invalid_request(request: Request, exc: Exception) -> JSONResponse:
    """Standard 422 body; rejected NaN/Infinity inputs are echoed as strings, not crash."""
    errors = exc.errors() if isinstance(exc, RequestValidationError) else []
    return JSONResponse({"detail": _finite(jsonable_encoder(errors))}, status_code=422)


def create_app(settings: Settings | None = None) -> FastAPI:
    s = settings or Settings()
    app = FastAPI(title="Then & Now API", version="0.1.0", lifespan=lifespan)
    app.state.settings = s
    app.add_exception_handler(RequestValidationError, _invalid_request)
    app.add_exception_handler(Exception, _unhandled)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=s.cors_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
        expose_headers=["Retry-After"],
    )

    @app.get("/api/health", tags=["health"])
    def health() -> Health:
        return Health(ok=True)

    app.include_router(gallery)
    app.include_router(photos)
    s.gallery_dir.mkdir(parents=True, exist_ok=True)
    app.mount(
        "/files/gallery",
        StaticFiles(directory=Path(s.gallery_dir)),
        name="gallery_files",
    )
    return app


app = create_app()
