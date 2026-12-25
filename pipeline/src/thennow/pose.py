"""Product pose engine: station pin + photo → PoseResult (hybrid auto / click flow).

- Auto: skyline detection → top-k poses against the station's DEM panorama → confidence = the
  spike's `inlier` feature (fraction of columns with |residual| ≤ 0.25 px@60°). `auto` only when
  ≥ the frozen threshold (`threshold.json`), otherwise `needs_click`.
- Clicks: 1 click = pick a top-k candidate + refine; 2–3 clicks = pinhole fit + refine → `clicked`.

All pixel coordinates are in the ORIGINAL photo size (not a screen scale).
"""

from __future__ import annotations

import json
import os
import threading
import uuid
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

from . import guard
from .camera import Pose, dir_to_pixel
from .clicks import Click, inlier_frac, pose_multi_click, pose_one_click
from .dem import DemSampler, load_sampler
from .geo import direction_to_point, ll_to_utm, utm_to_ll
from .margins import Margins, load_margins
from .match import MatchResult, _columns, estimate_pose_topk
from .ortho import Ortho, load_ortho
from .peaks import (
    SKY_PREFIX,
    Peak,
    VisiblePeak,
    load_peaks,
    skyline_summits,
    visible_peaks,
)
from .render import Panorama, render_panorama
from .retreat import (
    REFERENCE_YEAR,
    RetreatConfig,
    RetreatInputs,
    Station,
    measure_retreat,
    nominal_retreat,
)
from .scene import draw_outline, render_scene, save_render, sky_iou
from .skyline import Skyline, detect_skyline

SANITY_YEAR = 1966
STATION_GRID_M = 50.0  # station pins are snapped to this UTM grid
PANO_CACHE_MAX = 500  # panorama files kept on disk (least recently used removed beyond)

TOP_K = 5
MAX_SKY_POINTS = 400
MAX_DEM_POINTS = 600
MAX_CLICKS = 3
RENDER_MAX_SIDE = (
    4000  # longest side of a "today" render (px); larger photos are scaled down
)

Status = Literal["auto", "needs_click", "clicked"]


class PoseError(ValueError):
    """Input cannot be processed (location outside the DEM, no skyline detected, bad clicks)."""


@cache
def load_threshold() -> float:
    doc = json.loads((Path(__file__).with_name("threshold.json")).read_text())
    if doc.get("feature") != "inlier":
        raise RuntimeError(f"threshold.json: unknown feature {doc.get('feature')!r}")
    return float(doc["value"])


@dataclass(frozen=True)
class ClickInput:
    u: float
    v: float
    peak_id: str


@dataclass
class _Analysis:
    sky: Skyline
    hyps: list[MatchResult]
    w: int
    h: int


def _r(x: float, nd: int = 2) -> float:
    return round(float(x), nd)


def _snap(v: float) -> float:
    return float(round(v / STATION_GRID_M) * STATION_GRID_M)


def station_key(lat: float, lon: float) -> str:
    """Key of the snapped station of a pin (UTM metres "x_y"); no DEM access, so it can index
    per-pin caches (pin-stability result) cheaply."""
    x, y = (_snap(float(t)) for t in ll_to_utm(lat, lon))
    return f"{x:.0f}_{y:.0f}"


def _trim_cache(cache_dir: Path, keep: int) -> None:
    """Delete the least recently used panorama files beyond `keep` (mtime = last use)."""
    files = []
    for f in cache_dir.glob("pano*.npz"):
        try:
            files.append((f.stat().st_mtime, f))
        except FileNotFoundError:
            continue
    files.sort()
    for _, f in files[: max(0, len(files) - keep)]:
        f.unlink(missing_ok=True)


class PoseEngine:
    """Thread-safe; the DEM is memory-mapped once, station panoramas are cached on disk."""

    def __init__(
        self,
        data_dir: Path,
        analysis_cache: int = 16,
        pano_cache_max: int = PANO_CACHE_MAX,
    ):
        if pano_cache_max < 1:
            raise ValueError("pano_cache_max must be at least 1")
        self.data_dir = data_dir
        self._pano_cache_max = pano_cache_max
        self._sampler: DemSampler | None = None
        self._ortho: Ortho | None = None
        self._ortho_loaded = False
        self._lock = threading.Lock()
        self._pano_lock = threading.Lock()
        self._analyses: OrderedDict[tuple[str, int, int], _Analysis] = OrderedDict()
        self._analysis_cap = analysis_cache

    # -- data sources ---------------------------------------------------------------------
    @property
    def sampler(self) -> DemSampler:
        with self._lock:
            if self._sampler is None:
                dem_dir = self.data_dir / "dem"
                if not (dem_dir / "index.json").exists():
                    raise RuntimeError(f"DEM cache not found in {dem_dir}")
                self._sampler = load_sampler(dem_dir)
            return self._sampler

    @property
    def peaks(self) -> tuple[Peak, ...]:
        return load_peaks(self.data_dir / "peaks.csv")

    def station(self, lat: float, lon: float) -> tuple[float, float, Panorama]:
        """Camera station snapped to the STATION_GRID_M grid (UTM) + its DEM panorama.

        Snapping bounds the number of distinct panoramas (disk cache key) and keeps pose and
        retreat consistent for pins a few metres apart; a map pin is not more precise anyway.
        """
        x0, y0 = (float(t) for t in ll_to_utm(lat, lon))
        if not np.isfinite(self.sampler.height(x0, y0)):
            raise PoseError(
                f"location ({lat:.5f}, {lon:.5f}) is outside the DEM coverage (Glacier National Park)"
            )
        x, y = _snap(x0), _snap(y0)
        if not np.isfinite(self.sampler.height(x, y)):
            x, y = x0, y0  # grid point just outside the DEM edge: keep the exact pin
        cache_dir = self.data_dir / "cache"
        cache_f = cache_dir / f"pano{STATION_GRID_M:.0f}_{x:.0f}_{y:.0f}.npz"
        with self._pano_lock:
            if cache_f.exists():
                d = np.load(cache_f)
                os.utime(cache_f)  # recency for the LRU bound
                return (
                    x,
                    y,
                    Panorama(
                        d["el"], d["dist"], float(d["az_step"]), float(d["cam_z"])
                    ),
                )
            pano = render_panorama(self.sampler, x, y)
            cache_dir.mkdir(parents=True, exist_ok=True)
            # unique tmp name (several processes may share the cache directory) that the LRU
            # trim (`pano*.npz`) does not match
            tmp = cache_f.with_name(f".tmp-{uuid.uuid4().hex[:8]}-{cache_f.name}")
            np.savez(
                tmp, el=pano.el, dist=pano.dist, az_step=pano.az_step, cam_z=pano.cam_z
            )
            tmp.replace(cache_f)
            _trim_cache(cache_dir, self._pano_cache_max)
            return x, y, pano

    def _analyze(
        self, key: str, img: np.ndarray, x: float, y: float, pano: Panorama
    ) -> _Analysis:
        ck = (key, round(x), round(y))
        with self._lock:
            hit = self._analyses.get(ck)
            if hit is not None:
                self._analyses.move_to_end(ck)
                return hit
        h, w = img.shape[:2]
        sky = detect_skyline(img)
        try:
            hyps = estimate_pose_topk(sky.rows, sky.valid, w, h, pano, k=TOP_K)
        except ValueError as e:
            raise PoseError(f"not enough of the photo skyline was detected: {e}") from e
        a = _Analysis(sky, hyps, w, h)
        with self._lock:
            self._analyses[ck] = a
            while len(self._analyses) > self._analysis_cap:
                self._analyses.popitem(last=False)
        return a

    # -- public API ----------------------------------------------------------------------
    def pose_auto(
        self,
        key: str,
        img: np.ndarray,
        lat: float,
        lon: float,
        overlay_path: Path | None = None,
    ) -> dict[str, Any]:
        x, y, pano = self.station(lat, lon)
        a = self._analyze(key, img, x, y, pano)
        best = a.hyps[0].pose
        conf = inlier_frac(best, a.sky.rows, a.sky.valid, a.w, a.h, pano)
        status: Status = "auto" if conf >= load_threshold() else "needs_click"
        return self._result(status, conf, best, a, img, x, y, pano, overlay_path)

    def pose_clicks(
        self, key: str, img: np.ndarray, lat: float, lon: float,
        clicks: list[ClickInput], overlay_path: Path | None = None,
    ) -> dict[str, Any]:  # fmt: skip
        if not 1 <= len(clicks) <= MAX_CLICKS:
            raise PoseError(f"expected 1–{MAX_CLICKS} clicks, got {len(clicks)}")
        x, y, pano = self.station(lat, lon)
        a = self._analyze(key, img, x, y, pano)
        if len({c.peak_id for c in clicks}) != len(clicks):
            raise PoseError("each click must refer to a different peak")
        cl = []
        for c in clicks:
            if not (0 <= c.u < a.w and 0 <= c.v < a.h):
                raise PoseError(
                    f"click ({c.u}, {c.v}) is outside the {a.w}×{a.h} photo"
                )
            az, el = self._target(c.peak_id, x, y, pano)
            cl.append(Click(c.u, c.v, az, el))
        if len(cl) == 1:
            pose, _ = pose_one_click([m.pose for m in a.hyps], cl[0], a.sky.rows, a.sky.valid,
                                     a.w, a.h, pano)  # fmt: skip
        else:
            pose, _ = pose_multi_click(cl, a.sky.rows, a.sky.valid, a.w, a.h, pano)
        conf = inlier_frac(pose, a.sky.rows, a.sky.valid, a.w, a.h, pano)
        return self._result("clicked", conf, pose, a, img, x, y, pano, overlay_path)

    def photo_skyline(
        self,
        key: str,
        img: np.ndarray | Callable[[], np.ndarray],
        lat: float,
        lon: float,
    ) -> np.ndarray:
        """Photo skyline columns (K, 2) [u, v] for retreat weighting; reuses a cached analysis
        when the photo was already posed from this station, otherwise only detects the skyline.
        `img` may be a loader, called only when the skyline has to be detected."""
        x, y = (_snap(float(t)) for t in ll_to_utm(lat, lon))  # same key as `station`
        with self._lock:
            hit = self._analyses.get((key, round(x), round(y)))
        if hit is not None:
            sky = hit.sky
        else:
            sky = detect_skyline(img() if callable(img) else img)
        u, v = _columns(sky.rows, sky.valid, MAX_SKY_POINTS)
        return np.stack([u, v], axis=1)

    def retreat(
        self, lat: float, lon: float, pose: Pose, width: int, height: int,
        front_px: np.ndarray, sky_px: np.ndarray, status: Status | None = None,
        glacier: str | None = None, cfg: RetreatConfig | None = None,
        stability: dict[str, Any] | None = None, station_source: guard.StationSource = "pin",
    ) -> dict[str, Any]:  # fmt: skip
        """Glacier retreat (m) since the photo: see `retreat.measure_retreat`, then the
        pin-stability guard (`thennow.guard`): `stability` = a `pose_stability` result for this
        pin (None: not checked → only `front_inside_1966` applies); `official_station` (gallery,
        surveyed USGS station) is never jittered. Adds `guard_flags`, `guard_reason`,
        `guard_checked`.

        `status` is the status of `pose` as returned by /pose or /pose/clicks; only
        `needs_click` counts as unconfirmed (→ qualitative answer). `status=None` derives it
        from the pose: `auto` when its skyline confidence reaches the frozen threshold,
        otherwise `needs_click`.
        `glacier` restricts the reference outline to one named glacier (gallery); by default the
        2015 outline nearest to the then-front is used and reported as inferred.
        """
        front = _front(front_px, width, height)
        x, y, pano = self.station(lat, lon)
        sky = np.asarray(sky_px, float).reshape(-1, 2)
        if status is None:
            if len(sky) < 10:
                raise PoseError("not enough of the photo skyline was detected")
            rows = np.full(width, np.nan)
            cols = np.clip(sky[:, 0].round().astype(int), 0, width - 1)
            rows[cols] = sky[:, 1]
            conf = inlier_frac(pose, rows, np.isfinite(rows), width, height, pano)
            status = "auto" if conf >= load_threshold() else "needs_click"
        flags: list[guard.Flag] = []
        if status == "auto" and stability is not None and station_source == "pin":
            if "pin_unstable" in stability.get("guard_flags", []):
                flags.append("pin_unstable")
                status = (
                    "needs_click"  # pose unconfirmed → qualitative (pose_unconfirmed)
                )
        inp = self._retreat_inputs(x, y, pano, pose, width, height, front, sky, glacier)
        res = measure_retreat(inp, status, cfg or RetreatConfig())
        pins = (
            self._jitter_pins(x, y, pose, status, stability)
            if station_source == "pin"
            else []
        )
        jitter_m: list[float | None] = []
        if pins and res["status"] == "measured" and res.get("nominal_m") is not None:
            c = cfg or RetreatConfig()
            for jl, jo, q in pins:
                try:
                    jitter_m.append(self.nominal_retreat(jl, jo, q, width, height, front,
                                                         glacier, c))  # fmt: skip
                except PoseError:  # jittered pin outside the DEM
                    jitter_m.append(None)
            res["jitter_nominal_m"] = [
                None if j is None else round(j, 1) for j in jitter_m
            ]
        flags += guard.retreat_flags(
            res.get("nominal_m"), jitter_m, res.get("inside_1966_frac")
        )
        # an `auto` pose from a pin needs the stability check (POST …/pose/stability) first
        res["guard_checked"] = not (station_source == "pin" and status == "auto"
                                    and stability is None)  # fmt: skip
        return guard.apply_retreat_guard(res, flags)

    def _retreat_inputs(
        self, x: float, y: float, pano: Panorama, pose: Pose, width: int, height: int,
        front: np.ndarray, sky: np.ndarray, glacier: str | None,
    ) -> RetreatInputs:  # fmt: skip
        ref, old = self.margins(REFERENCE_YEAR), self.margins(SANITY_YEAR)
        if glacier is not None:
            ref = ref.named(glacier)
            if not ref.glaciers:
                raise PoseError(f"no {REFERENCE_YEAR} outline for {glacier!r}")
            # some 1966 names differ from 2015 ones; then all 1966 outlines are checked
            old = old.named(glacier) if old.named(glacier).glaciers else old
        return RetreatInputs(self.sampler, Station(x, y), pose, width, height, front, ref, pano,
                             sky[:, 0], sky[:, 1], old,
                             reference_inferred=glacier is None)  # fmt: skip

    def nominal_retreat(
        self, lat: float, lon: float, pose: Pose, width: int, height: int,
        front_px: np.ndarray, glacier: str | None = None, cfg: RetreatConfig | None = None,
    ) -> float | None:  # fmt: skip
        """Nominal retreat (m, no Monte Carlo) from the station at (lat, lon); see
        `retreat.nominal_retreat`."""
        front = _front(front_px, width, height)
        x, y, pano = self.station(lat, lon)
        inp = self._retreat_inputs(x, y, pano, pose, width, height, front,
                                   np.zeros((0, 2)), glacier)  # fmt: skip
        return nominal_retreat(inp, cfg or RetreatConfig())

    @staticmethod
    def _jitter_pins(
        x: float, y: float, pose: Pose, status: str, stability: dict[str, Any] | None,
    ) -> list[tuple[float, float, Pose]]:  # fmt: skip
        """(lat, lon, pose) of the jittered pins for the retreat guard. `auto`: the jittered
        auto poses of the stability check (none without it; the request pose where a jittered
        pin gave no pose). `clicked`: the request pose held fixed at every jittered pin (the
        clicks were made for this pin; nothing to re-estimate). `needs_click`: none."""
        if status == "auto":
            if stability is None:
                return []
            out = []
            for j in stability.get("jitters", []):
                p = j.get("pose")
                q = (
                    pose
                    if p is None
                    else Pose(p["yaw"], p["pitch"], p["roll"], p["fov_deg"])
                )
                out.append((float(j["lat"]), float(j["lon"]), q))
            return out
        if status == "clicked":
            pins = []
            for _, dx, dy in guard.jitter_offsets():
                jl, jo = (float(t) for t in utm_to_ll(x + dx, y + dy))
                pins.append((jl, jo, pose))
            return pins
        return []

    def pose_stability(
        self, key: str, img: np.ndarray, lat: float, lon: float, workers: int = 1,
    ) -> dict[str, Any]:  # fmt: skip
        """Pin-stability check (thennow.guard): automatic pose at the pin and at JITTER_M
        N/E/S/W of it. `workers` > 1 runs the jittered pins in threads."""
        x, y, pano = self.station(lat, lon)
        a = self._analyze(key, img, x, y, pano)
        best = a.hyps[0].pose
        conf = inlier_frac(best, a.sky.rows, a.sky.valid, a.w, a.h, pano)
        status: Status = "auto" if conf >= load_threshold() else "needs_click"

        def one(
            off: tuple[float, float, float],
        ) -> tuple[guard.JitterRun, float, float]:
            b, dx, dy = off
            jl, jo = (float(t) for t in utm_to_ll(x + dx, y + dy))
            try:
                jx, jy, jp = self.station(jl, jo)
                ja = self._analyze(key, img, jx, jy, jp)
            except PoseError as e:
                return guard.JitterRun(b, dx, dy, None, None, None, str(e)), jl, jo
            p = ja.hyps[0].pose
            c = inlier_frac(p, ja.sky.rows, ja.sky.valid, ja.w, ja.h, jp)
            st = "auto" if c >= load_threshold() else "needs_click"
            return guard.JitterRun(b, dx, dy, st, c, p), jl, jo

        offs = guard.jitter_offsets()
        if workers > 1:
            with ThreadPoolExecutor(max_workers=min(workers, len(offs))) as ex:
                runs = list(ex.map(one, offs))
        else:
            runs = [one(o) for o in offs]
        par = guard.parallax_deg(pano, best, a.w, a.h)
        out = guard.assess_pose(status, best, [r for r, _, _ in runs], par)
        return {
            "jitter_m": guard.JITTER_M,
            "station_utm": [x, y],
            "nominal": {"status": status, "confidence": _r(conf, 4), "pose": _pose_json(best)},
            "jitters": [
                {"bearing": r.bearing, "lat": _r(jl, 6), "lon": _r(jo, 6), "status": r.status,
                 "confidence": None if r.confidence is None else _r(r.confidence, 4),
                 "pose": None if r.pose is None else _pose_json(r.pose), "error": r.error}
                for r, jl, jo in runs
            ],
            **out,
        }  # fmt: skip

    @property
    def ortho(self) -> Ortho | None:
        """NAIP ortho cache (data/ortho), or None when not built (render uses hillshade)."""
        with self._lock:
            if not self._ortho_loaded:
                self._ortho = load_ortho(self.data_dir / "ortho")
                self._ortho_loaded = True
            return self._ortho

    def render_now(
        self, lat: float, lon: float, pose: Pose, width: int, height: int,
        sky_px: np.ndarray, render_path: Path, outline_path: Path,
        max_side: int = RENDER_MAX_SIDE,
    ) -> dict[str, Any]:  # fmt: skip
        """Synthetic "today" view for `pose` (JPEG at `render_path`) + the 2015 glacier outline
        as a transparent PNG of the same size; `sky_px` = photo skyline [[u, v]] for alignment.

        Output size = photo size, scaled down proportionally when its longest side exceeds
        `max_side` (the pinhole pose is size-independent, so render and outline stay aligned with
        the photo when stretched back)."""
        if max_side < 1:
            raise ValueError("max_side must be positive")
        k = min(1.0, max_side / max(width, height))
        out_w, out_h = max(1, round(width * k)), max(1, round(height * k))
        x, y, pano = self.station(lat, lon)
        ortho = self.ortho
        scene = render_scene(self.sampler, x, y, pano, pose, out_w, out_h, ortho)
        save_render(scene, render_path)
        draw_outline(scene, self.sampler, x, y, pano.cam_z, pose,
                     self.margins(REFERENCE_YEAR), outline_path)  # fmt: skip
        al = sky_iou(pano, pose, width, height, sky_px)  # photo coordinates
        cov = _r(scene.naip_fraction, 3)
        if ortho is not None and scene.naip_fraction > 0:
            imagery = {"source": ortho.source, "year": ortho.year, "coverage": cov}
        else:
            imagery = {"source": "hillshade", "year": None, "coverage": 0.0}
        alignment = {
            "sky_iou": None if al.sky_iou is None else _r(al.sky_iou, 3),
            "coverage": _r(al.coverage, 3),
            "method": "global_masked",
            "sky_iou_median": None
            if al.sky_iou_median is None
            else _r(al.sky_iou_median, 3),
        }
        return {
            "width": out_w,
            "height": out_h,
            "imagery": imagery,
            "alignment": alignment,
        }

    def margins(self, year: int) -> Margins:
        f = self.data_dir / "margins" / f"gnp_{year}.geojson"
        if not f.exists():
            raise RuntimeError(f"glacier outlines not found: {f}")
        return load_margins(f)

    def _target(
        self, peak_id: str, x: float, y: float, pano: Panorama
    ) -> tuple[float, float]:
        """Direction (az, el) from the station to a GNIS summit or DEM skyline point `sky-<bin>`."""
        if peak_id.startswith(SKY_PREFIX):
            tail = peak_id.removeprefix(SKY_PREFIX)
            if not tail.isdigit() or int(tail) >= len(pano.el):
                raise PoseError(f"unknown peak_id: {peak_id!r}")
            i = int(tail)
            return float(i * pano.az_step), float(pano.el[i])
        p = next((p for p in self.peaks if p.id == peak_id), None)
        if p is None:
            raise PoseError(f"unknown peak_id: {peak_id!r}")
        az, el = direction_to_point((x, y, pano.cam_z), (p.x, p.y, p.elev_m))
        return float(az), float(el)

    def _peak_list(
        self, x: float, y: float, pano: Panorama, poses: list[Pose], w: int, h: int
    ) -> list[dict[str, Any]]:
        """Visible GNIS summits + unnamed skyline summits inside the frame of any pose
        (chosen pose / candidates); `px` is computed for the chosen pose (poses[0])."""
        named = visible_peaks(self.peaks, self.sampler, x, y, pano)
        sky = [
            s for s in skyline_summits(self.sampler, x, y, pano)
            if any(_in_frame(s, p, w, h) for p in poses)
            and not any(v.on_skyline and abs((v.az - s.az + 180) % 360 - 180) < 1.0
                        for v in named)
        ]  # fmt: skip
        items = sorted(named + sky, key=lambda v: v.az)
        return [_peak_json(v, poses[0], w, h) for v in items]

    # -- output ----------------------------------------------------------------------------
    def _result(
        self, status: Status, conf: float, pose: Pose, a: _Analysis, img: np.ndarray,
        x: float, y: float, pano: Panorama, overlay_path: Path | None,
    ) -> dict[str, Any]:  # fmt: skip
        w, h = a.w, a.h
        cols = np.where(a.sky.valid & np.isfinite(a.sky.rows))[0]
        if len(cols) > MAX_SKY_POINTS:
            cols = cols[
                np.linspace(0, len(cols) - 1, MAX_SKY_POINTS).round().astype(int)
            ]
        sky_px = [[int(c), _r(a.sky.rows[c], 1)] for c in cols]
        dem_px = dem_skyline_px(pano, pose, w, h)
        peaks = self._peak_list(x, y, pano, [pose] + [m.pose for m in a.hyps], w, h)
        if overlay_path is not None:
            draw_overlay(overlay_path, img, a.sky, dem_px, peaks)
        return {
            "status": status,
            "confidence": _r(conf, 4),
            "threshold": load_threshold(),
            "pose": _pose_json(pose),
            "candidates": [
                {"id": f"c{i}", **_pose_json(m.pose), "cost": _r(m.cost, 4)}
                for i, m in enumerate(a.hyps)
            ],
            "skyline_px": sky_px,
            "dem_skyline_px": [[_r(u, 1), _r(v, 1)] for u, v in dem_px],
            "peaks": peaks,
        }


def _front(front_px: np.ndarray, width: int, height: int) -> np.ndarray:
    front = np.asarray(front_px, float)
    if front.ndim != 2 or front.shape[1] != 2 or len(front) < 2:
        raise PoseError("ice_front_px needs at least 2 [x, y] points")
    if not ((front >= 0).all() and (front[:, 0] < width).all()
            and (front[:, 1] < height).all()):  # fmt: skip
        raise PoseError(
            f"ice_front_px points must lie inside the {width}×{height} photo"
        )
    return front


def _pose_json(p: Pose) -> dict[str, float]:
    return {"yaw": _r(p.yaw, 3), "pitch": _r(p.pitch, 3), "roll": _r(p.roll, 3),
            "fov_deg": _r(p.fov, 3)}  # fmt: skip


def dem_skyline_px(
    pano: Panorama, pose: Pose, w: int, h: int
) -> list[tuple[float, float]]:
    """DEM skyline projected into the photo, sorted by column, only within the photo width."""
    az = np.arange(len(pano.el)) * pano.az_step
    u, v, front = dir_to_pixel(az, pano.el, w, h, pose)
    ok = front & (u >= 0) & (u <= w - 1) & np.isfinite(v) & (v > -h) & (v < 2 * h)
    u, v = u[ok], v[ok]
    order = np.argsort(u)
    u, v = u[order], v[order]
    if len(u) > MAX_DEM_POINTS:
        i = np.linspace(0, len(u) - 1, MAX_DEM_POINTS).round().astype(int)
        u, v = u[i], v[i]
    return [(float(a), float(b)) for a, b in zip(u, v, strict=True)]


def _project(v: VisiblePeak, pose: Pose, w: int, h: int) -> tuple[float, float] | None:
    u, vv, front = dir_to_pixel(np.array([v.az]), np.array([v.el]), w, h, pose)
    if bool(front[0]) and 0 <= u[0] <= w - 1 and 0 <= vv[0] <= h - 1:
        return float(u[0]), float(vv[0])
    return None


def _in_frame(v: VisiblePeak, pose: Pose, w: int, h: int) -> bool:
    return _project(v, pose, w, h) is not None


def _peak_json(v: VisiblePeak, pose: Pose, w: int, h: int) -> dict[str, Any]:
    uv = _project(v, pose, w, h)
    px = None if uv is None else [_r(uv[0], 1), _r(uv[1], 1)]
    p = v.peak
    return {"id": p.id, "name": p.name, "lat": _r(p.lat, 6), "lon": _r(p.lon, 6),
            "elev_m": _r(p.elev_m, 1), "px": px}  # fmt: skip


def draw_overlay(
    out: Path, img: np.ndarray, sky: Skyline, dem_px: list[tuple[float, float]],
    peaks: list[dict[str, Any]],
) -> None:  # fmt: skip
    """PNG overlay: green = photo skyline, red = DEM skyline, yellow = named peaks."""
    h, w = img.shape[:2]
    canvas = cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2BGR)
    t = max(1, round(w / 600))
    pts = np.stack([np.arange(w), sky.rows], axis=1)
    ok = sky.valid & np.isfinite(sky.rows)
    for seg in np.split(np.arange(w), np.where(np.diff(ok.astype(int)) != 0)[0] + 1):
        if ok[seg[0]] and len(seg) > 1:
            cv2.polylines(canvas, [pts[seg].round().astype(np.int32)], False, (0, 255, 0), t,
                          cv2.LINE_AA)  # fmt: skip
    if len(dem_px) > 1:
        d = np.array(dem_px)
        gaps = np.where(np.diff(d[:, 0]) > max(5.0, w * 0.02))[0] + 1
        for seg in np.split(d, gaps):
            if len(seg) > 1:
                cv2.polylines(canvas, [seg.round().astype(np.int32)], False, (0, 0, 255), t,
                              cv2.LINE_AA)  # fmt: skip
    fs = 0.4 * t
    for p in peaks:
        if p["px"] is None:
            continue
        u, v = (round(c) for c in p["px"])
        cv2.drawMarker(canvas, (u, v), (0, 230, 255), cv2.MARKER_TRIANGLE_UP, 8 * t, t)
        cv2.putText(canvas, p["name"], (u + 4 * t, max(10 * t, v - 4 * t)),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 230, 255), t, cv2.LINE_AA)  # fmt: skip
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(
        f"{out.stem}.{uuid.uuid4().hex[:8]}.tmp.png"
    )  # concurrent writers
    if not cv2.imwrite(str(tmp), canvas):
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"failed to write overlay {out}")
    tmp.replace(out)
