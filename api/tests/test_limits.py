"""Abuse limits, locate caching, gallery robustness and error hygiene (no real DEM needed)."""

from __future__ import annotations

import io
import json
import os
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from tnapi import main as tn_main
from tnapi.config import Settings
from tnapi.limits import Busy, RateLimiter, client_ip, parse_networks
from tnapi.main import create_app
from tnapi.storage import purge_expired

REPO = Path(__file__).resolve().parents[2]
GALLERY = REPO / "data" / "gallery"

FAKE_POSE: dict[str, Any] = {
    "status": "auto", "confidence": 0.5, "threshold": 0.4376,
    "pose": {"yaw": 1.0, "pitch": 0.0, "roll": 0.0, "fov_deg": 50.0},
    "candidates": [], "skyline_px": [], "dem_skyline_px": [], "peaks": [],
}  # fmt: skip
STATION = {"lat": 48.7, "lon": -113.7}


class SlowEngine:
    """Stand-in PoseEngine whose pose takes `delay_s` (or blocks until `gate` is set)."""

    def __init__(self, delay_s: float = 0.0, gate: threading.Event | None = None):
        self.delay_s = delay_s
        self.gate = gate
        self.started = threading.Event()

    def pose_auto(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        self.started.set()
        if self.gate is not None:
            self.gate.wait(10)
        time.sleep(self.delay_s)
        return dict(FAKE_POSE)


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (128, 96), (90, 120, 150)).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def make_client(tmp_path: Path) -> Iterator[Callable[..., TestClient]]:
    opened: list[TestClient] = []

    def make(**overrides: Any) -> TestClient:
        d = tmp_path / f"data{len(opened)}"
        d.mkdir()
        peer = overrides.pop("peer", ("testclient", 50000))
        base = dict(rate_upload_per_min=0, rate_pose_per_min=0, rate_locate_per_min=0)
        c = TestClient(
            create_app(replace(Settings(), data_dir=d, **(base | overrides))),
            client=peer,
        )
        c.__enter__()
        opened.append(c)
        return c

    yield make
    for c in opened:
        c.__exit__(None, None, None)


def _upload(c: TestClient) -> str:
    r = c.post("/api/photos", files={"file": ("x.png", _png())})
    assert r.status_code == 201, r.text
    return r.json()["photo_id"]


# -- pose queue --------------------------------------------------------------------------
def test_pose_queue_full_returns_429(make_client: Callable[..., TestClient]) -> None:
    c = make_client(max_concurrent_pose=1, pose_max_queue=0)
    gate = threading.Event()
    eng = SlowEngine(gate=gate)
    c.app.state.engine = eng
    pid = _upload(c)
    first: dict[str, int] = {}
    t = threading.Thread(target=lambda: first.update(
        code=c.post(f"/api/photos/{pid}/pose", json=STATION).status_code))  # fmt: skip
    t.start()
    assert eng.started.wait(5)
    r = c.post(f"/api/photos/{pid}/pose", json=STATION)
    gate.set()
    t.join(10)
    assert r.status_code == 429
    assert int(r.headers["retry-after"]) >= 1
    assert "busy" in r.json()["detail"].lower()
    assert first["code"] == 200


def test_pose_timeout_excludes_queue_wait(
    make_client: Callable[..., TestClient],
) -> None:
    # each pose takes 0.6 s, timeout 1.0 s: the queued request waits ~0.6 s + runs 0.6 s
    c = make_client(max_concurrent_pose=1, pose_max_queue=2, pose_timeout_s=1.0)
    c.app.state.engine = SlowEngine(delay_s=0.6)
    pid = _upload(c)
    codes: list[int] = []
    ts = [threading.Thread(target=lambda: codes.append(
        c.post(f"/api/photos/{pid}/pose", json=STATION).status_code)) for _ in range(2)]  # fmt: skip
    for t in ts:
        t.start()
    for t in ts:
        t.join(10)
    assert codes == [200, 200]


def test_pose_timeout_returns_504(make_client: Callable[..., TestClient]) -> None:
    c = make_client(pose_timeout_s=0.2)
    c.app.state.engine = SlowEngine(delay_s=0.6)
    pid = _upload(c)
    r = c.post(f"/api/photos/{pid}/pose", json=STATION)
    assert r.status_code == 504 and "exceeded" in r.json()["detail"]


# -- rate limit --------------------------------------------------------------------------
def test_rate_limiter_window() -> None:
    rl = RateLimiter()
    rl.hit("b", "1.2.3.4", 2, now=0.0)
    rl.hit("b", "1.2.3.4", 2, now=1.0)
    with pytest.raises(Busy) as e:
        rl.hit("b", "1.2.3.4", 2, now=2.0)
    assert e.value.retry_after == 58
    rl.hit("b", "5.6.7.8", 2, now=2.0)  # other client unaffected
    rl.hit("b", "1.2.3.4", 2, now=60.5)  # window slid past the first hit


def test_rate_limiter_memory_is_bounded_lru() -> None:
    rl = RateLimiter(max_keys=3)
    for i, ip in enumerate(("a", "b", "c")):
        rl.hit("b", ip, 1, now=float(i))
    rl.hit("b", "d", 1, now=3.0)  # full: least recently used key ("a") is evicted
    assert len(rl) == 3
    rl.hit("b", "a", 1, now=4.0)  # "a" starts a fresh window (was evicted), evicts "b"
    with pytest.raises(Busy):
        rl.hit("b", "c", 1, now=5.0)  # "c" kept its window: not wiped wholesale
    assert len(rl) == 3


def test_rate_limiter_drops_expired_keys_incrementally() -> None:
    rl = RateLimiter(max_keys=100)
    for i in range(50):
        rl.hit("b", f"10.0.0.{i}", 5, now=0.0)
    assert len(rl) == 50
    rl.hit("b", "10.0.1.1", 5, now=61.0)  # every older key has left the window
    assert len(rl) == 1


def test_rate_limiter_rejects_bad_max_keys() -> None:
    with pytest.raises(ValueError):
        RateLimiter(max_keys=0)


# -- client IP behind a proxy ------------------------------------------------------------
NETS = parse_networks(["127.0.0.1", "10.0.0.0/8"])


@pytest.mark.parametrize(
    ("peer", "xff", "trust", "expected"),
    [
        (
            "203.0.113.9",
            ["1.1.1.1"],
            True,
            "203.0.113.9",
        ),  # untrusted peer: XFF ignored
        ("127.0.0.1", ["1.1.1.1"], False, "127.0.0.1"),  # trust off: XFF ignored
        ("127.0.0.1", ["198.51.100.7"], True, "198.51.100.7"),
        # client-prepended spoof on the left is ignored; rightmost untrusted wins
        ("127.0.0.1", ["6.6.6.6, 198.51.100.7, 10.1.2.3"], True, "198.51.100.7"),
        (
            "127.0.0.1",
            ["6.6.6.6", "198.51.100.7"],
            True,
            "198.51.100.7",
        ),  # repeated header
        ("127.0.0.1", ["6.6.6.6, not-an-ip"], True, "127.0.0.1"),  # malformed hop
        ("127.0.0.1", [], True, "127.0.0.1"),
        (None, ["1.1.1.1"], True, "unknown"),
    ],
)
def test_client_ip(
    peer: str | None, xff: list[str], trust: bool, expected: str
) -> None:
    assert client_ip(peer, xff, trust, NETS) == expected


def test_parse_networks_rejects_garbage() -> None:
    with pytest.raises(ValueError, match="invalid trusted proxy"):
        parse_networks(["127.0.0.1", "proxy.local"])


def test_spoofed_xff_from_untrusted_peer_is_ignored(
    make_client: Callable[..., TestClient],
) -> None:
    c = make_client(rate_upload_per_min=1, trust_proxy=True, peer=("203.0.113.9", 4000))
    up = {"files": {"file": ("x.png", _png())}}
    assert (
        c.post("/api/photos", headers={"X-Forwarded-For": "1.1.1.1"}, **up).status_code
        == 201
    )
    # a new spoofed XFF value must not buy a fresh quota
    r = c.post("/api/photos", headers={"X-Forwarded-For": "2.2.2.2"}, **up)
    assert r.status_code == 429


def test_xff_from_trusted_proxy_identifies_clients(
    make_client: Callable[..., TestClient],
) -> None:
    c = make_client(rate_upload_per_min=1, trust_proxy=True, peer=("127.0.0.1", 4000))
    up = {"files": {"file": ("x.png", _png())}}
    for ip in ("198.51.100.1", "198.51.100.2"):
        r = c.post("/api/photos", headers={"X-Forwarded-For": ip}, **up)
        assert r.status_code == 201
    r = c.post(
        "/api/photos", headers={"X-Forwarded-For": "6.6.6.6, 198.51.100.1"}, **up
    )
    assert r.status_code == 429


# -- input validation --------------------------------------------------------------------
@pytest.mark.parametrize(
    "body",
    [
        {"lat": 91, "lon": 0},
        {"lat": 0, "lon": -181},
        {"lat": float("nan"), "lon": 0},
        {"lat": 0, "lon": float("inf")},
    ],
)
def test_pose_rejects_bad_coordinates(
    make_client: Callable[..., TestClient], body: dict[str, float]
) -> None:
    c = make_client()
    c.app.state.engine = SlowEngine()
    pid = _upload(c)
    raw = json.dumps(body)  # allow_nan: NaN/Infinity literals reach the server
    r = c.post(f"/api/photos/{pid}/pose", content=raw,
               headers={"Content-Type": "application/json"})  # fmt: skip
    assert r.status_code == 422
    assert isinstance(r.json()["detail"], list)  # standard FastAPI shape, valid JSON


@pytest.mark.parametrize(
    "clicks",
    [
        [{"px": [-1, 5], "peak_id": "sky-1"}],
        [{"px": [float("nan"), 5], "peak_id": "sky-1"}],
        [{"px": [1, float("inf")], "peak_id": "sky-1"}],
        [{"px": [i, i], "peak_id": f"p{i}"} for i in range(4)],  # more than 3 clicks
    ],
)
def test_clicks_reject_bad_input(
    make_client: Callable[..., TestClient], clicks: list[dict[str, Any]]
) -> None:
    c = make_client()
    c.app.state.engine = SlowEngine()
    pid = _upload(c)
    raw = json.dumps({**STATION, "clicks": clicks})
    r = c.post(f"/api/photos/{pid}/pose/clicks", content=raw,
               headers={"Content-Type": "application/json"})  # fmt: skip
    assert r.status_code == 422


def test_upload_rate_limit_429(make_client: Callable[..., TestClient]) -> None:
    c = make_client(rate_upload_per_min=2)
    assert [c.post("/api/photos", files={"file": ("x.png", _png())}).status_code
            for _ in range(2)] == [201, 201]  # fmt: skip
    r = c.post("/api/photos", files={"file": ("x.png", _png())})
    assert r.status_code == 429 and int(r.headers["retry-after"]) >= 1


def test_pose_and_locate_rate_limits(
    make_client: Callable[..., TestClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("NEBIUS_API_KEY", raising=False)
    c = make_client(rate_pose_per_min=1, rate_locate_per_min=1)
    c.app.state.engine = SlowEngine()
    pid = _upload(c)
    assert c.post(f"/api/photos/{pid}/pose", json=STATION).status_code == 200
    body = {**STATION, "clicks": [{"px": [1, 1], "peak_id": "sky-1"}]}
    assert c.post(f"/api/photos/{pid}/pose/clicks", json=body).status_code == 429
    assert c.post(f"/api/photos/{pid}/locate").status_code == 200
    assert c.post(f"/api/photos/{pid}/locate").status_code == 429


# -- locate: success cached; a failure is retried at most once (≤ 2 VLM calls per photo) --
def test_locate_calls_vlm_once(
    make_client: Callable[..., TestClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NEBIUS_API_KEY", "test-key")
    calls: list[Path] = []

    def fake(image: Path, caption: str | None = None) -> dict[str, Any]:
        calls.append(image)
        return {"lat": 48.75, "lon": -113.8, "radius_km": 5.0, "place_names": ["Grinnell"],
                "view_direction_deg": None, "confidence": 0.6}  # fmt: skip

    monkeypatch.setattr(tn_main.vlm, "locate", fake)
    c = make_client()
    pid = _upload(c)
    a = c.post(f"/api/photos/{pid}/locate")
    b = c.post(f"/api/photos/{pid}/locate")
    assert a.status_code == b.status_code == 200
    assert a.json() == b.json() and a.json()["status"] == "ok"
    assert len(calls) == 1


def test_locate_failure_is_generic_and_retried_at_most_once(
    make_client: Callable[..., TestClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NEBIUS_API_KEY", "test-key")
    calls: list[int] = []

    def boom(image: Path, caption: str | None = None) -> dict[str, Any]:
        calls.append(1)
        raise ConnectionError(f"upstream refused for {image}")

    monkeypatch.setattr(tn_main.vlm, "locate", boom)
    c = make_client()
    pid = _upload(c)
    details = []
    for _ in range(4):
        r = c.post(f"/api/photos/{pid}/locate")
        detail = r.json()["detail"]
        assert r.status_code == 502
        assert (
            "/" not in detail
            and "ConnectionError" not in detail
            and "upstream" not in detail
        )
        assert "manually" in detail
        details.append(detail)
    assert len(calls) == 2  # first call + one retry, then served from cache
    assert details[0] == tn_main.LOCATE_RETRY_MSG
    assert details[1:] == [tn_main.LOCATE_FINAL_MSG] * 3


def test_locate_retry_success_is_cached(
    make_client: Callable[..., TestClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NEBIUS_API_KEY", "test-key")
    calls: list[int] = []

    def flaky(image: Path, caption: str | None = None) -> dict[str, Any]:
        calls.append(1)
        if len(calls) == 1:
            raise TimeoutError("first call times out")
        return {"lat": 48.75, "lon": -113.8, "radius_km": 5.0, "place_names": ["Grinnell"],
                "view_direction_deg": None, "confidence": 0.6}  # fmt: skip

    monkeypatch.setattr(tn_main.vlm, "locate", flaky)
    c = make_client()
    pid = _upload(c)
    assert c.post(f"/api/photos/{pid}/locate").status_code == 502
    ok = [c.post(f"/api/photos/{pid}/locate") for _ in range(3)]
    assert all(r.status_code == 200 and r.json()["status"] == "ok" for r in ok)
    assert len(calls) == 2


# -- gallery robustness ------------------------------------------------------------------
def test_gallery_skips_broken_files(make_client: Callable[..., TestClient]) -> None:
    c = make_client()
    gdir: Path = c.app.state.settings.gallery_dir
    good = {"id": "good", "glacier": "Test Glacier", "year_then": 1911, "year_now": 2005,
            "then_file": "img/a.jpg", "now_file": "img/b.jpg", "credit": "Then: X; Now: Y.",
            "rights_url": "https://example.org/item", "source_url": None,
            "station": {"lat": 48.7, "lon": -113.7}, "pose": FAKE_POSE,
            "overlay_file": "overlay/good.png"}  # fmt: skip
    (gdir / "good.json").write_text(json.dumps(good))
    (gdir / "broken.json").write_text("{not json")
    (gdir / "nocredit.json").write_text(json.dumps({k: v for k, v in good.items()
                                                    if k != "credit"} | {"id": "nocredit"}))  # fmt: skip
    (gdir / "norights.json").write_text(
        json.dumps(good | {"id": "norights", "rights_url": ""})
    )
    (gdir / "jsrights.json").write_text(
        json.dumps(good | {"id": "jsrights", "rights_url": "javascript:alert(1)"})
    )
    (gdir / "jssource.json").write_text(
        json.dumps(good | {"id": "jssource", "source_url": "javascript:alert(1)"})
    )
    r = c.get("/api/gallery")
    assert r.status_code == 200
    items = r.json()
    assert [i["id"] for i in items] == ["good", "jssource"]
    assert all(i["source_url"] is None for i in items)  # invalid source_url → null
    assert c.get("/api/gallery/good").status_code == 200
    assert c.get("/api/gallery/jssource").json()["source_url"] is None
    for bad in ("broken", "nocredit", "norights", "jsrights"):
        assert c.get(f"/api/gallery/{bad}").status_code == 404


# -- error hygiene -----------------------------------------------------------------------
def test_pose_without_dem_hides_internal_details(
    make_client: Callable[..., TestClient],
) -> None:
    c = make_client()  # empty data dir → no DEM cache
    pid = _upload(c)
    r = c.post(f"/api/photos/{pid}/pose", json=STATION)
    detail = r.json()["detail"]
    assert r.status_code == 503
    assert (
        "/" not in detail
        and "RuntimeError" not in detail
        and "dem" not in detail.lower()
    )


def test_invalid_upload_hides_decoder_message(
    make_client: Callable[..., TestClient],
) -> None:
    c = make_client()
    r = c.post("/api/photos", files={"file": ("a.jpg", b"\xff\xd8\xff garbage")})
    assert r.status_code == 415
    assert r.json() == {"detail": "File is not a valid image"}


# -- upload cleanup ----------------------------------------------------------------------
def test_purge_expired(tmp_path: Path) -> None:
    old, new, other = tmp_path / ("a" * 32), tmp_path / ("b" * 32), tmp_path / "keep"
    for d in (old, new, other):
        d.mkdir()
        (d / "image.jpg").write_bytes(b"x")
    past = time.time() - 48 * 3600
    os.utime(old / "image.jpg", (past, past))
    assert purge_expired(tmp_path, 24 * 3600) == 1
    assert not old.exists() and new.exists() and other.exists()
    assert purge_expired(tmp_path, 0) == 0
