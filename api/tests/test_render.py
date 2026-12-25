"""POST /api/photos/{id}/render + GET render.jpg / render_outline.png: 200/404/422/429/504."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from test_limits import STATION, SlowEngine, _upload, make_client  # noqa: F401

POSE = {"yaw": 120.0, "pitch": 1.0, "roll": 0.5, "fov_deg": 40.0}
BODY: dict[str, Any] = {**STATION, "pose": POSE}
FAKE = {"width": 128, "height": 96,
        "imagery": {"source": "NAIP", "year": 2021, "coverage": 0.62},
        "alignment": {"sky_iou": 0.93, "coverage": 0.88, "method": "global_masked",
                      "sky_iou_median": 0.97}}  # fmt: skip


class RenderEngine(SlowEngine):
    def __init__(self, *a: Any, **kw: Any):
        super().__init__(*a, **kw)
        self.calls: list[tuple[Any, ...]] = []

    def photo_skyline(self, *args: Any) -> list[list[float]]:
        return []

    def render_now(self, lat: float, lon: float, pose: Any, w: int, h: int, sky: Any,
                   render_path: Path, outline_path: Path,
                   max_side: int = 4000) -> dict[str, Any]:  # fmt: skip
        self.calls.append((lat, lon, pose, w, h))
        self.max_side = max_side
        self.started.set()
        if self.gate is not None:
            self.gate.wait(10)
        Image.new("RGB", (w, h), (120, 140, 160)).save(render_path, format="JPEG")
        Image.new("RGBA", (w, h), (0, 0, 0, 0)).save(outline_path, format="PNG")
        return dict(FAKE)


def _post(c: TestClient, pid: str, body: dict[str, Any]) -> Any:
    raw = json.dumps(body)  # allow_nan: NaN/Infinity literals reach the server
    return c.post(f"/api/photos/{pid}/render", content=raw,
                  headers={"Content-Type": "application/json"})  # fmt: skip


def test_render_200_and_files(make_client: Callable[..., TestClient]) -> None:
    c = make_client()
    eng = RenderEngine()
    c.app.state.engine = eng
    pid = _upload(c)
    assert c.get(f"/api/photos/{pid}/render.jpg").status_code == 404  # before /render
    r = _post(c, pid, BODY)
    assert r.status_code == 200, r.text
    j = r.json()
    assert set(j) == {
        "render_url",
        "outline_url",
        "width",
        "height",
        "imagery",
        "alignment",
    }
    assert (j["width"], j["height"]) == (128, 96)
    assert j["imagery"] == {"source": "NAIP", "year": 2021, "coverage": 0.62}
    assert j["alignment"] == FAKE["alignment"]
    assert eng.max_side == 4000  # TN_RENDER_MAX_SIDE default
    lat, lon, pose, w, h = eng.calls[0]
    assert (lat, lon, w, h) == (
        STATION["lat"],
        STATION["lon"],
        128,
        96,
    )  # size from storage
    assert (pose.yaw, pose.pitch, pose.roll, pose.fov) == (120.0, 1.0, 0.5, 40.0)
    for url, ctype in (
        (j["render_url"], "image/jpeg"),
        (j["outline_url"], "image/png"),
    ):
        g = c.get(url)
        assert g.status_code == 200
        assert g.headers["content-type"] == ctype
        assert g.headers["x-content-type-options"] == "nosniff"
        assert g.headers["cache-control"] == "no-store"


@pytest.mark.parametrize(
    "patch",
    [
        {"pose": {**POSE, "pitch": float("inf")}},
        {"pose": {**POSE, "fov_deg": 0}},
        {"pose": {k: v for k, v in POSE.items() if k != "yaw"}},
        {"pose": None},
        {"lat": 91.0},
        {"lon": float("nan")},
    ],
)
def test_render_422(
    make_client: Callable[..., TestClient], patch: dict[str, Any]
) -> None:
    c = make_client()
    eng = RenderEngine()
    c.app.state.engine = eng
    pid = _upload(c)
    r = _post(c, pid, BODY | patch)
    assert r.status_code == 422 and "detail" in r.json()
    assert not eng.calls


def test_render_404(make_client: Callable[..., TestClient]) -> None:
    c = make_client()
    c.app.state.engine = RenderEngine()
    assert _post(c, "a" * 32, BODY).status_code == 404
    assert c.get(f"/api/photos/{'b' * 32}/render.jpg").status_code == 404
    assert c.get(f"/api/photos/{'b' * 32}/render_outline.png").status_code == 404
    assert c.get("/api/photos/..%2Fetc/render.jpg").status_code in (404, 422)


def test_render_gate_queue_429(make_client: Callable[..., TestClient]) -> None:
    # 1 running + 1 queued; the third request is rejected, pose is not blocked by renders
    c = make_client(max_concurrent_render=1, render_max_queue=1, rate_render_per_min=0)
    gate = threading.Event()
    eng = RenderEngine(gate=gate)
    c.app.state.engine = eng
    pid = _upload(c)
    codes: list[int] = []
    ts = [threading.Thread(target=lambda: codes.append(_post(c, pid, BODY).status_code))
          for _ in range(2)]  # fmt: skip
    ts[0].start()
    assert eng.started.wait(5)
    ts[1].start()
    for _ in range(100):
        if c.app.state.render_gate.waiting == 1:
            break
        threading.Event().wait(0.02)
    third = _post(c, pid, BODY)
    pose = c.post(f"/api/photos/{pid}/pose", json=STATION)
    gate.set()
    for t in ts:
        t.join(10)
    assert third.status_code == 429
    assert int(third.headers["retry-after"]) >= 1
    assert "Render service is busy" in third.json()["detail"]
    assert pose.status_code == 200
    assert codes == [200, 200]


def test_render_rate_limit_429(make_client: Callable[..., TestClient]) -> None:
    c = make_client(rate_render_per_min=1)
    c.app.state.engine = RenderEngine()
    pid = _upload(c)
    assert _post(c, pid, BODY).status_code == 200
    r = _post(c, pid, BODY)
    assert r.status_code == 429 and int(r.headers["retry-after"]) >= 1


def test_render_timeout_504(make_client: Callable[..., TestClient]) -> None:
    c = make_client(render_timeout_s=0.2)
    gate = threading.Event()
    c.app.state.engine = RenderEngine(gate=gate)
    pid = _upload(c)
    r = _post(c, pid, BODY)
    gate.set()
    assert r.status_code == 504
    assert r.json()["detail"].startswith("Render exceeded")


def test_render_engine_errors_are_generic(
    make_client: Callable[..., TestClient],
) -> None:
    c = make_client()

    class Broken(RenderEngine):
        def render_now(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            raise RuntimeError("DEM cache not found in /secret/path")

    c.app.state.engine = Broken()
    pid = _upload(c)
    r = _post(c, pid, BODY)
    assert r.status_code == 503
    assert "secret" not in r.text
