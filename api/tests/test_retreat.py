"""POST /api/photos/{id}/retreat: validation, 404, shared pose gate (429) and rate limit."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from typing import Any

import pytest
from fastapi.testclient import TestClient
from test_limits import STATION, SlowEngine, _upload, make_client  # noqa: F401

FAKE_RETREAT: dict[str, Any] = {
    "status": "measured", "direction": "retreated", "retreat_m": 640, "minus_m": 70,
    "plus_m": 90, "reference_year": 2015, "reference_glacier": "Grinnell Glacier",
    "front_then": [{"lat": 48.76, "lon": -113.72}],
    "valid_fraction": 0.9, "terminus_point_m": 700, "p90_m": 622,
    "margin_geometry": "lateral", "flow_alignment": 1.0, "front_flow_angle_deg": 19,
    "reason": None, "warnings": ["reference_glacier_inferred"],
    "mc": {"samples": 200},  # internal diagnostics: must not leak into the response
}  # fmt: skip
# fields added after the first release of the endpoint (additive, default null)
NEW_FIELDS = ("terminus_point_m", "p90_m", "margin_geometry", "flow_alignment",
              "front_flow_angle_deg")  # fmt: skip
POSE = {"yaw": 120.0, "pitch": 1.0, "roll": 0.5, "fov_deg": 40.0}
BODY: dict[str, Any] = {
    **STATION,
    "pose": POSE,
    "pose_status": "clicked",
    "ice_front_px": [[10, 50], [60, 55], [120, 52]],
}


class RetreatEngine(SlowEngine):
    def __init__(self, *a: Any, **kw: Any):
        super().__init__(*a, **kw)
        self.calls: list[tuple[Any, ...]] = []
        self.kwargs: list[dict[str, Any]] = []

    def photo_skyline(self, *args: Any) -> list[list[float]]:
        return []

    def retreat(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(args)
        self.kwargs.append(kwargs)
        self.started.set()
        if self.gate is not None:
            self.gate.wait(10)
        return dict(FAKE_RETREAT)


def _post(c: TestClient, pid: str, body: dict[str, Any]) -> Any:
    raw = json.dumps(body)  # allow_nan: NaN/Infinity literals reach the server
    return c.post(f"/api/photos/{pid}/retreat", content=raw,
                  headers={"Content-Type": "application/json"})  # fmt: skip


def test_retreat_result_new_fields_default_to_null() -> None:
    from tnapi.models import RetreatResult

    old = {k: v for k, v in FAKE_RETREAT.items() if k not in NEW_FIELDS and k != "mc"}
    out = RetreatResult.model_validate(old).model_dump()
    assert all(out[k] is None for k in NEW_FIELDS)
    assert {k: out[k] for k in old} == old


def test_retreat_200(make_client: Callable[..., TestClient]) -> None:
    c = make_client()
    eng = RetreatEngine()
    c.app.state.engine = eng
    pid = _upload(c)
    r = _post(c, pid, BODY)
    assert r.status_code == 200, r.text
    want = {k: v for k, v in FAKE_RETREAT.items() if k != "mc"}
    # pin-stability guard fields (additive): defaults when the engine does not set them
    want |= {"guard_flags": [], "guard_reason": None, "guard_checked": True}
    assert r.json() == want
    args = eng.calls[0]
    assert args[:2] == (STATION["lat"], STATION["lon"])
    assert (args[3], args[4]) == (
        128,
        96,
    )  # photo size from storage, not from the client


@pytest.mark.parametrize(
    "patch",
    [
        {"ice_front_px": [[10, 10]]},  # fewer than 2 points
        {"ice_front_px": [[i, i] for i in range(51)]},  # more than 50
        {"ice_front_px": [[10, 10], [float("nan"), 5]]},
        {"ice_front_px": [[10, 10], [-1, 5]]},
        {"ice_front_px": [[10, 10], [128, 5]]},  # x outside the 128×96 photo
        {"ice_front_px": [[10, 10], [5, 96]]},  # y outside
        {"ice_front_px": [[10, 10, 3], [5, 6]]},
        {"pose": {**POSE, "pitch": float("inf")}},
        {"pose": {**POSE, "fov_deg": 0}},
        {"pose": {k: v for k, v in POSE.items() if k != "roll"}},
        {"lat": 91.0},
        {"lon": float("nan")},
        {"pose_status": "confirmed"},
        {"pose_status": None},
    ],
)
def test_retreat_422(
    make_client: Callable[..., TestClient], patch: dict[str, Any]
) -> None:
    c = make_client()
    eng = RetreatEngine()
    c.app.state.engine = eng
    pid = _upload(c)
    r = _post(c, pid, BODY | patch)
    assert r.status_code == 422
    assert "detail" in r.json()
    assert not eng.calls


def test_retreat_404(make_client: Callable[..., TestClient]) -> None:
    c = make_client()
    c.app.state.engine = RetreatEngine()
    assert _post(c, "a" * 32, BODY).status_code == 404


def test_retreat_shares_pose_queue_429(make_client: Callable[..., TestClient]) -> None:
    c = make_client(max_concurrent_pose=1, pose_max_queue=0)
    gate = threading.Event()
    eng = RetreatEngine(gate=gate)
    c.app.state.engine = eng
    pid = _upload(c)
    first: dict[str, int] = {}
    t = threading.Thread(target=lambda: first.update(
        code=c.post(f"/api/photos/{pid}/pose", json=STATION).status_code))  # fmt: skip
    t.start()
    assert eng.started.wait(5)
    r = _post(c, pid, BODY)
    gate.set()
    t.join(10)
    assert r.status_code == 429
    assert int(r.headers["retry-after"]) >= 1
    assert first["code"] == 200


def test_retreat_leaves_a_pose_slot_free(
    make_client: Callable[..., TestClient],
) -> None:
    # 2 slots, no queue: a running retreat may take one, a second retreat is rejected,
    # but a pose request still gets the remaining slot
    c = make_client(max_concurrent_pose=2, pose_max_queue=0)
    gate = threading.Event()
    eng = RetreatEngine(gate=gate)
    c.app.state.engine = eng
    pid = _upload(c)
    first: dict[str, int] = {}
    t = threading.Thread(
        target=lambda: first.update(code=_post(c, pid, BODY).status_code)
    )
    t.start()
    assert eng.started.wait(5)
    second = _post(c, pid, BODY)
    pose = c.post(f"/api/photos/{pid}/pose", json=STATION)
    gate.set()
    t.join(10)
    assert second.status_code == 429
    assert pose.status_code == 200
    assert first["code"] == 200


def test_retreat_has_its_own_rate_limit(make_client: Callable[..., TestClient]) -> None:
    c = make_client(rate_retreat_per_min=1, rate_pose_per_min=1)
    c.app.state.engine = RetreatEngine()
    pid = _upload(c)
    assert c.post(f"/api/photos/{pid}/pose", json=STATION).status_code == 200
    assert (
        _post(c, pid, BODY).status_code == 200
    )  # pose quota used up: retreat unaffected
    r = _post(c, pid, BODY)
    assert r.status_code == 429 and int(r.headers["retry-after"]) >= 1


@pytest.mark.parametrize("status", ["needs_click", "clicked"])
def test_retreat_timeout_504(
    make_client: Callable[..., TestClient], status: str
) -> None:
    c = make_client(
        retreat_timeout_s=0.2, retreat_guard_timeout_s=0.2, pose_timeout_s=60
    )
    gate = threading.Event()
    c.app.state.engine = RetreatEngine(gate=gate)
    pid = _upload(c)
    r = _post(c, pid, BODY | {"pose_status": status})
    gate.set()
    assert r.status_code == 504
    assert r.json()["detail"].startswith("Retreat measurement exceeded")
    assert "Pose" not in r.json()["detail"]


@pytest.mark.parametrize(
    ("status", "server_clicked", "code"),
    [("clicked", True, 200), ("clicked", False, 504), ("auto", True, 504)],
)
def test_retreat_guard_path_gets_longer_timeout(
    make_client: Callable[..., TestClient], status: str, server_clicked: bool, code: int
) -> None:
    """`clicked` runs the pin-sensitivity check (4 extra nominal retreats): it gets
    TN_RETREAT_GUARD_TIMEOUT_S only when /pose/clicks recorded a `clicked` pose for this pin on
    the server; a client merely claiming `clicked`, and `auto` without a cached stability
    result, keep the normal limit."""
    from tnapi.storage import get_photo, save_clicked_pin
    from thennow.pose import station_key

    c = make_client(
        retreat_timeout_s=0.3, retreat_guard_timeout_s=10, pose_timeout_s=60
    )
    gate = threading.Event()
    c.app.state.engine = RetreatEngine(gate=gate)
    pid = _upload(c)
    if server_clicked:
        photo = get_photo(c.app.state.settings.uploads_dir, pid)
        assert photo is not None
        save_clicked_pin(photo, station_key(STATION["lat"], STATION["lon"]))
    timer = threading.Timer(1.0, gate.set)
    timer.start()
    try:
        r = _post(c, pid, BODY | {"pose_status": status})
    finally:
        timer.cancel()
        gate.set()
    assert r.status_code == code, r.text


@pytest.mark.parametrize("status", ["auto", "clicked", "needs_click"])
def test_retreat_passes_pose_status(
    make_client: Callable[..., TestClient], status: str
) -> None:
    c = make_client()
    eng = RetreatEngine()
    c.app.state.engine = eng
    pid = _upload(c)
    assert _post(c, pid, BODY | {"pose_status": status}).status_code == 200
    assert eng.kwargs[0]["status"] == status


def test_retreat_engine_errors_are_generic(
    make_client: Callable[..., TestClient],
) -> None:
    c = make_client()

    class Broken(RetreatEngine):
        def retreat(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            raise RuntimeError("glacier outlines not found: /secret/path")

    c.app.state.engine = Broken()
    pid = _upload(c)
    r = _post(c, pid, BODY)
    assert r.status_code == 503
    assert "secret" not in r.text
