"""POST /api/photos/{id}/pose/stability (pin-stability guard): cache, gate, rate limit, and its
effect on /pose and /retreat (no real DEM needed)."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from typing import Any

from fastapi.testclient import TestClient
from test_limits import FAKE_POSE, STATION, SlowEngine, _upload, make_client  # noqa: F401
from test_retreat import BODY, FAKE_RETREAT

POSE = {"yaw": 1.0, "pitch": 0.0, "roll": 0.0, "fov_deg": 50.0}


def fake_stability(stable: bool) -> dict[str, Any]:
    flags = [] if stable else ["pin_unstable"]
    jit = [{"bearing": b, "lat": 48.7, "lon": -113.7, "status": "auto" if stable else "needs_click",
            "confidence": 0.6 if stable else 0.3, "pose": POSE, "error": None}
           for b in (0.0, 90.0, 180.0, 270.0)]  # fmt: skip
    return {
        "jitter_m": 100.0, "station_utm": [300000.0, 5400000.0],
        "nominal": {"status": "auto", "confidence": 0.5, "pose": POSE}, "jitters": jit,
        "n_auto": 4 if stable else 0, "n_agree": 4 if stable else 0, "n_jitters": 4, "yaw_spread_deg": 0.4,
        "parallax_deg": 1.2, "yaw_tol_deg": 2.2, "stable": stable,
        "status": "auto" if stable else "needs_click", "guard_flags": flags,
        "guard_reason": flags[0] if flags else None,
    }  # fmt: skip


class StabilityEngine(SlowEngine):
    def __init__(self, stable: bool = True, **kw: Any):
        super().__init__(**kw)
        self.stable = stable
        self.calls: list[tuple[Any, ...]] = []
        self.retreat_kwargs: list[dict[str, Any]] = []

    def pose_stability(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(args)
        self.started.set()
        if self.gate is not None:
            self.gate.wait(10)
        return fake_stability(self.stable)

    def photo_skyline(self, *args: Any) -> list[list[float]]:
        return []

    def retreat(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        self.retreat_kwargs.append(kwargs)
        return dict(FAKE_RETREAT)


def _stab(c: TestClient, pid: str, body: dict[str, Any] = STATION) -> Any:
    return c.post(f"/api/photos/{pid}/pose/stability", json=body)


def test_stability_200_then_cached(make_client: Callable[..., TestClient]) -> None:
    c = make_client()
    eng = StabilityEngine(stable=False)
    c.app.state.engine = eng
    pid = _upload(c)
    r1 = _stab(c, pid)
    assert r1.status_code == 200, r1.text
    j = r1.json()
    assert j["status"] == "needs_click" and j["guard_flags"] == ["pin_unstable"]
    assert j["guard_reason"] == "pin_unstable" and j["cached"] is False
    assert "station_utm" not in j and len(j["jitters"]) == 4
    r2 = _stab(c, pid)
    assert r2.status_code == 200 and r2.json()["cached"] is True
    assert {k: v for k, v in r2.json().items() if k != "cached"} == {
        k: v for k, v in j.items() if k != "cached"}  # fmt: skip
    assert len(eng.calls) == 1  # second answer from meta.json
    meta = json.loads(
        (c.app.state.settings.uploads_dir / pid / "meta.json").read_text()
    )
    assert len(meta["stability"]) == 1


def test_stability_cache_is_per_pin(make_client: Callable[..., TestClient]) -> None:
    c = make_client()
    eng = StabilityEngine()
    c.app.state.engine = eng
    pid = _upload(c)
    assert _stab(c, pid).status_code == 200
    # 1 km away → other snapped station → computed again
    assert _stab(c, pid, {"lat": 48.709, "lon": -113.7}).json()["cached"] is False
    assert len(eng.calls) == 2


def test_stability_404_and_422(make_client: Callable[..., TestClient]) -> None:
    c = make_client(rate_stability_per_min=0)
    eng = StabilityEngine()
    c.app.state.engine = eng
    assert _stab(c, "a" * 32).status_code == 404
    pid = _upload(c)
    assert _stab(c, pid, {"lat": 91.0, "lon": -113.7}).status_code == 422
    assert _stab(c, pid, {"lat": 48.7}).status_code == 422
    assert not eng.calls


def test_pose_downgraded_by_cached_unstable_check(
    make_client: Callable[..., TestClient],
) -> None:
    c = make_client()
    c.app.state.engine = StabilityEngine(stable=False)
    pid = _upload(c)
    before = c.post(f"/api/photos/{pid}/pose", json=STATION).json()
    assert before["status"] == "auto" and before["guard_flags"] == []
    assert before["guard_reason"] is None
    assert _stab(c, pid).status_code == 200
    after = c.post(f"/api/photos/{pid}/pose", json=STATION).json()
    assert after["status"] == "needs_click"
    assert (
        after["guard_flags"] == ["pin_unstable"]
        and after["guard_reason"] == "pin_unstable"
    )


def test_pose_kept_auto_by_stable_check(make_client: Callable[..., TestClient]) -> None:
    c = make_client()
    c.app.state.engine = StabilityEngine(stable=True)
    pid = _upload(c)
    assert _stab(c, pid).status_code == 200
    r = c.post(f"/api/photos/{pid}/pose", json=STATION).json()
    assert r["status"] == FAKE_POSE["status"] == "auto" and r["guard_flags"] == []


def test_retreat_uses_cached_stability_for_the_same_pin(
    make_client: Callable[..., TestClient],
) -> None:
    c = make_client()
    eng = StabilityEngine()
    c.app.state.engine = eng
    pid = _upload(c)
    body = BODY | {"pose_status": "auto"}
    assert c.post(f"/api/photos/{pid}/retreat", json=body).status_code == 200
    assert eng.retreat_kwargs[-1]["stability"] is None  # not computed inside /retreat
    assert not eng.calls
    assert _stab(c, pid).status_code == 200
    assert c.post(f"/api/photos/{pid}/retreat", json=body).status_code == 200
    st = eng.retreat_kwargs[-1]["stability"]
    assert st is not None and st["guard_flags"] == []
    other = body | {"lat": 48.709}
    assert c.post(f"/api/photos/{pid}/retreat", json=other).status_code == 200
    assert eng.retreat_kwargs[-1]["stability"] is None


def test_retreat_result_guard_fields() -> None:
    from tnapi.models import RetreatResult

    doc = {k: v for k, v in FAKE_RETREAT.items() if k != "mc"} | {
        "status": "qualitative", "retreat_m": None, "minus_m": None, "plus_m": None,
        "reason": "pin_sensitive", "guard_flags": ["retreat_pin_sensitive"],
        "guard_reason": "retreat_pin_sensitive", "guard_checked": True}  # fmt: skip
    out = RetreatResult.model_validate(doc).model_dump()
    assert out["reason"] == "pin_sensitive"
    assert out["guard_flags"] == ["retreat_pin_sensitive"]
    old = RetreatResult.model_validate(
        {k: v for k, v in FAKE_RETREAT.items() if k != "mc"}
    )
    assert (
        old.guard_flags == [] and old.guard_reason is None and old.guard_checked is True
    )
    RetreatResult.model_validate(doc | {"reason": "front_inside_1966",
                                        "guard_flags": ["front_inside_1966"]})  # fmt: skip


def test_stability_has_its_own_rate_limit(
    make_client: Callable[..., TestClient],
) -> None:
    c = make_client(rate_stability_per_min=1, rate_pose_per_min=1)
    c.app.state.engine = StabilityEngine()
    pid = _upload(c)
    assert c.post(f"/api/photos/{pid}/pose", json=STATION).status_code == 200
    assert _stab(c, pid).status_code == 200  # pose quota used up: stability unaffected
    r = _stab(c, pid)
    assert r.status_code == 429 and int(r.headers["retry-after"]) >= 1


def test_stability_has_its_own_gate(make_client: Callable[..., TestClient]) -> None:
    # own gate (1 running, queue 0 here): a second check (other photo) is rejected, while a pose
    # request and a retreat (single pose slot, so they would share it) still run
    c = make_client(max_concurrent_pose=1, pose_max_queue=0, stability_max_queue=0)
    gate = threading.Event()
    eng = StabilityEngine(gate=gate)
    c.app.state.engine = eng
    pid, pid2 = _upload(c), _upload(c)
    first: dict[str, int] = {}
    t = threading.Thread(target=lambda: first.update(code=_stab(c, pid).status_code))
    t.start()
    assert eng.started.wait(5)
    second = _stab(c, pid2)
    pose = c.post(f"/api/photos/{pid}/pose", json=STATION)
    retreat = c.post(f"/api/photos/{pid}/retreat", json=BODY | {"pose_status": "auto"})
    gate.set()
    t.join(10)
    assert second.status_code == 429 and "busy" in second.json()["detail"]
    assert pose.status_code == 200
    assert retreat.status_code == 200, retreat.text
    assert first["code"] == 200


def test_stability_quota_per_photo(make_client: Callable[..., TestClient]) -> None:
    c = make_client(rate_stability_per_min=0, stability_max_per_photo=2)
    eng = StabilityEngine()
    c.app.state.engine = eng
    pid = _upload(c)
    pins = [
        {"lat": 48.7 + 0.009 * i, "lon": -113.7} for i in range(3)
    ]  # 3 snapped stations
    assert [_stab(c, pid, p).status_code for p in pins[:2]] == [200, 200]
    r = _stab(c, pid, pins[2])
    assert r.status_code == 429 and int(r.headers["retry-after"]) >= 1
    assert "limit for this photo reached (2 checks)" in r.json()["detail"]
    assert len(eng.calls) == 2
    assert _stab(c, pid, pins[0]).json()["cached"] is True  # cached pins stay available
    meta = json.loads(
        (c.app.state.settings.uploads_dir / pid / "meta.json").read_text()
    )
    assert meta["stability_calls"] == 2
    assert _stab(c, _upload(c), pins[2]).status_code == 200  # the quota is per photo


def test_stability_daily_budget(make_client: Callable[..., TestClient]) -> None:
    c = make_client(rate_stability_per_min=0, stability_daily_budget=1)
    eng = StabilityEngine()
    c.app.state.engine = eng
    assert _stab(c, _upload(c)).status_code == 200
    r = _stab(c, _upload(c))
    assert (
        r.status_code == 429
        and "Daily pin stability check budget" in r.json()["detail"]
    )
    assert len(eng.calls) == 1


def test_stability_same_pin_computed_once(
    make_client: Callable[..., TestClient],
) -> None:
    # a second request for the same photo and pin waits for the running one (no 429, no second
    # computation, no quota spent) and is answered from its cached result
    c = make_client(stability_max_queue=0)
    gate = threading.Event()
    eng = StabilityEngine(gate=gate)
    c.app.state.engine = eng
    pid = _upload(c)
    out: dict[str, Any] = {}
    t1 = threading.Thread(target=lambda: out.update(a=_stab(c, pid)))
    t1.start()
    assert eng.started.wait(5)
    t2 = threading.Thread(target=lambda: out.update(b=_stab(c, pid)))
    t2.start()
    t2.join(0.3)
    assert t2.is_alive()  # waiting for the first computation, not rejected
    gate.set()
    t1.join(10)
    t2.join(10)
    assert out["a"].status_code == 200 and out["a"].json()["cached"] is False
    assert out["b"].status_code == 200 and out["b"].json()["cached"] is True
    assert len(eng.calls) == 1
    meta = json.loads(
        (c.app.state.settings.uploads_dir / pid / "meta.json").read_text()
    )
    assert meta["stability_calls"] == 1


def test_stability_saved_after_client_timeout(
    make_client: Callable[..., TestClient],
) -> None:
    c = make_client(stability_timeout_s=0.2)
    gate = threading.Event()
    eng = StabilityEngine(gate=gate)
    c.app.state.engine = eng
    pid = _upload(c)
    assert _stab(c, pid).status_code == 504
    gate.set()
    meta_f = c.app.state.settings.uploads_dir / pid / "meta.json"
    deadline = time.monotonic() + 5
    while "stability" not in json.loads(meta_f.read_text()):
        assert time.monotonic() < deadline, (
            "result of the timed-out check was not saved"
        )
        time.sleep(0.02)
    r = _stab(c, pid)
    assert r.status_code == 200 and r.json()["cached"] is True
    assert len(eng.calls) == 1


def test_stale_stability_cache_is_a_miss(
    make_client: Callable[..., TestClient],
) -> None:
    from thennow.pose import station_key

    c = make_client()
    eng = StabilityEngine(stable=False)
    c.app.state.engine = eng
    pid = _upload(c)
    meta_f = c.app.state.settings.uploads_dir / pid / "meta.json"
    meta = json.loads(meta_f.read_text())
    old = {"stable": False, "n_agree": 0}  # older cache shape
    meta["stability"] = {station_key(STATION["lat"], STATION["lon"]): old}
    meta_f.write_text(json.dumps(meta))
    pose = c.post(f"/api/photos/{pid}/pose", json=STATION)
    assert pose.status_code == 200 and pose.json()["guard_flags"] == []
    body = BODY | {"pose_status": "auto"}
    assert c.post(f"/api/photos/{pid}/retreat", json=body).status_code == 200
    assert eng.retreat_kwargs[-1]["stability"] is None
    r = _stab(c, pid)
    assert r.status_code == 200 and r.json()["cached"] is False
    assert len(eng.calls) == 1


def test_clicked_pose_is_recorded_for_retreat(
    make_client: Callable[..., TestClient],
) -> None:
    class ClickEngine(StabilityEngine):
        def pose_clicks(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            return dict(FAKE_POSE) | {"status": "clicked"}

    c = make_client()
    c.app.state.engine = ClickEngine()
    pid = _upload(c)
    body = STATION | {"clicks": [{"px": [10, 10], "peak_id": "p1"}]}
    r = c.post(f"/api/photos/{pid}/pose/clicks", json=body)
    assert r.status_code == 200, r.text
    meta = json.loads(
        (c.app.state.settings.uploads_dir / pid / "meta.json").read_text()
    )
    assert meta["clicked_pins"] == [station_key_of(STATION)]


def station_key_of(p: dict[str, float]) -> str:
    from thennow.pose import station_key

    return station_key(p["lat"], p["lon"])


def test_stability_timeout_504(make_client: Callable[..., TestClient]) -> None:
    c = make_client(stability_timeout_s=0.2)
    gate = threading.Event()
    c.app.state.engine = StabilityEngine(gate=gate)
    pid = _upload(c)
    r = _stab(c, pid)
    gate.set()
    assert r.status_code == 504
    assert r.json()["detail"].startswith("Pin stability check exceeded")
