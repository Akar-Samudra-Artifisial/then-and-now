"""POST /api/photos/{id}/ice-front: skipped without key, cache + ≤ 2 VLM calls, gate, limits,
and the edited suggestion fed into /retreat (no network, no DEM)."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from typing import Any

import pytest
from fastapi.testclient import TestClient
from test_limits import STATION, _upload, make_client  # noqa: F401
from test_retreat import POSE, RetreatEngine, _post

from tnapi import main as tn_main
from tnapi.limits import Busy

# fixture photo from test_limits._png is 128 × 96
GOOD = {"visible": True, "points": [[100, 600], [300, 640], [500, 650], [700, 620]],
        "confidence": 0.7, "note": "Lower edge of the tongue."}  # fmt: skip
BASE = {"rate_ice_front_per_min": 0}


def _fake_chat(answers: list[str], calls: list[int]) -> Callable[..., str]:
    def chat(*a: Any, **k: Any) -> str:
        calls.append(1)
        return answers[min(len(calls), len(answers)) - 1]

    return chat


def _meta(c: TestClient, pid: str) -> dict[str, Any]:
    f = c.app.state.settings.uploads_dir / pid / "meta.json"
    return json.loads(f.read_text())


def test_skipped_without_key_is_not_cached(
    make_client: Callable[..., TestClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("NEBIUS_API_KEY", raising=False)
    c = make_client(**BASE)
    pid = _upload(c)
    r = c.post(f"/api/photos/{pid}/ice-front")
    assert r.status_code == 200
    assert r.json() == {"status": "skipped", "points_px": [], "points_norm": [],
                        "width": 128, "height": 96, "confidence": None, "note": None,
                        "model": None, "vlm_calls": 0, "reason": "no_api_key",
                        "retry_allowed": False, "auto_suggest": False}  # fmt: skip
    assert "ice_front" not in _meta(c, pid)


def test_ok_is_cached_single_call(
    make_client: Callable[..., TestClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NEBIUS_API_KEY", "test-key")
    calls: list[int] = []
    monkeypatch.setattr(
        tn_main.icefront.vlm, "chat", _fake_chat([json.dumps(GOOD)], calls)
    )
    c = make_client(**BASE)
    pid = _upload(c)
    a = c.post(f"/api/photos/{pid}/ice-front").json()
    b = c.post(f"/api/photos/{pid}/ice-front").json()
    assert a == b and a["status"] == "ok" and len(calls) == 1
    assert len(a["points_px"]) == 4 and a["points_norm"][0] == [100.0, 600.0]
    assert all(0 <= x <= 127 and 0 <= y <= 95 for x, y in a["points_px"])
    assert a["model"] and a["vlm_calls"] == 1 and a["confidence"] == 0.7
    assert _meta(c, pid)["ice_front"]["status"] == "ok"


def test_invalid_answers_spend_at_most_two_calls(
    make_client: Callable[..., TestClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NEBIUS_API_KEY", "test-key")
    calls: list[int] = []
    bad = json.dumps({**GOOD, "points": GOOD["points"][:2]})  # < 4 points
    monkeypatch.setattr(tn_main.icefront.vlm, "chat", _fake_chat([bad], calls))
    c = make_client(**BASE)
    pid = _upload(c)
    out = [c.post(f"/api/photos/{pid}/ice-front").json() for _ in range(3)]
    assert all(o["status"] == "invalid" and o["points_px"] == [] for o in out)
    assert len(calls) == 2 and out[0]["vlm_calls"] == 2


def test_upstream_errors_are_generic(
    make_client: Callable[..., TestClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NEBIUS_API_KEY", "test-key")

    def boom(*a: Any, **k: Any) -> str:
        raise ConnectionError("upstream refused secret-detail")

    monkeypatch.setattr(tn_main.icefront.vlm, "chat", boom)
    c = make_client(**BASE)
    pid = _upload(c)
    r = c.post(f"/api/photos/{pid}/ice-front")
    assert r.status_code == 200 and r.json()["status"] == "failed"
    assert "secret-detail" not in r.text


def test_failed_is_not_cached_but_photo_limit_holds(
    make_client: Callable[..., TestClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NEBIUS_API_KEY", "test-key")
    calls: list[int] = []

    def boom(*a: Any, **k: Any) -> str:
        calls.append(1)
        raise TimeoutError("slow upstream")

    monkeypatch.setattr(tn_main.icefront.vlm, "chat", boom)
    c = make_client(**BASE)
    pid = _upload(c)
    a = c.post(f"/api/photos/{pid}/ice-front").json()
    assert (
        a["status"] == "failed" and a["vlm_calls"] == 1 and a["retry_allowed"] is True
    )
    assert "ice_front" not in _meta(c, pid) and _meta(c, pid)["ice_front_calls"] == 1
    b = c.post(f"/api/photos/{pid}/ice-front").json()  # "Ask again" → a new call
    assert (
        b["status"] == "failed" and b["vlm_calls"] == 2 and b["retry_allowed"] is False
    )
    for _ in range(3):  # limit reached: no further calls
        r = c.post(f"/api/photos/{pid}/ice-front").json()
        assert r["status"] == "failed" and r["reason"] == "photo_limit_reached"
    assert len(calls) == 2


def test_ask_again_after_failure_can_succeed(
    make_client: Callable[..., TestClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NEBIUS_API_KEY", "test-key")
    calls: list[int] = []

    def flaky(*a: Any, **k: Any) -> str:
        calls.append(1)
        if len(calls) == 1:
            raise ConnectionError("blip")
        return json.dumps(GOOD)

    monkeypatch.setattr(tn_main.icefront.vlm, "chat", flaky)
    c = make_client(**BASE)
    pid = _upload(c)
    assert c.post(f"/api/photos/{pid}/ice-front").json()["status"] == "failed"
    ok = [c.post(f"/api/photos/{pid}/ice-front").json() for _ in range(2)]
    assert all(o["status"] == "ok" and o["vlm_calls"] == 2 for o in ok)
    assert len(calls) == 2


def test_old_cache_without_status_reads_as_failed(
    make_client: Callable[..., TestClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("NEBIUS_API_KEY", raising=False)
    c = make_client(**BASE)
    pid = _upload(c)
    f = c.app.state.settings.uploads_dir / pid / "meta.json"
    f.write_text(json.dumps({**_meta(c, pid), "ice_front": {"points_px": [[1, 1]]}}))
    r = c.post(f"/api/photos/{pid}/ice-front").json()
    assert r["status"] == "failed" and r["points_px"] == []


def test_daily_vlm_budget_shared_by_locate_and_ice_front(
    make_client: Callable[..., TestClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NEBIUS_API_KEY", "test-key")
    chat_calls: list[int] = []
    monkeypatch.setattr(
        tn_main.icefront.vlm, "chat", _fake_chat([json.dumps(GOOD)], chat_calls)
    )
    monkeypatch.setattr(tn_main.vlm, "locate", lambda image, caption=None: {
        "lat": 48.75, "lon": -113.8, "radius_km": 5.0, "place_names": [],
        "view_direction_deg": None, "confidence": 0.6})  # fmt: skip
    c = make_client(**BASE, vlm_daily_budget=1)
    pid = _upload(c)
    assert (
        c.post(f"/api/photos/{pid}/locate").json()["status"] == "ok"
    )  # uses the budget
    r = c.post(f"/api/photos/{pid}/ice-front").json()
    assert r["status"] == "skipped" and r["reason"] == "vlm_budget_exhausted"
    assert r["retry_allowed"] is True and r["vlm_calls"] == 0 and chat_calls == []
    assert "ice_front" not in _meta(c, pid)
    pid2 = _upload(c)
    loc = c.post(f"/api/photos/{pid2}/locate")
    assert loc.status_code == 429 and int(loc.headers["retry-after"]) >= 1
    assert "budget" in loc.json()["detail"]


def test_parallel_requests_respect_photo_limit_and_keep_locate_cache(
    make_client: Callable[..., TestClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NEBIUS_API_KEY", "test-key")
    release = threading.Event()
    calls: list[int] = []
    lock = threading.Lock()

    def slow_bad(*a: Any, **k: Any) -> str:
        with lock:
            calls.append(1)
        release.wait(5)
        return "not json"  # invalid → retried once, then cached as invalid

    def fake_locate(image: Any, caption: str | None = None) -> dict[str, Any]:
        release.wait(5)
        return {"lat": 48.75, "lon": -113.8, "radius_km": 5.0, "place_names": [],
                "view_direction_deg": None, "confidence": 0.6}  # fmt: skip

    monkeypatch.setattr(tn_main.icefront.vlm, "chat", slow_bad)
    monkeypatch.setattr(tn_main.vlm, "locate", fake_locate)
    c = make_client(**BASE, max_concurrent_locate=4)
    pid = _upload(c)
    codes: list[int] = []

    def hit(path: str) -> None:
        r = c.post(f"/api/photos/{pid}/{path}")
        with lock:
            codes.append(r.status_code)

    ts = [threading.Thread(target=hit, args=(p,))
          for p in ["ice-front"] * 6 + ["locate"] * 2]  # fmt: skip
    for t in ts:
        t.start()
    time.sleep(0.5)
    release.set()
    for t in ts:
        t.join(10)
    assert len(calls) <= 2 and codes.count(200) >= 2
    assert set(codes) <= {200, 429}
    m = _meta(c, pid)
    assert m["locate"]["status"] == "ok"  # not lost by the ice-front write
    assert m["ice_front"]["status"] == "invalid" and m["ice_front_calls"] == 2
    out = c.post(f"/api/photos/{pid}/ice-front").json()
    assert out["status"] == "invalid" and len(calls) == 2


def test_meta_updates_from_threads_are_not_lost(
    make_client: Callable[..., TestClient],
) -> None:
    from tnapi.storage import get_photo, save_locate, update_meta

    c = make_client(**BASE)
    pid = _upload(c)
    photo = get_photo(c.app.state.settings.uploads_dir, pid)
    assert photo is not None

    def bump(m: dict[str, Any]) -> None:
        m["n"] = m.get("n", 0) + 1

    def loc(i: int) -> None:
        save_locate(photo, {"status": "error", "attempts": i})

    ts = [threading.Thread(target=update_meta, args=(photo, bump)) for _ in range(40)]
    ts += [threading.Thread(target=loc, args=(i,)) for i in range(10)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(10)
    m = _meta(c, pid)
    assert m["n"] == 40 and m["locate"]["status"] == "error"


def test_daily_budget_resets_per_utc_day() -> None:
    from tnapi.limits import DailyBudget

    now = [86_400.0 * 10 + 5]
    b = DailyBudget(2, clock=lambda: now[0])
    assert b.take() and b.take() and not b.take() and b.exhausted()
    assert b.retry_after() == 86_400 - 5
    now[0] += 86_400
    assert not b.exhausted() and b.take()
    assert DailyBudget(0).take() and not DailyBudget(0).exhausted()


def test_auto_suggest_flag_from_gate_file(
    make_client: Callable[..., TestClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("NEBIUS_API_KEY", raising=False)
    c = make_client(**BASE)
    pid = _upload(c)
    gate = c.app.state.settings.ice_front_gate_file
    gate.parent.mkdir(parents=True)
    gate.write_text(json.dumps({"auto_suggest_enabled": True}))
    assert c.post(f"/api/photos/{pid}/ice-front").json()["auto_suggest"] is True
    gate.write_text("{broken")
    assert c.post(f"/api/photos/{pid}/ice-front").json()["auto_suggest"] is False


def test_own_rate_bucket_and_shared_vlm_gate(
    make_client: Callable[..., TestClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("NEBIUS_API_KEY", raising=False)
    c = make_client(rate_ice_front_per_min=1, rate_locate_per_min=1)
    pid = _upload(c)
    assert c.post(f"/api/photos/{pid}/locate").status_code == 200
    assert c.post(f"/api/photos/{pid}/ice-front").status_code == 200  # own bucket
    assert c.post(f"/api/photos/{pid}/ice-front").status_code == 429

    class BusyGate:
        async def acquire(self) -> None:
            raise Busy(15)

    monkeypatch.setenv("NEBIUS_API_KEY", "test-key")
    c2 = make_client(**BASE)
    c2.app.state.locate_gate = BusyGate()
    pid2 = _upload(c2)
    r = c2.post(f"/api/photos/{pid2}/ice-front")
    assert r.status_code == 429 and int(r.headers["retry-after"]) >= 1


def test_404_and_id_validation(make_client: Callable[..., TestClient]) -> None:
    c = make_client(**BASE)
    assert c.post(f"/api/photos/{'a' * 32}/ice-front").status_code == 404
    assert c.post("/api/photos/nothex/ice-front").status_code == 422


def test_edited_suggestion_feeds_retreat(
    make_client: Callable[..., TestClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Flow pose → suggestion → user edit → retreat with the user's own polyline."""
    monkeypatch.setenv("NEBIUS_API_KEY", "test-key")
    monkeypatch.setattr(
        tn_main.icefront.vlm, "chat", _fake_chat([json.dumps(GOOD)], [])
    )
    c = make_client(**BASE, rate_retreat_per_min=0)
    eng = RetreatEngine()
    c.app.state.engine = eng
    pid = _upload(c)
    pts = c.post(f"/api/photos/{pid}/ice-front").json()["points_px"]
    edited = [
        *pts[:2],
        [64.5, 70.25],
        *pts[2:],
    ]  # user inserts a point (floats allowed)
    body = {**STATION, "pose": POSE, "pose_status": "auto", "ice_front_px": edited}
    r = _post(c, pid, body)
    assert r.status_code == 200, r.text
    sent = eng.calls[0][5]
    assert [list(map(float, p)) for p in sent] == [list(map(float, p)) for p in edited]
    for bad in ([[0, 0]], [[0, 0], [128, 10]], [[0, 0], [10, float("nan")]]):
        assert _post(c, pid, {**body, "ice_front_px": bad}).status_code == 422
