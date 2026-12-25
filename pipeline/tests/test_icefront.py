"""Ice-front suggestion: VLM answer validation, gradient snap, retry/skipped (no network)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from thennow import icefront, locate, vlm

GOOD = {"visible": True, "points": [[100, 600], [300, 640], [500, 650], [700, 620]],
        "confidence": 0.7, "note": "Lower edge of the tongue."}  # fmt: skip


def _ans(**kw: object) -> str:
    return json.dumps({**GOOD, **kw})


# -- parsing / validation --------------------------------------------------------------------
def test_parse_valid_with_fences_and_prose() -> None:
    text = "Sure! ```json\n" + _ans() + "\n``` hope it helps"
    out = icefront.parse_suggestion(text)
    assert out["visible"] is True and out["points"][0] == [100.0, 600.0]
    assert out["confidence"] == 0.7 and out["note"] == "Lower edge of the tongue."


def test_parse_accepts_xy_dicts() -> None:
    pts = [{"x": x, "y": y} for x, y in GOOD["points"]]
    assert icefront.parse_suggestion(_ans(points=pts))["points"][3] == [700.0, 620.0]


def test_parse_not_visible() -> None:
    out = icefront.parse_suggestion(json.dumps(
        {"visible": False, "points": [], "confidence": 0, "note": "snow only"}))  # fmt: skip
    assert out == {
        "visible": False,
        "points": [],
        "confidence": 0.0,
        "note": "snow only",
    }


@pytest.mark.parametrize(
    "text",
    [
        "not json at all",
        '{"visible": true, "points": [[1, 2], [3, 4]',  # truncated
        _ans(points=GOOD["points"][:3]),  # < 4 points
        _ans(points=[[i * 10, 500] for i in range(13)]),  # > 12 points
        _ans(points=[[100, 600], [300, 640], [500, 1001], [700, 620]]),  # y > 1000
        _ans(points=[[-1, 600], [300, 640], [500, 650], [700, 620]]),  # x < 0
        _ans(points=[[100, 600], [500, 640], [300, 650], [700, 620]]),  # not monotonic
        _ans(points=[[100, 600], [100, 640], [300, 650], [700, 620]]),  # repeated x
        _ans(
            points=[[100, 600], [300, "640"], [500, 650], [700, 620]]
        ),  # string number
        _ans(points=[[100, 600], [300, True], [500, 650], [700, 620]]),  # bool
        _ans(points=[[100, 600, 1], [300, 640], [500, 650], [700, 620]]),  # triple
        _ans(points="100,600"),
        _ans(visible="yes"),
        _ans(confidence=1.5),
        _ans(confidence=None),
        '{"visible": true, "points": [[100, NaN], [300, 640], [500, 650], [700, 620]], '
        '"confidence": 0.5, "note": ""}',
        "{" + " " * vlm.MAX_ANSWER_CHARS + "}",
    ],
)
def test_parse_rejects(text: str) -> None:
    with pytest.raises(icefront.InvalidSuggestion):
        icefront.parse_suggestion(text)


def test_note_sanitized_and_capped() -> None:
    note = "<script>alert(1)</script>\x00\nline\u202e" + "x" * 500
    out = icefront.parse_suggestion(_ans(note=note))["note"]
    assert "<" not in out and ">" not in out and "\x00" not in out and "\n" not in out
    assert "\u202e" not in out and len(out) <= icefront.MAX_NOTE_CHARS
    assert icefront.parse_suggestion(_ans(note=123))["note"] == ""


def test_grid_to_px_stays_inside_photo() -> None:
    px = icefront.grid_to_px([[0, 0], [1000, 1000]], 1260, 894)
    assert px == [[0.0, 0.0], [1259.0, 893.0]]


# -- snap ----------------------------------------------------------------------------------
def test_snap_to_strongest_gradient_within_window() -> None:
    g = np.full((200, 100), 200, np.uint8)
    g[103:, :] = 40  # edge between rows 102/103
    out = icefront.snap_to_gradient(g, [[50.0, 100.0], [10.0, 97.0]])
    assert all(abs(y - 102.5) <= 1 for _, y in out)
    assert [x for x, _ in out] == [50.0, 10.0]


def test_snap_ignores_edges_outside_window_and_flat_bands() -> None:
    g = np.full((200, 100), 200, np.uint8)
    g[150:, :] = 40  # 50 px below: outside ±3 % (6 px)
    assert icefront.snap_to_gradient(g, [[50.0, 100.0]]) == [[50.0, 100.0]]
    flat = np.full((200, 100), 128, np.uint8)
    assert icefront.snap_to_gradient(flat, [[0.0, 0.0], [99.0, 199.0]]) == [
        [0.0, 0.0], [99.0, 199.0]]  # fmt: skip


# -- suggest: retry, skipped ------------------------------------------------------------
@pytest.fixture
def photo(tmp_path: Path) -> Path:
    a = np.full((400, 600, 3), 210, np.uint8)
    a[260:, :] = 60
    p = tmp_path / "p.jpg"
    Image.fromarray(a).save(p)
    return p


def test_suggest_ok_snaps_and_converts(photo: Path) -> None:
    # edge at row 260 of 400 = grid y ≈ 651; answers within ±3 % (12 px ≈ 30 grid units)
    pts = [[100, 630], [300, 640], [500, 660], [700, 670]]
    out = icefront.suggest_ice_front(photo, ask=lambda p, t: _ans(points=pts))
    assert out["status"] == "ok" and out["vlm_calls"] == 1
    assert out["points_norm"] == [[float(x), float(y)] for x, y in pts]
    assert len(out["points_px"]) == 4
    assert all(
        abs(y - 259.5) <= 2 for _, y in out["points_px"]
    )  # snapped onto the edge
    assert out["model"] == vlm.model_name()


def test_suggest_retries_once_then_invalid(photo: Path) -> None:
    calls: list[int] = []

    def bad(p: Path, timeout_s: float) -> str:
        calls.append(1)
        return "nope"

    out = icefront.suggest_ice_front(photo, ask=bad)
    assert out["status"] == "invalid" and out["points_px"] == [] and len(calls) == 2
    assert out["vlm_calls"] == 2


def test_suggest_retry_succeeds(photo: Path) -> None:
    answers = iter(["garbage", _ans()])
    out = icefront.suggest_ice_front(photo, ask=lambda p, t: next(answers))
    assert out["status"] == "ok" and out["vlm_calls"] == 2


def test_suggest_failed_call_is_not_retried_in_the_same_request(photo: Path) -> None:
    calls: list[int] = []

    def boom(p: Path, timeout_s: float) -> str:
        calls.append(1)
        raise ConnectionError("upstream down")

    out = icefront.suggest_ice_front(photo, ask=boom)
    assert out["status"] == "failed" and out["vlm_calls"] == 1 and len(calls) == 1


def test_suggest_reserve_refuses(photo: Path) -> None:
    def never(p: Path, timeout_s: float) -> str:
        raise AssertionError("no call after a refused reservation")

    out = icefront.suggest_ice_front(
        photo, ask=never, reserve=lambda: "vlm_budget_exhausted"
    )
    assert out["status"] == "skipped" and out["reason"] == "vlm_budget_exhausted"
    assert out["vlm_calls"] == 0
    # refused before the retry: the first (invalid) answer stands, one call spent
    grants = iter([None, "photo_limit_reached"])
    out = icefront.suggest_ice_front(
        photo, ask=lambda p, t: "bad", reserve=lambda: next(grants)
    )
    assert out["status"] == "invalid" and out["vlm_calls"] == 1


def test_suggest_deadline_caps_time_and_per_call_timeout(photo: Path) -> None:
    seen: list[float] = []

    def ask(p: Path, timeout_s: float) -> str:
        seen.append(timeout_s)
        return "bad"

    out = icefront.suggest_ice_front(photo, ask=ask, deadline_s=12.0)
    assert out["status"] == "invalid" and all(t <= 12.0 for t in seen)
    out = icefront.suggest_ice_front(photo, ask=ask, deadline_s=1.0)  # < MIN_CALL_S
    assert out["status"] == "failed" and out["vlm_calls"] == 0


def test_suggest_not_visible(photo: Path) -> None:
    ans = json.dumps(
        {"visible": False, "points": [], "confidence": 0.2, "note": "no ice"}
    )
    out = icefront.suggest_ice_front(photo, ask=lambda p, t: ans)
    assert out["status"] == "not_visible" and out["note"] == "no ice"
    assert out["confidence"] == 0.2 and out["vlm_calls"] == 1


def test_suggest_skipped_without_key(
    photo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("NEBIUS_API_KEY", raising=False)

    def no_call(*a: object, **k: object) -> str:
        raise AssertionError("VLM must not be called without a key")

    monkeypatch.setattr(vlm, "chat", no_call)
    out = icefront.suggest_ice_front(photo)
    assert out["status"] == "skipped" and out["vlm_calls"] == 0 and out["model"] is None
    assert out["reason"] == "no_api_key"


def test_suggest_uses_shared_client(
    photo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NEBIUS_API_KEY", "test-key")
    seen: dict[str, object] = {}

    def fake_chat(system: str, content: list[dict[str, object]], *, key: str,
                  max_tokens: int, json_mode: bool = True,
                  timeout_s: float = 30.0) -> str:  # fmt: skip
        seen.update(system=system, key=key, n=len(content), timeout_s=timeout_s)
        return _ans()

    monkeypatch.setattr(vlm, "chat", fake_chat)
    out = icefront.suggest_ice_front(photo)
    assert out["status"] == "ok"
    assert seen["key"] == "test-key" and "0 (left edge) to 1000" in str(seen["system"])
    assert float(seen["timeout_s"]) <= vlm.TIMEOUT_S  # type: ignore[arg-type]
    assert vlm.MAX_RETRIES == 0


# -- locate still works through the shared client ------------------------------------------
def test_locate_via_shared_client(photo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEBIUS_API_KEY", "test-key")
    ans = {"lat": 48.7, "lon": -113.7, "radius_km": 4, "place_names": ["Grinnell"],
           "view_direction_deg": None, "confidence": 0.5}  # fmt: skip
    monkeypatch.setattr(locate, "chat", lambda *a, **k: json.dumps(ans))
    assert locate.locate(photo, "caption 48.7123 N")["lat"] == 48.7
    monkeypatch.delenv("NEBIUS_API_KEY")
    assert locate.locate(photo) is None


def test_extract_json_object_skips_non_objects() -> None:
    assert vlm.extract_json_object('[1] {"a": 1}') == {"a": 1}
    with pytest.raises(ValueError):
        vlm.extract_json_object("[1, 2]")


# -- eval helpers ---------------------------------------------------------------------
def test_chamfer_and_gate() -> None:
    a = np.array([[0.0, 0.0], [100.0, 0.0]])
    assert icefront.chamfer_px(a, a) == pytest.approx(0.0)
    assert icefront.chamfer_px(a, a + [0.0, 10.0]) == pytest.approx(10.0)
    assert icefront.item_passes(0.019, -99.0) and not icefront.item_passes(0.021, 0.0)
    assert not icefront.item_passes(0.01, 101.0) and not icefront.item_passes(None, 0.0)
    assert icefront.gate_enabled([True, True, True, False, False])  # 60 %
    assert not icefront.gate_enabled(
        [True, False, False]
    ) and not icefront.gate_enabled([])
