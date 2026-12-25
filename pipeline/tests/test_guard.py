"""Pin-stability guard (thennow.guard) and its use in PoseEngine.retreat."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from test_retreat import FRONT, NO_DZ, REF, _box, _inputs

from thennow import guard
from thennow.camera import Pose
from thennow.render import Panorama
from thennow.retreat import RetreatConfig, measure_retreat, nominal_retreat

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
P0 = Pose(100.0, 2.0, 0.0, 40.0)


def _run(b: float, status: str | None, yaw: float = 100.0) -> guard.JitterRun:
    pose = None if status is None else Pose(yaw, 2.0, 0.0, 40.0)
    return guard.JitterRun(b, 0.0, 0.0, status, None if status is None else 0.6, pose,
                           None if status else "outside the DEM")  # fmt: skip


# --- primitives ---------------------------------------------------------------------------
def test_jitter_offsets_are_100m_nesw() -> None:
    offs = guard.jitter_offsets()
    assert [b for b, _, _ in offs] == [0.0, 90.0, 180.0, 270.0]
    assert [(round(dx), round(dy)) for _, dx, dy in offs] == [(0, 100), (100, 0), (0, -100),
                                                              (-100, 0)]  # fmt: skip


def test_yaw_agreement_is_circular() -> None:
    p = Pose(359.5, 2.0, 0.0, 40.0)
    runs = [_run(0, "auto", 0.5), _run(90, "needs_click", 1.0), _run(180, None),
            _run(270, "auto", 200.0)]  # fmt: skip
    out = guard.assess_pose(
        "auto", p, runs, parallax=0.2
    )  # |Δyaw| 1.0, 1.5, 159.5; tol 1.2
    assert out["n_agree"] == 1 and out["yaw_spread_deg"] == pytest.approx(159.5)
    assert out["status"] == "needs_click"
    assert guard.assess_pose("auto", p, runs, parallax=1.0)["n_agree"] == 2  # tol 2.0


def test_parallax_from_skyline_distance() -> None:
    n = 3600
    pano = Panorama(np.zeros(n), np.full(n, 5000.0), 0.1, 2000.0)
    assert guard.parallax_deg(pano, P0, 800, 600) == pytest.approx(
        np.degrees(np.arctan(0.02))
    )
    near = Panorama(np.zeros(n), np.full(n, 1000.0), 0.1, 2000.0)
    assert guard.parallax_deg(near, P0, 800, 600) > guard.parallax_deg(
        pano, P0, 800, 600
    )


# --- pose rule ------------------------------------------------------------------------------
def test_stable_auto_pose_stays_auto() -> None:
    runs = [
        _run(b, "auto", 100.0 + d)
        for b, d in ((0, 0.3), (90, -0.4), (180, 0.2), (270, 0.5))
    ]
    out = guard.assess_pose("auto", P0, runs, parallax=1.0)
    assert out["stable"] and out["status"] == "auto" and out["guard_flags"] == []
    assert out["n_auto"] == 4 and out["n_agree"] == 4
    assert out["yaw_spread_deg"] == pytest.approx(0.5)  # largest |Δyaw| to the pin pose
    assert out["yaw_tol_deg"] == pytest.approx(2.0)


def test_two_agreeing_jitters_suffice_whatever_their_status() -> None:
    # skyline confidence legitimately drops when the camera moves 100 m: status is not used
    runs = [_run(0, "needs_click", 100.4), _run(90, "needs_click", 99.2),
            _run(180, "auto", 130.0), _run(270, None)]  # fmt: skip
    out = guard.assess_pose("auto", P0, runs, parallax=1.0)
    assert out["stable"] and out["status"] == "auto" and out["n_auto"] == 1


def test_fewer_than_two_agreeing_jitters_downgrade() -> None:
    runs = [_run(0, "auto", 100.0), _run(90, "auto", 104.0), _run(180, "auto", 96.0),
            _run(270, None)]  # fmt: skip
    out = guard.assess_pose(
        "auto", P0, runs, parallax=2.0
    )  # tol 3°: only bearing 0 agrees
    assert not out["stable"] and out["status"] == "needs_click" and out["n_agree"] == 1
    assert (
        out["guard_flags"] == ["pin_unstable"] and out["guard_reason"] == "pin_unstable"
    )
    assert guard.assess_pose("auto", P0, runs, parallax=3.1)["stable"]  # 4.0 ≤ 3.1 + 1


def test_needs_click_nominal_gets_no_flag() -> None:
    out = guard.assess_pose(
        "needs_click", P0, [_run(b, None) for b in (0, 90, 180, 270)], 1.0
    )
    assert (
        not out["stable"]
        and out["status"] == "needs_click"
        and out["guard_flags"] == []
    )


# --- retreat rule ---------------------------------------------------------------------------
def test_retreat_flags() -> None:
    assert guard.retreat_flags(400.0, [420.0, 380.0, 450.0, 400.0], 0.1) == []
    # one outlier (or one unmeasurable pin) is tolerated: the median deviation decides
    assert guard.retreat_flags(400.0, [700.0, 400.0, 400.0, 410.0], 0.1) == []
    assert guard.retreat_flags(400.0, [None, 400.0, 400.0, 400.0], None) == []
    assert guard.retreat_flags(400.0, [470.0, 470.0, 470.0, 400.0], 0.1) == [
        "retreat_pin_sensitive"]  # fmt: skip
    assert guard.retreat_flags(400.0, [None, 700.0, 400.0, 400.0], None) == [
        "retreat_pin_sensitive"]  # fmt: skip
    assert guard.retreat_flags(400.0, [], 0.6) == ["front_inside_1966"]
    assert (
        guard.retreat_flags(400.0, [], 0.5) == []
    )  # official station: no jitter values


def test_apply_retreat_guard_turns_measured_qualitative() -> None:
    base = {"status": "measured", "direction": "retreated", "retreat_m": 650, "minus_m": 40,
            "plus_m": 50, "terminus_point_m": 700, "p90_m": 800, "reason": None}  # fmt: skip
    out = guard.apply_retreat_guard(dict(base), ["retreat_pin_sensitive"])
    assert out["status"] == "qualitative" and out["reason"] == "pin_sensitive"
    assert out["direction"] == "retreated" and out["retreat_m"] is None
    assert (
        out["terminus_point_m"] is None
        and out["guard_reason"] == "retreat_pin_sensitive"
    )
    both = guard.apply_retreat_guard(
        dict(base), ["retreat_pin_sensitive", "front_inside_1966"]
    )
    assert both["reason"] == "front_inside_1966" and both["direction"] == "unknown"
    assert both["guard_flags"] == ["front_inside_1966", "retreat_pin_sensitive"]
    clean = guard.apply_retreat_guard(dict(base), [])
    assert clean["status"] == "measured" and clean["retreat_m"] == 650
    assert clean["guard_flags"] == [] and clean["guard_reason"] is None
    q = guard.apply_retreat_guard(base | {"status": "qualitative", "reason": "pose_unconfirmed"},
                                  ["pin_unstable"])  # fmt: skip
    assert q["reason"] == "pose_unconfirmed" and q["guard_reason"] == "pin_unstable"


def test_nominal_retreat_and_1966_share_on_slope() -> None:
    out = measure_retreat(_inputs(REF), "auto", NO_DZ)
    nom = nominal_retreat(_inputs(REF), NO_DZ)
    assert nom == pytest.approx(out["nominal_m"], abs=0.1)
    assert nom == pytest.approx(out["retreat_m"], abs=10)
    assert out["inside_1966_frac"] is None  # no 1966 outlines given
    old = _box(-3000.0, 1000.0, 3000.0, 6000.0, year=1966)
    assert (
        measure_retreat(_inputs(REF, sanity=old), "auto", NO_DZ)["inside_1966_frac"]
        == 1.0
    )
    inside = _box(-3000.0, 2000.0, 3000.0, 6000.0)
    assert nominal_retreat(_inputs(inside), NO_DZ) is None
    assert FRONT.shape == (3, 2)


# --- PoseEngine.retreat on real data -------------------------------------------------------
GAL = DATA / "gallery" / "chaney_1911_2005.json"
ANN = DATA / "annotations" / "chaney_1911_2005.json"
real = pytest.mark.skipif(
    not (DATA / "dem" / "index.json").exists() or not GAL.exists() or not ANN.exists(),
    reason="needs data/dem, the gallery and its annotations",
)


@pytest.fixture(scope="module")
def chaney():
    from thennow.pose import PoseEngine

    doc, ann = json.loads(GAL.read_text()), json.loads(ANN.read_text())
    p = doc["pose"]["pose"]
    pose = Pose(p["yaw"], p["pitch"], p["roll"], p["fov_deg"])
    return PoseEngine(DATA), doc, np.array(ann["ice_front_px"], float), pose


def _stability(lat: float, lon: float, pose: Pose, flags: list[str]) -> dict:
    from thennow.geo import ll_to_utm, utm_to_ll

    x, y = (float(t) for t in ll_to_utm(lat, lon))
    jit = []
    for b, dx, dy in guard.jitter_offsets():
        jl, jo = (
            float(t)
            for t in utm_to_ll(round(x / 50) * 50 + dx, round(y / 50) * 50 + dy)
        )
        jit.append({"bearing": b, "lat": jl, "lon": jo, "status": "auto", "confidence": 0.7,
                    "pose": {"yaw": pose.yaw, "pitch": pose.pitch, "roll": pose.roll,
                             "fov_deg": pose.fov}, "error": None})  # fmt: skip
    return {"jitters": jit, "guard_flags": flags}


def _retreat(chaney, **kw):
    eng, doc, front, pose = chaney
    st = doc["station"]
    return eng.retreat(st["lat"], st["lon"], kw.pop("pose", pose), doc["width"], doc["height"],
                       front, np.array(doc["pose"]["skyline_px"], float),
                       glacier=doc["glacier"], cfg=RetreatConfig(n_samples=40), **kw)  # fmt: skip


@real
def test_official_station_is_not_jittered(chaney) -> None:
    out = _retreat(chaney, status="auto", station_source="official_station")
    assert (
        out["status"] == "measured"
        and out["guard_flags"] == []
        and out["guard_checked"]
    )
    assert "jitter_nominal_m" not in out


@real
def test_auto_without_stability_is_unchecked(chaney) -> None:
    out = _retreat(chaney, status="auto")
    assert out["status"] == "measured" and out["guard_checked"] is False
    assert "jitter_nominal_m" not in out


@real
def test_unstable_pin_makes_auto_pose_unconfirmed(chaney) -> None:
    _, doc, _, pose = chaney
    st = doc["station"]
    out = _retreat(chaney, status="auto",
                   stability=_stability(st["lat"], st["lon"], pose, ["pin_unstable"]))  # fmt: skip
    assert out["status"] == "qualitative" and out["reason"] == "pose_unconfirmed"
    assert (
        out["guard_flags"] == ["pin_unstable"] and out["guard_reason"] == "pin_unstable"
    )


@real
def test_jittered_retreats_are_compared(chaney) -> None:
    _, doc, _, pose = chaney
    st = doc["station"]
    out = _retreat(
        chaney, status="auto", stability=_stability(st["lat"], st["lon"], pose, [])
    )
    assert len(out["jitter_nominal_m"]) == 4 and out["guard_checked"]
    rel = [
        np.inf if j is None else abs(j - out["nominal_m"]) / out["nominal_m"]
        for j in out["jitter_nominal_m"]
    ]
    want = "retreat_pin_sensitive" in out["guard_flags"]
    assert want == (np.median(rel) > guard.RETREAT_REL_TOL)
    assert (out["status"] == "qualitative") == want
    # a clicked pose is held fixed at the jittered pins (no stability result needed)
    clicked = _retreat(chaney, status="clicked")
    assert len(clicked["jitter_nominal_m"]) == 4 and clicked["guard_checked"]
