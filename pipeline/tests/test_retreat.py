"""Raycast (pixel → DEM), glacier outlines and retreat ± Monte Carlo pose uncertainty."""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from thennow.camera import Pose, dir_to_pixel
from thennow.geo import curvature_drop, direction_to_point
from thennow.margins import Glacier, Margins, load_margins
from thennow.raycast import RayHits, cast_dirs, cast_pixels
from thennow.retreat import (
    INFERRED_WARNING,
    RetreatConfig,
    RetreatInputs,
    Station,
    _ess,
    _weighted_quantiles,
    _weights,
    flow_direction,
    margin_geometry,
    measure_retreat,
)
from thennow.synthetic import synthetic_terrain

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
W, H = 800, 560


class Slope:
    """Analytic terrain rising northwards: z = Z0 + SLOPE·y (planar, no DEM grid)."""

    Z0, SLOPE = 1200.0, 0.2

    def height(self, x: np.ndarray | float, y: np.ndarray | float) -> np.ndarray:
        x = np.asarray(x, float)
        return self.Z0 + self.SLOPE * np.asarray(y, float) + 0.0 * x


def _box(x0: float, y0: float, x1: float, y1: float, year: int = 2015,
         name: str = "Test Glacier") -> Margins:  # fmt: skip
    ring = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)
    return Margins([Glacier(name, year, (ring,))], year)


# --- raycast ------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def terrain():
    return synthetic_terrain(seed=3, size_m=30_000.0)


def _visible(terrain, cam_z: float, az: float, d: float, el: float) -> bool:
    """Independent line-of-sight check on a fine (5 m) profile."""
    s = np.arange(20.0, d - 60.0, 5.0)
    a = np.radians(az)
    h = terrain.height(np.sin(a) * s, np.cos(a) * s)
    ang = np.degrees(np.arctan2(h - curvature_drop(s) - cam_z, s))
    return bool(np.all(ang < el - 0.05))


def test_roundtrip_point_pixel_raycast_within_one_cell(terrain) -> None:
    cam_z = float(terrain.height(0.0, 0.0)) + 2.0
    res = terrain.grids[0].res
    tested = good = 0
    for az in np.arange(0.0, 360.0, 7.5):
        for d in np.arange(1500.0, 8001.0, 500.0):
            a = np.radians(az)
            px, py = np.sin(a) * d, np.cos(a) * d
            pz = float(terrain.height(px, py))
            paz, pel = direction_to_point((0.0, 0.0, cam_z), (px, py, pz))
            if not _visible(terrain, cam_z, paz, d, pel):
                continue
            pose = Pose(paz + 7.0, pel - 3.0, 1.5, 40.0)  # point off the frame centre
            u, v, front = dir_to_pixel(np.array([paz]), np.array([pel]), W, H, pose)
            assert front[0] and 0 <= u[0] < W and 0 <= v[0] < H
            hit = cast_pixels(terrain, 0.0, 0.0, cam_z, u, v, W, H, pose)
            tested += 1
            if hit.valid[0]:
                good += 1
                assert np.hypot(hit.x[0] - px, hit.y[0] - py) <= res, (az, d)
    assert tested >= 30
    assert good >= 0.9 * tested


def test_grazing_ray_rejected() -> None:
    flat = Slope()
    flat.SLOPE = 0.0  # instance override: flat plane
    cam_z = flat.Z0 + 2.0
    hits = cast_dirs(flat, 0.0, 0.0, cam_z, np.array([0.0, 0.0, 0.0]),
                     np.array([-10.0, -5.0, -1.0]))  # fmt: skip
    assert hits.valid.tolist() == [True, True, False]  # 1° incidence < 3°
    np.testing.assert_allclose(
        hits.dist[:2], 2.0 / np.tan(np.radians([10.0, 5.0])), atol=0.5
    )  # angle-space interpolation over the 4 m march step
    np.testing.assert_allclose(hits.incidence[:2], [10.0, 5.0], atol=0.1)
    up = cast_dirs(flat, 0.0, 0.0, cam_z, np.array([0.0]), np.array([1.0]))
    assert not up.valid[0]  # into the sky: no hit


def test_surface_raise_fades_in_between_200_and_600_m() -> None:
    flat = Slope()
    flat.SLOPE = 0.0
    cam_z = flat.Z0 + 200.0
    # unraised hits at 150 m (no raise), 400 m (ramp zone) and 2000 m (full raise)
    el = -np.degrees(np.arctan(200.0 / np.array([150.0, 400.0, 2000.0])))
    base = cast_dirs(flat, 0.0, 0.0, cam_z, np.zeros(3), el)
    up = cast_dirs(flat, 0.0, 0.0, cam_z, np.zeros(3), el, dz=30.0)
    assert base.valid.all() and up.valid.all()
    # rtol: Earth curvature pushes the shallow 2 km hit ≈ 3 m farther
    np.testing.assert_allclose(base.dist, [150.0, 400.0, 2000.0], atol=1.0, rtol=2e-3)
    # ramp zone: 200 − 0.5·d = 30·(d − 200)/400  →  d = 215/0.575
    np.testing.assert_allclose(up.dist, [150.0, 215.0 / 0.575, 170.0 / 0.1], atol=1.5,
                               rtol=2e-3)  # fmt: skip


# --- weighting helpers --------------------------------------------------------------------
def test_weighted_quantiles() -> None:
    x = np.arange(1.0, 101.0)
    q16, q50, q84 = _weighted_quantiles(x, np.ones_like(x), (0.16, 0.5, 0.84))
    assert q50 == pytest.approx(50.5) and q16 == pytest.approx(16.5, abs=0.5)
    assert q84 == pytest.approx(84.5, abs=0.5)
    # zero-weight samples are ignored, not used as interpolation anchors
    assert _weighted_quantiles(np.array([1.0, 2.0, 3.0]), np.array([0.0, 1.0, 0.0]),
                               (0.16, 0.5, 0.84)) == [2.0, 2.0, 2.0]  # fmt: skip
    # weights shift the median towards the heavy samples
    assert _weighted_quantiles(x, x, (0.5,))[0] > 60


def test_weights_raise_temperature_until_ess() -> None:
    costs = np.linspace(0.0, 1.0, 100)
    w, t = _weights(costs, t0=1e-4, min_ess=40)
    assert t > 1e-4 and _ess(w) >= 40
    w2, t2 = _weights(costs, t0=1e3, min_ess=40)
    assert t2 == 1e3 and _ess(w2) > 99
    # samples without a value (inf cost) get zero weight; ESS target capped by their count
    c = np.array([0.0, 0.5, np.inf, np.inf])
    w3, _ = _weights(c, t0=1e-4, min_ess=40)
    assert w3[2] == w3[3] == 0.0 and _ess(w3) >= 2 - 1e-9
    w4, t4 = _weights(np.full(3, np.inf), t0=0.02, min_ess=40)
    assert np.isinf(t4) and w4.tolist() == [1.0, 1.0, 1.0]


# --- outlines -----------------------------------------------------------------------------
def test_margins_distance_and_holes() -> None:
    outer = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], float)
    hole = np.array([[40, 40], [60, 40], [60, 60], [40, 60]], float)
    m = Margins([Glacier("g", 2015, (outer, hole))], 2015)
    x, y = np.array([10.0, 50.0, 150.0, 50.0]), np.array([10.0, 50.0, 50.0, -30.0])
    assert m.contains(x, y).tolist() == [True, False, False, False]
    np.testing.assert_allclose(m.distance(x, y), [0.0, 10.0, 50.0, 30.0])
    assert np.isinf(Margins([], 2015).distance(np.array([0.0]), np.array([0.0])))[0]


@pytest.mark.skipif(
    not (DATA / "margins" / "gnp_2015.geojson").exists(), reason="needs margins"
)
def test_usgs_margins_load() -> None:
    m15 = load_margins(DATA / "margins" / "gnp_2015.geojson")
    m66 = load_margins(DATA / "margins" / "gnp_1966.geojson")
    assert m15.year == 2015 and m66.year == 1966
    assert len(m15.glaciers) == 39 and m15.named("Grinnell Glacier").glaciers


# --- retreat (analytic slope, camera 500 m above it) -------------------------------------
# Rays at el = 0 meet the slope at y ≈ 2500 m; the 2015 outline starts at y = 3500 m.
FRONT = np.array([[100.0, (H - 1) / 2], [400.0, (H - 1) / 2], [700.0, (H - 1) / 2]])
NO_DZ = RetreatConfig(dz_max_m=0.0, n_samples=60)


def _inputs(ref: Margins, sanity: Margins | None = None) -> RetreatInputs:
    return RetreatInputs(Slope(), Station(0.0, 0.0, cam_height=500.0), Pose(0.0, 0.0, 0.0, 40.0),
                         W, H, FRONT, ref, sanity=sanity)  # fmt: skip


REF = _box(-3000.0, 3500.0, 3000.0, 6000.0)


def test_retreat_measured_on_slope() -> None:
    t = time.perf_counter()
    out = measure_retreat(_inputs(REF), "auto", NO_DZ)
    assert time.perf_counter() - t < 5.0
    assert out["status"] == "measured" and out["reason"] is None
    assert out["retreat_m"] == pytest.approx(1000, abs=10)
    assert out["valid_fraction"] == 1.0 and len(out["front_then"]) == NO_DZ.n_rays
    assert 0 < out["minus_m"] + out["plus_m"] < 200


def test_mc_deterministic_with_seed() -> None:
    a = measure_retreat(_inputs(REF), "auto", NO_DZ)
    b = measure_retreat(_inputs(REF), "auto", NO_DZ)
    c = measure_retreat(_inputs(REF), "auto", replace(NO_DZ, seed=1))
    assert a == b
    assert (a["minus_m"], a["plus_m"]) != (c["minus_m"], c["plus_m"])


def test_larger_pose_uncertainty_widens_interval() -> None:
    wide_ok = replace(NO_DZ, max_half_width_m=1e9)
    w1 = measure_retreat(_inputs(REF), "auto", wide_ok)
    w3 = measure_retreat(_inputs(REF), "auto", replace(wide_ok, sigma_scale=3.0))
    assert w3["minus_m"] + w3["plus_m"] > 2 * (w1["minus_m"] + w1["plus_m"])
    q = measure_retreat(_inputs(REF), "auto", replace(NO_DZ, sigma_scale=3.0))
    assert q["status"] == "qualitative" and q["reason"] == "uncertainty_too_large"
    assert q["direction"] == "retreated" and q["retreat_m"] is None


def test_surface_raise_brings_front_closer() -> None:
    lo = measure_retreat(_inputs(REF), "auto", NO_DZ)
    hi = measure_retreat(
        _inputs(REF), "auto", replace(NO_DZ, dz_max_m=30.0, max_half_width_m=1e9)
    )
    assert (
        hi["retreat_m"] > lo["retreat_m"]
    )  # raised surface → hits nearer → farther from 2015


def test_hits_inside_reference_outline_are_qualitative() -> None:
    inside = _box(-3000.0, 2000.0, 3000.0, 6000.0)
    out = measure_retreat(_inputs(inside), "auto", NO_DZ)
    assert out["status"] == "qualitative" and out["reason"] == "too_few_valid_rays"
    assert out["direction"] == "unknown" and out["valid_fraction"] == 0.0


def test_unconfirmed_pose_is_qualitative() -> None:
    out = measure_retreat(_inputs(REF), "needs_click", NO_DZ)
    assert out["status"] == "qualitative" and out["reason"] == "pose_unconfirmed"
    assert out["direction"] == "unknown"
    assert measure_retreat(_inputs(REF), "clicked", NO_DZ)["status"] == "measured"


def test_interval_never_below_one_dem_cell() -> None:
    out = measure_retreat(_inputs(REF), "auto", NO_DZ)
    assert out["minus_m"] >= 10 and out["plus_m"] >= 10
    assert out["mc"]["floor_m"] >= 10.0


def test_inferred_reference_picks_nearest_glacier_and_warns() -> None:
    near = _box(-3000.0, 3500.0, 3000.0, 6000.0, name="Near Glacier")
    far = _box(-3000.0, 9000.0, 3000.0, 9500.0, name="Far Glacier")
    both = Margins(near.glaciers + far.glaciers, 2015)
    out = measure_retreat(
        replace(_inputs(both), reference_inferred=True), "auto", NO_DZ
    )
    assert out["status"] == "measured" and out["reference_glacier"] == "Near Glacier"
    assert out["warnings"] == [INFERRED_WARNING]
    assert out["retreat_m"] == pytest.approx(1000, abs=10)
    named = measure_retreat(_inputs(near), "auto", NO_DZ)
    assert named["reference_glacier"] == "Near Glacier" and named["warnings"] == []


def test_inferred_reference_far_away_is_ambiguous() -> None:
    far = _box(
        -3000.0, 6000.0, 3000.0, 9000.0, name="Far Glacier"
    )  # ≈3.5 km from the front
    out = measure_retreat(replace(_inputs(far), reference_inferred=True), "auto", NO_DZ)
    assert out["status"] == "qualitative" and out["reason"] == "reference_ambiguous"
    assert out["direction"] == "unknown" and out["retreat_m"] is None
    named = measure_retreat(_inputs(far), "auto", replace(NO_DZ, max_half_width_m=1e9))
    assert named["status"] == "measured"  # a named glacier is trusted, with a warning
    assert named["warnings"] and "3000 m" in named["warnings"][0]


def test_sanity_warning_when_front_inside_1966_outline() -> None:
    old = _box(-3000.0, 1000.0, 3000.0, 6000.0, year=1966)
    out = measure_retreat(_inputs(REF, sanity=old), "auto", NO_DZ)
    assert out["warnings"] and "1966" in out["warnings"][0]
    ok = measure_retreat(_inputs(REF, sanity=_box(-3000.0, 3000.0, 3000.0, 6000.0, 1966)),
                         "auto", NO_DZ)  # fmt: skip
    assert ok["warnings"] == []


def test_terminus_metrics_and_geometry_on_slope() -> None:
    # slope rises north → flow is south; the front (across the view, E–W) lies ~1000 m south
    # of the outline: a terminus seen head-on
    out = measure_retreat(_inputs(REF), "auto", NO_DZ)
    assert out["margin_geometry"] == "terminus" and out["flow_alignment"] == 1.0
    assert out["front_flow_angle_deg"] >= 80
    assert out["terminus_point_m"] == pytest.approx(out["retreat_m"], abs=15)
    # straight front parallel to the outline: every ray ≈ the same distance (p90 is nominal,
    # retreat_m the MC median, so they agree only within a DEM cell or so)
    assert out["p90_m"] == pytest.approx(out["retreat_m"], abs=15)
    q = measure_retreat(
        _inputs(REF), "needs_click", NO_DZ
    )  # numbers only when measured
    assert q["terminus_point_m"] is None and q["p90_m"] is None
    assert q["margin_geometry"] == "terminus"


def _hits(x: np.ndarray, y: np.ndarray) -> RayHits:
    n = len(x)
    return RayHits(np.asarray(x, float), np.asarray(y, float), np.full(n, 1000.0),
                   np.full(n, 20.0), np.ones(n, bool))  # fmt: skip


def test_margin_geometry_lateral_vs_terminus() -> None:
    ref = _box(-200.0, 0.0, 200.0, 3000.0)  # tongue along y, flow south (−y)
    flow = flow_direction(Slope(), ref)
    assert flow is not None and flow == pytest.approx([0.0, -1.0], abs=1e-6)
    ys = np.linspace(500.0, 2500.0, 30)
    # former ice edge beside the tongue, along the flow (Grinnell-like): lateral
    side_x = np.full(30, 600.0)
    d = ref.distance(side_x, ys)
    g = margin_geometry(_hits(side_x, ys), np.ones(30, bool), d, ref, flow)
    assert g["margin_geometry"] == "lateral" and g["flow_alignment"] == 0.0
    # down-glacier of the tongue but still along the flow (side of a former, longer tongue,
    # retreat direction within the cone): the orientation test makes it lateral
    xs = np.linspace(150.0, 260.0, 30)
    yy = np.linspace(-200.0, -900.0, 30)
    d = ref.distance(xs, yy)
    g = margin_geometry(_hits(xs, yy), np.ones(30, bool), d, ref, flow)
    assert g["flow_alignment"] >= 0.5 and g["front_flow_angle_deg"] < 45
    assert g["margin_geometry"] == "lateral"
    # across the flow, below the snout: terminus; terminus point = most down-glacier ray
    tx = np.linspace(-180.0, 180.0, 30)
    ty = -400.0 - 0.5 * np.abs(tx)
    d = ref.distance(tx, ty)
    g = margin_geometry(_hits(tx, ty), np.ones(30, bool), d, ref, flow)
    assert g["margin_geometry"] == "terminus" and g["front_flow_angle_deg"] > 45
    assert g["terminus_point_m"] == pytest.approx(d.max())
    assert g["p90_m"] == pytest.approx(np.percentile(d, 90))
    # flat glacier → no flow direction → no geometry, p90 still given
    assert flow_direction(_Flat(), ref) is None
    g = margin_geometry(_hits(tx, ty), np.ones(30, bool), d, ref, None)
    assert g["margin_geometry"] is None and g["p90_m"] is not None


class _Flat:
    def height(self, x: np.ndarray | float, y: np.ndarray | float) -> np.ndarray:
        return np.full(np.broadcast(np.asarray(x), np.asarray(y)).shape, 1500.0)


def test_margins_nearest_point() -> None:
    m = _box(0.0, 0.0, 100.0, 100.0)
    nx, ny = m.nearest(np.array([150.0, 50.0, -10.0]), np.array([50.0, 130.0, -10.0]))
    np.testing.assert_allclose(nx, [100.0, 50.0, 0.0])
    np.testing.assert_allclose(ny, [50.0, 100.0, 0.0])


# --- golden: gallery items ---------------------------------------------------------------
GALLERY_IDS = sorted(p.stem for p in (DATA / "annotations").glob("*.json"))


@pytest.fixture(scope="module")
def engine():
    from thennow.pose import PoseEngine

    return PoseEngine(DATA)


@pytest.mark.skipif(not (DATA / "dem" / "index.json").exists(), reason="needs data/dem")
@pytest.mark.parametrize("gid", GALLERY_IDS)
def test_gallery_golden(engine, gid: str) -> None:
    doc = json.loads((DATA / "gallery" / f"{gid}.json").read_text())
    ann = json.loads((DATA / "annotations" / f"{gid}.json").read_text())
    want = doc["retreat"]
    if ann["ice_front_px"] is None:
        assert want is None and ann.get("note")
        return
    p = doc["pose"]["pose"]
    t = time.perf_counter()
    got = engine.retreat(doc["station"]["lat"], doc["station"]["lon"],
                         Pose(p["yaw"], p["pitch"], p["roll"], p["fov_deg"]),
                         doc["width"], doc["height"], np.array(ann["ice_front_px"], float),
                         np.array(doc["pose"]["skyline_px"], float),
                         status=doc["pose"]["status"], glacier=doc["glacier"])  # fmt: skip
    assert time.perf_counter() - t < 10.0
    assert got["status"] == want["status"]
    assert got["reason"] == want["reason"]
    if want["status"] == "measured":
        assert abs(got["retreat_m"] - want["retreat_m"]) <= 5
        for k in ("terminus_point_m", "p90_m"):  # nominal pose: deterministic
            assert got[k] == want[k], k
    assert got["margin_geometry"] == want["margin_geometry"]
    # Grinnell 1920 traces the north-east side of the former tongue (annotation note), not
    # the terminus: it must be flagged; the other measured items show a terminus
    expected = "lateral" if gid == "grinnell_1920_2008_2" else None
    if expected:
        assert want["margin_geometry"] == expected
    elif want["status"] == "measured":
        assert want["margin_geometry"] == "terminus"


def test_gallery_has_measured_items() -> None:
    docs = [
        json.loads((DATA / "gallery" / f"{g}.json").read_text()) for g in GALLERY_IDS
    ]
    assert len(docs) == 6 and all("retreat" in d for d in docs)
    measured = [d["retreat"] for d in docs
                if d["retreat"] and d["retreat"]["status"] == "measured"]  # fmt: skip
    assert len(measured) >= 3
    for r in measured:
        assert isinstance(r["minus_m"], int) and isinstance(r["plus_m"], int)
        assert 10 <= r["minus_m"] <= 100 and 10 <= r["plus_m"] <= 100
        assert r["retreat_m"] > 0 and r["reference_glacier"]
    # gallery items name their glacier: no inferred-reference warning
    assert all(
        INFERRED_WARNING not in (d["retreat"] or {}).get("warnings", []) for d in docs
    )
