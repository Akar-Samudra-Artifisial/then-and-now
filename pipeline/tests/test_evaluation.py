"""Metric helpers of the offline evaluation (thennow.evaluation)."""

import math

import numpy as np
import pytest

from thennow.camera import Pose, dir_to_pixel
from thennow.evaluation import (
    Gcp,
    OperatingPoint,
    accepts,
    auroc,
    clopper_pearson,
    front_consistency,
    gcp_errors,
    median_error,
    pin_offsets,
    select_operating_point,
    selective_precision,
    wilson,
)
from thennow.margins import Glacier, Margins

W, H = 1000, 600
POSE = Pose(120.0, 2.0, 1.0, 50.0)


def _gcps(pose: Pose) -> list[Gcp]:
    az = np.array([105.0, 118.0, 131.0])
    el = np.array([4.0, 6.5, 3.0])
    u, v, _ = dir_to_pixel(az, el, W, H, pose)
    return [
        Gcp(float(a), float(b), float(c), float(d)) for a, b, c, d in zip(u, v, az, el)
    ]


def test_gcp_errors_zero_at_true_pose_and_track_yaw_offset() -> None:
    g = _gcps(POSE)
    assert np.allclose(gcp_errors(POSE, g, W, H), 0.0, atol=1e-6)
    off = Pose(POSE.yaw + 1.5, POSE.pitch, POSE.roll, POSE.fov)
    assert median_error(off, g, W, H) == pytest.approx(1.5, abs=0.1)


def test_median_error_needs_points() -> None:
    with pytest.raises(ValueError):
        median_error(POSE, [], W, H)


def test_wilson_bounds() -> None:
    lo, hi = wilson(6, 14)
    assert 0.0 < lo < 6 / 14 < hi < 1.0
    assert wilson(0, 5)[0] == 0.0 and wilson(5, 5)[1] == 1.0
    assert all(math.isnan(t) for t in wilson(0, 0))
    with pytest.raises(ValueError):
        wilson(3, 2)


def test_clopper_pearson_exact_bounds() -> None:
    lo, hi = clopper_pearson(8, 10)
    assert lo == pytest.approx(0.4439, abs=1e-4) and hi == pytest.approx(
        0.9748, abs=1e-4
    )
    # closed forms at the edges: k = 0 → upper = 1 − (α/2)^(1/n); k = n → lower = (α/2)^(1/n)
    assert clopper_pearson(0, 10) == pytest.approx((0.0, 1 - 0.025 ** (1 / 10)))
    assert clopper_pearson(10, 10) == pytest.approx((0.025 ** (1 / 10), 1.0))
    assert (
        clopper_pearson(6, 14)[0] < wilson(6, 14)[0]
    )  # exact interval is the wider one
    assert all(math.isnan(t) for t in clopper_pearson(0, 0))
    with pytest.raises(ValueError):
        clopper_pearson(3, 2)


def test_select_operating_point_max_coverage_at_target() -> None:
    conf = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4]
    ok = [True, True, False, True, True, False]
    agree = [4, 4, 0, 3, 2, 4]
    # without the guard the highest coverage with precision ≥ 0.75 is t = 0.5 (4/5)
    assert select_operating_point(conf, agree, ok, (0,), 0.75) == OperatingPoint(0.5, 0)
    # with the guard the wrong 0.7 pose (0 agreeing pins) is dropped → 4/4 down to 0.5
    op = select_operating_point(conf, agree, ok, (0, 1, 2), 0.95)
    assert op == OperatingPoint(0.5, 2)
    assert accepts(op, 0.5, 2) and not accepts(op, 0.7, 0) and not accepts(op, 0.4, 4)


def test_select_operating_point_falls_back_to_most_precise() -> None:
    # no rule reaches 100 %: the most precise one (2/3 at t = 0.6) wins over higher coverage
    conf, ok = [0.9, 0.8, 0.6, 0.5], [False, True, True, False]
    assert select_operating_point(conf, [0] * 4, ok, (0,), 1.0) == OperatingPoint(
        0.6, 0
    )
    with pytest.raises(ValueError):
        select_operating_point([], [], [], (0,), 0.9)


def test_auroc() -> None:
    assert auroc([0.9, 0.8, 0.1, 0.2], [True, True, False, False]) == 1.0
    assert auroc([0.5, 0.5], [True, False]) == 0.5
    assert auroc([0.3], [True]) is None


def test_selective_precision() -> None:
    r = selective_precision([0.9, 0.5, 0.2, 0.6], [True, False, False, True], 0.55)
    assert r["accepted"] == 2 and r["coverage"] == 0.5 and r["precision"] == 1.0
    assert selective_precision([0.1], [True], 0.5)["precision"] is None


def test_pin_offsets_deterministic_and_on_circle() -> None:
    a = pin_offsets(7, [100, 250], 4)
    assert a == pin_offsets(7, [100, 250], 4)
    assert len(a) == 8
    for r, b, dx, dy in a:
        assert math.hypot(dx, dy) == pytest.approx(r)
        assert 0.0 <= b < 360.0


def _square(x0: float, y0: float, s: float, year: int) -> Margins:
    ring = np.array([[x0, y0], [x0 + s, y0], [x0 + s, y0 + s], [x0, y0 + s]], float)
    return Margins([Glacier("G", year, (ring,))], year)


def test_front_consistency() -> None:
    ref = _square(0, 0, 100, 2015)  # 2015 outline inside the larger 1966 one
    old = _square(-200, -200, 500, 1966)
    # then-front 400 m west of the 2015 outline, outside the 1966 outline (which reaches x=-200)
    r = front_consistency(np.array([-400.0, -400.0]), np.array([20.0, 80.0]), ref, old)
    assert r["inside_1966_frac"] == 0.0
    assert r["d_2015_median_m"] == pytest.approx(400.0)
    assert r["gap_1966_2015_median_m"] == pytest.approx(200.0)
    assert r["excess_median_m"] == pytest.approx(200.0)
    empty = front_consistency(np.zeros(0), np.zeros(0), ref, old)
    assert empty["d_2015_median_m"] is None
