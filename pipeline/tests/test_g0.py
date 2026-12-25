"""G0 self-test: pose from a synthetic DEM skyline + 2 px noise must give yaw error ≤ 0.2° (100%)."""

import numpy as np
import pytest

from thennow.camera import Pose, angle_between, dir_to_pixel, pixel_to_dir
from thennow.match import estimate_pose
from thennow.render import render_panorama
from thennow.synthetic import skyline_from_pano, synthetic_terrain

W, H = 800, 560


@pytest.fixture(scope="module")
def pano():
    terrain = synthetic_terrain(seed=7)
    return render_panorama(terrain, 0.0, 0.0, max_dist=38_000.0)


def test_camera_roundtrip():
    pose = Pose(123.4, 4.0, -2.0, 47.0)
    u = np.array([0.0, 400.0, 799.0, 213.0])
    v = np.array([0.0, 280.0, 559.0, 77.0])
    az, el = pixel_to_dir(u, v, W, H, pose)
    u2, v2, front = dir_to_pixel(az, el, W, H, pose)
    assert front.all()
    np.testing.assert_allclose(u2, u, atol=1e-6)
    np.testing.assert_allclose(v2, v, atol=1e-6)
    caz, cel = pixel_to_dir(
        np.array([(W - 1) / 2]), np.array([(H - 1) / 2]), W, H, pose
    )
    assert angle_between(caz, cel, 123.4, 4.0)[0] < 1e-6


def test_pano_has_relief(pano):
    assert np.ptp(pano.el) > 3.0


# (yaw, pitch offset relative to the skyline at frame centre, roll, fov) — pitch keeps the skyline framed
CASES = [
    (15.0, -2.0, 0.0, 40.0),
    (97.3, 1.0, 1.5, 60.0),
    (181.1, -1.0, -3.0, 30.0),
    (244.6, 0.0, 2.0, 72.0),
    (301.9, -3.0, -1.0, 52.0),
    (333.3, 0.5, 4.0, 24.0),
    (52.0, 2.0, -4.5, 66.0),
    (140.0, -1.5, 3.0, 36.0),
    (210.5, 0.0, 0.0, 48.0),
    (275.2, -2.5, -2.0, 80.0),
]


@pytest.mark.parametrize("case", CASES, ids=lambda c: f"yaw{c[0]:.0f}_fov{c[3]:.0f}")
def test_g0_yaw_within_0_2deg(pano, case):
    yaw, dpitch, roll, fov = case
    truth = Pose(yaw, float(pano.lookup(np.array([yaw]))[0]) + dpitch, roll, fov)
    rng = np.random.default_rng(int(truth.yaw * 10))
    rows, valid = skyline_from_pano(pano, W, H, truth)
    assert valid.mean() > 0.8
    noisy = rows + rng.normal(0.0, 2.0, size=rows.shape)
    res = estimate_pose(noisy, valid, W, H, pano)
    yaw_err = abs(((res.pose.yaw - truth.yaw + 180.0) % 360.0) - 180.0)
    assert yaw_err <= 0.2, f"yaw err {yaw_err:.3f}° pose={res.pose}"
