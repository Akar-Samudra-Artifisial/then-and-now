"""Click-pose unit tests: clicks from a known pose → pose recovered within 0.2°."""

import numpy as np
import pytest

from thennow.camera import Pose, pixel_to_dir
from thennow.match import yaw_dist
from thennow.clicks import (
    Click,
    align_to_click,
    click_errors,
    fit_clicks,
    pose_multi_click,
    pose_one_click,
)
from thennow.render import render_panorama
from thennow.synthetic import skyline_from_pano, synthetic_terrain

W, H = 800, 560
TRUTH = Pose(97.3, 2.0, 1.5, 45.0)


def _clicks(pose: Pose, pix: list[tuple[float, float]]) -> list[Click]:
    u = np.array([p[0] for p in pix])
    v = np.array([p[1] for p in pix])
    a, e = pixel_to_dir(u, v, W, H, pose)
    return [
        Click(float(uu), float(vv), float(aa), float(ee))
        for uu, vv, aa, ee in zip(u, v, a, e)
    ]


def _close(p: Pose, q: Pose, tol: float = 0.2) -> None:
    assert yaw_dist(p.yaw, q.yaw) <= tol
    assert abs(p.pitch - q.pitch) <= tol
    assert abs(p.roll - q.roll) <= tol
    assert abs(p.fov - q.fov) <= tol


@pytest.fixture(scope="module")
def scene():
    pano = render_panorama(synthetic_terrain(seed=7), 0.0, 0.0, max_dist=38_000.0)
    truth = Pose(
        TRUTH.yaw, float(pano.lookup(np.array([TRUTH.yaw]))[0]) + 1.0, 1.5, 45.0
    )
    rows, valid = skyline_from_pano(pano, W, H, truth)
    return pano, truth, rows, valid


def test_fit_clicks_three_points_exact():
    clicks = _clicks(TRUTH, [(80, 150), (420, 230), (730, 120)])
    p = fit_clicks(clicks, W, H)
    _close(p, TRUTH)
    assert click_errors(p, clicks, W, H).max() < 0.05


def test_align_to_click_moves_pixel_onto_target():
    c = _clicks(TRUTH, [(300, 200)])[0]
    off = Pose(TRUTH.yaw + 6.0, TRUTH.pitch - 3.0, TRUTH.roll, TRUTH.fov)
    assert click_errors(align_to_click(off, c, W, H), [c], W, H)[0] < 0.01


def test_multi_click_with_skyline_recovers(scene):
    pano, truth, rows, valid = scene
    clicks = _clicks(truth, [(120, 200), (650, 180)])
    p, _ = pose_multi_click(clicks, rows, valid, W, H, pano)
    _close(p, truth)


def test_one_click_picks_consistent_candidate_and_refines(scene):
    pano, truth, rows, valid = scene
    click = _clicks(truth, [(400, 250)])[0]
    # top-k candidates: one near miss (yaw +1.5°, FoV off) + two completely wrong
    hyps = [
        Pose(truth.yaw + 140.0, truth.pitch, 0.0, 40.0),
        Pose(truth.yaw + 1.5, truth.pitch + 0.5, truth.roll, truth.fov * 1.06),
        Pose(truth.yaw - 60.0, truth.pitch, 0.0, 50.0),
    ]
    p, _ = pose_one_click(hyps, click, rows, valid, W, H, pano)
    _close(p, truth)
