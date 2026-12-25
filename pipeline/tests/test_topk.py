"""Top-k unit tests: yaw NMS and estimate_pose_topk on a synthetic panorama."""

import numpy as np
import pytest

from thennow.camera import Pose
from thennow.match import MatchResult, estimate_pose_topk, nms_yaw, yaw_dist
from thennow.render import render_panorama
from thennow.synthetic import skyline_from_pano, synthetic_terrain


def _r(yaw: float, cost: float) -> MatchResult:
    return MatchResult(Pose(yaw, 0.0, 0.0, 40.0), cost, 100)


def test_yaw_dist_wraps():
    assert yaw_dist(359.0, 2.0) == pytest.approx(3.0)
    assert yaw_dist(10.0, 190.0) == pytest.approx(180.0)


def test_nms_suppresses_close_yaw_and_wraps():
    res = [
        _r(100.0, 0.1),
        _r(102.0, 0.2),
        _r(358.0, 0.3),
        _r(1.0, 0.35),
        _r(200.0, 0.4),
    ]
    out = nms_yaw(res, k=5, min_sep=5.0)
    assert [r.pose.yaw for r in out] == [100.0, 358.0, 200.0]


def test_nms_sorted_and_limited():
    res = [_r(float(y), c) for y, c in ((50, 0.5), (0, 0.4), (120, 0.1), (240, 0.2))]
    out = nms_yaw(res, k=2, min_sep=5.0)
    assert [r.cost for r in out] == [0.1, 0.2]


def test_topk_diverse_and_best_correct():
    pano = render_panorama(synthetic_terrain(seed=7), 0.0, 0.0, max_dist=38_000.0)
    truth = Pose(97.3, float(pano.lookup(np.array([97.3]))[0]) + 1.0, 1.5, 60.0)
    rows, valid = skyline_from_pano(pano, 800, 560, truth)
    noisy = rows + np.random.default_rng(3).normal(0.0, 2.0, size=rows.shape)
    hyps = estimate_pose_topk(noisy, valid, 800, 560, pano, k=5, min_sep=5.0)
    assert 1 <= len(hyps) <= 5
    assert all(a.cost <= b.cost for a, b in zip(hyps, hyps[1:]))
    for i, a in enumerate(hyps):
        for b in hyps[i + 1 :]:
            assert yaw_dist(a.pose.yaw, b.pose.yaw) >= 5.0
    assert yaw_dist(hyps[0].pose.yaw, truth.yaw) <= 0.2
