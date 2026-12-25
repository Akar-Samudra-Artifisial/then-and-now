"""Internal ridge lines (occluding contours below the skyline) from the DEM + photo edge score.

Rerank signal independent of GCPs and of the skyline cost: near ridges that hide the
terrain behind them usually show up as intensity edges in the photo.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .camera import Pose, dir_to_pixel
from .geo import curvature_drop
from .render import CAM_HEIGHT_M, HeightSampler, march_distances

MIN_DIST_M = 200.0  # ignore very near foreground (vegetation, rocks)
MAX_DIST_M = 20_000.0
MIN_DROP_DEG = 0.3  # (÷10) minimum angle drop right behind the ridge
DEPTH_JUMP = 1.15
PROBE_PX = 8  # vertical offset for the contrast comparison


@dataclass
class Ridges:
    az: np.ndarray  # (°) per ridge point
    el: np.ndarray  # (°)
    dist: np.ndarray  # (m)


def render_ridges(
    sampler: HeightSampler, x: float, y: float, n_az: int = 1800
) -> Ridges:
    ground = float(sampler.height(np.array([x]), np.array([y]))[0])
    cam_z = ground + CAM_HEIGHT_M
    d = march_distances(20.0, MAX_DIST_M, 0.003, 10.0, 120.0)
    azs = np.arange(n_az) * (360.0 / n_az)
    a = np.radians(azs)
    h = sampler.height(x + np.outer(np.sin(a), d), y + np.outer(np.cos(a), d))
    ang = np.degrees(np.arctan2(h - curvature_drop(d)[None, :] - cam_z, d[None, :]))
    ang = np.where(np.isfinite(ang), ang, -90.0)
    run = np.maximum.accumulate(ang, axis=1)
    sky = run[:, -1]
    vis = ang >= run  # visible: not hidden by a nearer point
    # silhouette = visible→hidden transition with a depth jump: the next visible point is
    # ≥ DEPTH_JUMP× farther (the terrain in between is hidden by this ridge)
    n_d = len(d)
    j_idx = np.where(vis, np.arange(n_d)[None, :], n_d)
    nxt_vis = np.minimum.accumulate(j_idx[:, ::-1], axis=1)[:, ::-1]
    nxt_vis = np.concatenate([nxt_vis[:, 1:], np.full((n_az, 1), n_d)], axis=1)
    d_next = np.append(d, np.inf)[nxt_vis]
    nxt = np.concatenate([ang[:, 1:], np.full((n_az, 1), -90.0)], axis=1)
    sil = vis & (nxt < ang - MIN_DROP_DEG / 10) & (d_next >= DEPTH_JUMP * d[None, :])
    sil &= (d[None, :] >= MIN_DIST_M) & (
        ang < sky[:, None] - 0.2
    )  # not the skyline itself
    i, j = np.nonzero(sil)
    return Ridges(az=azs[i], el=ang[i, j], dist=d[j])


def edge_map(img_rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gray = cv2.GaussianBlur(gray, (0, 0), 1.5)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    e = np.hypot(gx, gy)
    e = e / (np.percentile(e, 99) + 1e-6)
    return np.minimum(e, 1.0)


def ridge_score(
    edges: np.ndarray, sky_rows: np.ndarray, ridges: Ridges, pose: Pose
) -> tuple[float, int]:
    """Edge contrast at projected ridges vs ±PROBE_PX vertically (max over ±1 px), and point count.

    > 0 means DEM ridges land on photo edges more often than on their surroundings.
    """
    h, w = edges.shape
    u, v, front = dir_to_pixel(ridges.az, ridges.el, w, h, pose)
    ok = front & np.isfinite(u) & np.isfinite(v)
    ok &= (u >= 0) & (u <= w - 1) & (v >= PROBE_PX + 2) & (v < h - PROBE_PX - 2)
    ui, v = np.rint(u[ok]).astype(int), v[ok]
    ok2 = v > sky_rows[ui] + 4  # below the photo skyline
    ui, vi = ui[ok2], np.rint(v[ok2]).astype(int)
    if len(ui) < 20:
        return 0.0, int(len(ui))

    def at(dv: int) -> np.ndarray:
        return np.max(
            [edges[np.clip(vi + dv + k, 0, h - 1), ui] for k in (-1, 0, 1)], axis=0
        )

    on = at(0).mean()
    off = 0.5 * (at(-PROBE_PX).mean() + at(PROBE_PX).mean())
    return float(on - off), int(len(ui))
