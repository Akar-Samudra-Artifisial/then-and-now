"""Synthetic data for the G0 self-test: artificial terrain + photo skyline from a known pose."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

from .camera import Pose, pixel_to_dir
from .dem import DemSampler, Grid
from .render import Panorama


def synthetic_terrain(
    seed: int = 0, size_m: float = 80_000.0, res: float = 50.0, n_peaks: int = 120
) -> DemSampler:
    rng = np.random.default_rng(seed)
    n = int(size_m / res)
    c = (np.arange(n) + 0.5) * res - size_m / 2
    xx, yy = np.meshgrid(c, -c)
    z = np.full((n, n), 1200.0, dtype=np.float64)
    for _ in range(n_peaks):
        px, py = rng.uniform(-size_m / 2, size_m / 2, 2)
        if np.hypot(px, py) < 4000:
            continue  # keep the area around the camera fairly flat
        amp = rng.uniform(300, 1800)
        sx, sy = rng.uniform(600, 4000, 2)
        z += amp * np.exp(-(((xx - px) / sx) ** 2 + ((yy - py) / sy) ** 2))
    taper = 1.0 - np.exp(
        -((xx**2 + yy**2) / 3000.0**2)
    )  # camera in a valley, not on a summit
    # multi-octave fractal relief (jagged ridges like real glacial terrain)
    for sigma_m, amp in (
        (3000.0, 500.0),
        (1000.0, 220.0),
        (350.0, 90.0),
        (120.0, 35.0),
    ):
        f = gaussian_filter(rng.normal(size=(n, n)), sigma_m / res)
        z += amp * f / (f.std() + 1e-12) * taper
    return DemSampler([Grid(z.astype(np.float32), -size_m / 2, size_m / 2, res)])


def skyline_from_pano(
    pano: Panorama, width: int, height: int, pose: Pose
) -> tuple[np.ndarray, np.ndarray]:
    """Sub-pixel skyline row per column (NaN when the skyline is outside the frame)."""
    uu, vv = np.meshgrid(np.arange(width, dtype=float), np.arange(height, dtype=float))
    az, el = pixel_to_dir(uu, vv, width, height, pose)
    s = el - pano.lookup(az)  # >0 = sky
    rows = np.full(width, np.nan)
    for u in range(width):
        col = s[:, u]
        below = np.where(col <= 0)[0]
        if len(below) == 0 or below[0] == 0:
            continue
        v1 = below[0]
        a, b = col[v1 - 1], col[v1]
        rows[u] = (v1 - 1) + a / (a - b)
    return rows, np.isfinite(rows)
