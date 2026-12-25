"""Pixel → terrain point: cast the camera ray for a pixel onto the DEM.

The ray is marched outward along its azimuth; the first sample whose terrain elevation angle
(Earth curvature + refraction included, same model as the skyline renderer) reaches the ray
elevation is the hit, refined by linear interpolation between the bracketing samples.
A ray is invalid when there is no hit within MAX_DIST_M, when it hits closer than the first
sample, or when it meets the surface at a grazing angle (< MIN_INCIDENCE_DEG), where a tiny
angular error moves the hit point a long way.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .camera import Pose, pixel_to_dir
from .geo import curvature_drop
from .render import HeightSampler, march_distances

MAX_DIST_M = 15_000.0
MIN_DIST_M = 10.0
MIN_INCIDENCE_DEG = 3.0
GRAD_STEP_M = 10.0
DZ_FADE_START_M = 200.0
DZ_FADE_LEN_M = 400.0


@dataclass
class RayHits:
    x: np.ndarray  # UTM easting of the hit (NaN when invalid)
    y: np.ndarray
    dist: np.ndarray  # horizontal distance from the camera (m)
    incidence: np.ndarray  # angle between ray and terrain surface (°)
    valid: np.ndarray  # bool


def ray_distances(max_dist: float = MAX_DIST_M) -> np.ndarray:
    return march_distances(MIN_DIST_M, max_dist, 0.002, 4.0, 15.0)


def cast_dirs(
    sampler: HeightSampler,
    cam_x: float,
    cam_y: float,
    cam_z: float,
    az: np.ndarray,
    el: np.ndarray,
    dz: float = 0.0,
    max_dist: float = MAX_DIST_M,
    min_incidence: float = MIN_INCIDENCE_DEG,
) -> RayHits:
    """Cast rays (azimuth°, elevation°) from (cam_x, cam_y, cam_z); terrain raised by `dz` m."""
    az = np.atleast_1d(np.asarray(az, float))
    el = np.atleast_1d(np.asarray(el, float))
    d = ray_distances(max_dist)
    a = np.radians(az)[:, None]
    xs = cam_x + np.sin(a) * d[None, :]
    ys = cam_y + np.cos(a) * d[None, :]
    # The surface rise models ice/snow missing from the modern DEM; it is faded in with distance
    # so the ground the camera stands on is never raised above the camera itself.
    ramp = np.clip((d - DZ_FADE_START_M) / DZ_FADE_LEN_M, 0.0, 1.0)
    h = sampler.height(xs, ys) + dz * ramp[None, :]
    ang = np.degrees(np.arctan2(h - curvature_drop(d)[None, :] - cam_z, d[None, :]))
    f = np.where(np.isfinite(ang), ang - el[:, None], -np.inf)
    above = f >= 0.0
    hit = above.any(axis=1)
    k = np.argmax(above, axis=1)  # first sample at/above the ray
    n = len(az)
    rows = np.arange(n)
    ok = hit & (k > 0)
    k0 = np.clip(k - 1, 0, len(d) - 1)
    f0, f1 = f[rows, k0], f[rows, k]
    ok &= np.isfinite(f0)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(ok, f0 / (f0 - f1), np.nan)
    dist = d[k0] + t * (d[k] - d[k0])
    hx = cam_x + np.sin(a[:, 0]) * dist
    hy = cam_y + np.cos(a[:, 0]) * dist
    inc = np.full(n, np.nan)
    if ok.any():
        s = GRAD_STEP_M
        gx = (sampler.height(hx + s, hy) - sampler.height(hx - s, hy)) / (2 * s)
        gy = (sampler.height(hx, hy + s) - sampler.height(hx, hy - s)) / (2 * s)
        nrm = np.stack([-gx, -gy, np.ones(n)]) / np.sqrt(gx**2 + gy**2 + 1.0)
        e = np.radians(el)
        ray = np.stack(
            [np.sin(a[:, 0]) * np.cos(e), np.cos(a[:, 0]) * np.cos(e), np.sin(e)]
        )
        inc = np.degrees(np.arcsin(np.clip(-(nrm * ray).sum(axis=0), -1.0, 1.0)))
    ok &= np.isfinite(inc) & (inc >= min_incidence) & (dist <= max_dist)
    nan = np.full(n, np.nan)
    return RayHits(np.where(ok, hx, nan), np.where(ok, hy, nan), np.where(ok, dist, nan),
                   inc, ok)  # fmt: skip


def cast_pixels(
    sampler: HeightSampler,
    cam_x: float,
    cam_y: float,
    cam_z: float,
    u: np.ndarray,
    v: np.ndarray,
    width: int,
    height: int,
    pose: Pose,
    dz: float = 0.0,
    max_dist: float = MAX_DIST_M,
) -> RayHits:
    """Pixels (original photo size) → terrain hits for camera `pose` at (cam_x, cam_y, cam_z)."""
    az, el = pixel_to_dir(
        np.asarray(u, float), np.asarray(v, float), width, height, pose
    )
    return cast_dirs(sampler, cam_x, cam_y, cam_z, az, el, dz=dz, max_dist=max_dist)
