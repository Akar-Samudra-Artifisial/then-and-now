"""Skyline panorama renderer: numpy ray-march per azimuth, keep the maximum elevation angle."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .geo import curvature_drop

CAM_HEIGHT_M = 2.0


class HeightSampler(Protocol):
    def height(self, x: np.ndarray, y: np.ndarray) -> np.ndarray: ...


@dataclass
class Panorama:
    el: np.ndarray  # skyline elevation (°) per azimuth bin
    dist: np.ndarray  # horizontal distance of the skyline point (m)
    az_step: float  # azimuth resolution (°)
    cam_z: float

    def lookup(self, az: np.ndarray) -> np.ndarray:
        """Circular linear interpolation of skyline elevation at arbitrary azimuths."""
        n = len(self.el)
        f = (np.asarray(az, float) % 360.0) / self.az_step
        i0 = np.floor(f).astype(int) % n
        t = f - np.floor(f)
        return self.el[i0] * (1.0 - t) + self.el[(i0 + 1) % n] * t

    def lookup_dist(self, az: np.ndarray) -> np.ndarray:
        n = len(self.dist)
        i = np.rint((np.asarray(az, float) % 360.0) / self.az_step).astype(int) % n
        return self.dist[i]


def march_distances(
    min_dist: float, max_dist: float, rel_step: float, min_step: float, max_step: float
) -> np.ndarray:
    d = [min_dist]
    while d[-1] < max_dist:
        d.append(d[-1] + float(np.clip(d[-1] * rel_step, min_step, max_step)))
    return np.asarray(d)


def render_panorama(
    sampler: HeightSampler,
    x: float,
    y: float,
    n_az: int = 3600,
    max_dist: float = 50_000.0,
    min_dist: float = 20.0,
    rel_step: float = 0.003,
    min_step: float = 10.0,
    max_step: float = 120.0,
    cam_height: float = CAM_HEIGHT_M,
) -> Panorama:
    ground = float(sampler.height(np.array([x]), np.array([y]))[0])
    if not np.isfinite(ground):
        raise ValueError(f"DEM is not available at camera position ({x:.0f}, {y:.0f})")
    cam_z = ground + cam_height
    d = march_distances(min_dist, max_dist, rel_step, min_step, max_step)
    az = np.radians(np.arange(n_az) * (360.0 / n_az))
    xs = x + np.outer(np.sin(az), d)
    ys = y + np.outer(np.cos(az), d)
    h = sampler.height(xs, ys)
    ang = np.arctan2(h - curvature_drop(d)[None, :] - cam_z, d[None, :])
    ang = np.where(np.isfinite(ang), ang, -np.pi / 2)
    k = np.argmax(ang, axis=1)
    el = np.degrees(ang[np.arange(n_az), k])
    return Panorama(el=el, dist=d[k], az_step=360.0 / n_az, cam_z=cam_z)
