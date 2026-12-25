"""Coordinate conversion and Earth-curvature correction."""

from __future__ import annotations

import numpy as np
from pyproj import Transformer

UTM_CRS = "EPSG:32612"  # UTM 12N, covers Glacier National Park
EARTH_R = 6_371_000.0
REFRACTION_K = 0.13

_to_utm = Transformer.from_crs("EPSG:4326", UTM_CRS, always_xy=True)
_to_ll = Transformer.from_crs(UTM_CRS, "EPSG:4326", always_xy=True)


def ll_to_utm(
    lat: float | np.ndarray, lon: float | np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    x, y = _to_utm.transform(lon, lat)
    return np.asarray(x), np.asarray(y)


def utm_to_ll(
    x: float | np.ndarray, y: float | np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    lon, lat = _to_ll.transform(x, y)
    return np.asarray(lat), np.asarray(lon)


def curvature_drop(d: np.ndarray | float) -> np.ndarray:
    """Apparent target drop from Earth curvature + refraction: d²/(2R)·(1−k)."""
    d = np.asarray(d, dtype=np.float64)
    return d * d / (2.0 * EARTH_R) * (1.0 - REFRACTION_K)


def direction_to_point(
    cam_xyz: tuple[float, float, float], pt_xyz: tuple[float, float, float]
) -> tuple[float, float]:
    """Azimuth (° clockwise from grid north) and elevation (°) from camera to point."""
    dx = pt_xyz[0] - cam_xyz[0]
    dy = pt_xyz[1] - cam_xyz[1]
    d = float(np.hypot(dx, dy))
    dz = pt_xyz[2] - float(curvature_drop(d)) - cam_xyz[2]
    az = float(np.degrees(np.arctan2(dx, dy)) % 360.0)
    el = float(np.degrees(np.arctan2(dz, d)))
    return az, el
