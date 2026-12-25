"""Named summits (GNIS) visible from the station — taken from the spike's `label_panorama.py`.

Visibility is pure DEM geometry: a summit is dropped when nearer terrain blocks the line of sight.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .dem import DemSampler
from .geo import curvature_drop, direction_to_point, ll_to_utm
from .render import Panorama

MAX_PEAK_KM = 25.0
MIN_PEAK_M = 300.0


@dataclass(frozen=True)
class Peak:
    id: str  # GNIS feature_id
    name: str
    lat: float
    lon: float
    elev_m: float  # DEM maximum around the GNIS coordinate
    x: float
    y: float


@dataclass(frozen=True)
class VisiblePeak:
    peak: Peak
    az: float
    el: float
    dist_m: float
    on_skyline: bool


@lru_cache(maxsize=4)
def load_peaks(path: Path) -> tuple[Peak, ...]:
    """Read peaks.csv (columns feature_id,name,class,lat,lon,z_dem); Summit class only."""
    out = []
    with path.open() as f:
        for r in csv.DictReader(f):
            if r["class"] != "Summit":
                continue
            lat, lon = float(r["lat"]), float(r["lon"])
            x, y = (float(t) for t in ll_to_utm(lat, lon))
            out.append(
                Peak(r["feature_id"], r["name"], lat, lon, float(r["z_dem"]), x, y)
            )
    return tuple(out)


def visible_peaks(
    peaks: tuple[Peak, ...], s: DemSampler, x: float, y: float, pano: Panorama
) -> list[VisiblePeak]:
    """Summits ≤ MAX_PEAK_KM not hidden by terrain (0.1° tolerance), sorted by azimuth."""
    out = []
    for p in peaks:
        d = float(np.hypot(p.x - x, p.y - y))
        if d > MAX_PEAK_KM * 1000 or d < MIN_PEAK_M:
            continue
        az, el = direction_to_point((x, y, pano.cam_z), (p.x, p.y, p.elev_m))
        t = np.linspace(50.0, d - 150.0, 300)
        a = np.radians(az)
        h = s.height(x + t * np.sin(a), y + t * np.cos(a))
        block = np.nanmax(np.degrees(np.arctan2(h - curvature_drop(t) - pano.cam_z, t)))
        if el < block - 0.1:
            continue
        on_sky = el >= float(pano.lookup(np.array([az]))[0]) - 0.25
        out.append(VisiblePeak(p, az, el, d, bool(on_sky)))
    out.sort(key=lambda v: v.az)
    return out


SKY_PREFIX = "sky-"


def skyline_summits(
    s: DemSampler, x: float, y: float, pano: Panorama,
    win_deg: float = 2.0, prom_deg: float = 0.3,
) -> list[VisiblePeak]:  # fmt: skip
    """Prominent (unnamed) local maxima of the DEM skyline — click targets when GNIS summits
    are hidden by a near ridge. id = `sky-<azimuth bin>`; from the spike's `skyline_extrema`."""
    el = pano.el
    n = len(el)
    k = int(round(win_deg / pano.az_step))
    out: list[VisiblePeak] = []
    last_i = -10 * k
    for i in range(n):
        left = el[np.arange(i - k, i) % n]
        right = el[np.arange(i + 1, i + k + 1) % n]
        if el[i] < max(left.max(), right.max()):
            continue
        if el[i] - max(left.min(), right.min()) < prom_deg or i - last_i <= k:
            continue
        last_i = i
        out.append(skyline_point(s, x, y, pano, i))
    return out


def skyline_point(
    s: DemSampler, x: float, y: float, pano: Panorama, i: int
) -> VisiblePeak:
    """DEM skyline point at azimuth bin i as a VisiblePeak (position from the rendered distance)."""
    from .geo import utm_to_ll

    if not 0 <= i < len(pano.el):
        raise ValueError(f"azimuth bin out of range: {i}")
    az = i * pano.az_step
    d = float(pano.dist[i])
    a = np.radians(az)
    px, py = x + d * np.sin(a), y + d * np.cos(a)
    lat, lon = (float(t) for t in utm_to_ll(px, py))
    z = float(s.height(px, py))
    peak = Peak(f"{SKY_PREFIX}{i}", f"Skyline summit {az:.1f}°", lat, lon, z, px, py)
    return VisiblePeak(peak, float(az), float(pano.el[i]), d, True)
