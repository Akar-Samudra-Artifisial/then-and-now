"""Modern glacier outlines (USGS GNP margins, doi:10.5066/F7P26WB1) and point → polygon distance.

Polygons are held in UTM 12N (EPSG:32612) so distances are planar metres. No GIS dependency:
point-in-polygon is the even-odd rule over all rings (holes included), distance is the minimum
over ring segments, both vectorised with numpy.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

from .geo import ll_to_utm


@dataclass(frozen=True)
class Glacier:
    name: str
    year: int
    rings: tuple[np.ndarray, ...]  # closed rings in UTM (N×2), outer and holes mixed

    def bbox(self) -> tuple[float, float, float, float]:
        allp = np.vstack(self.rings)
        return (float(allp[:, 0].min()), float(allp[:, 1].min()),
                float(allp[:, 0].max()), float(allp[:, 1].max()))  # fmt: skip


def _segments(rings: tuple[np.ndarray, ...]) -> tuple[np.ndarray, np.ndarray]:
    a = np.vstack([r for r in rings])
    b = np.vstack([np.roll(r, -1, axis=0) for r in rings])
    return a, b


class Margins:
    """A set of glacier polygons for one year."""

    def __init__(self, glaciers: list[Glacier], year: int):
        self.glaciers = glaciers
        self.year = year
        if glaciers:
            self._a, self._b = _segments(tuple(r for g in glaciers for r in g.rings))
        else:
            self._a = self._b = np.zeros((0, 2))

    @classmethod
    def from_geojson(cls, path: Path) -> Margins:
        doc = json.loads(path.read_text())
        out: list[Glacier] = []
        year = 0
        for f in doc["features"]:
            props = f.get("properties") or {}
            year = int(props.get("year", 0))
            geom = f["geometry"]
            polys = (
                geom["coordinates"]
                if geom["type"] == "MultiPolygon"
                else [geom["coordinates"]]
            )
            rings = []
            for poly in polys:
                for ring in poly:
                    ll = np.asarray(ring, dtype=float)
                    x, y = ll_to_utm(ll[:, 1], ll[:, 0])
                    r = np.stack([x, y], axis=1)
                    if len(r) > 1 and np.allclose(r[0], r[-1]):
                        r = r[:-1]
                    if len(r) >= 3:
                        rings.append(r)
            if rings:
                out.append(Glacier(str(props.get("name", "")), year, tuple(rings)))
        return cls(out, year)

    def near(self, x: float, y: float, radius: float) -> Margins:
        """Only glaciers whose bounding box comes within `radius` m of (x, y)."""
        keep = []
        for g in self.glaciers:
            x0, y0, x1, y1 = g.bbox()
            dx = max(x0 - x, 0.0, x - x1)
            dy = max(y0 - y, 0.0, y - y1)
            if np.hypot(dx, dy) <= radius:
                keep.append(g)
        return Margins(keep, self.year)

    def named(self, name: str) -> Margins:
        return Margins([g for g in self.glaciers if g.name == name], self.year)

    def contains(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        x = np.asarray(x, float)[..., None]
        y = np.asarray(y, float)[..., None]
        ax, ay, bx, by = self._a[:, 0], self._a[:, 1], self._b[:, 0], self._b[:, 1]
        cross = (ay > y) != (by > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xi = ax + (y - ay) * (bx - ax) / (by - ay)
        return (np.sum(cross & (x < xi), axis=-1) % 2).astype(bool)

    def distance(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Distance (m) from each point to the nearest polygon; 0 inside; inf if no polygons."""
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        if len(self._a) == 0:
            return np.full(x.shape, np.inf)
        px, py = x[..., None], y[..., None]
        ax, ay = self._a[:, 0], self._a[:, 1]
        dx, dy = self._b[:, 0] - ax, self._b[:, 1] - ay
        L2 = np.maximum(dx * dx + dy * dy, 1e-12)
        t = np.clip(((px - ax) * dx + (py - ay) * dy) / L2, 0.0, 1.0)
        d = np.hypot(px - (ax + t * dx), py - (ay + t * dy)).min(axis=-1)
        return np.where(self.contains(x, y), 0.0, d)

    def nearest(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Nearest point (x, y) on any ring boundary for each query point; NaN if no polygons."""
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        if len(self._a) == 0:
            return np.full(x.shape, np.nan), np.full(y.shape, np.nan)
        px, py = x[..., None], y[..., None]
        ax, ay = self._a[:, 0], self._a[:, 1]
        dx, dy = self._b[:, 0] - ax, self._b[:, 1] - ay
        L2 = np.maximum(dx * dx + dy * dy, 1e-12)
        t = np.clip(((px - ax) * dx + (py - ay) * dy) / L2, 0.0, 1.0)
        qx, qy = ax + t * dx, ay + t * dy
        k = np.hypot(px - qx, py - qy).argmin(axis=-1)
        return (np.take_along_axis(qx, k[..., None], -1)[..., 0],
                np.take_along_axis(qy, k[..., None], -1)[..., 0])  # fmt: skip


@cache
def load_margins(path: Path) -> Margins:
    return Margins.from_geojson(path)
