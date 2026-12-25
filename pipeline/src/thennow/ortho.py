"""Orthoimagery (USDA NAIP 2021) resampled to 5 m on the near-field DEM grids, for rendering.

`scripts/build_ortho.py` writes one memory-mappable `uint8` RGB array per near-field DEM grid to
data/ortho/ plus `index.json` (grid geometry, hashes, source). Pixels with value (0, 0, 0) are
treated as no data (outside the NAIP coverage, e.g. north of the Canadian border).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class OrthoGrid:
    """RGB grid; (x0, y0) = top-left corner in UTM 12N, rows increase southwards."""

    rgb: np.ndarray  # (h, w, 3) uint8
    x0: float
    y0: float
    res: float

    def sample(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Bilinear RGB in [0, 1] (n, 3) and a validity mask for flat coordinate arrays."""
        h, w = self.rgb.shape[:2]
        col = (x - self.x0) / self.res - 0.5
        row = (self.y0 - y) / self.res - 0.5
        inside = (col >= 0) & (col <= w - 1) & (row >= 0) & (row <= h - 1)
        c0 = np.clip(np.floor(col), 0, w - 2).astype(np.intp)
        r0 = np.clip(np.floor(row), 0, h - 2).astype(np.intp)
        tc = np.clip(col - c0, 0.0, 1.0)[:, None]
        tr = np.clip(row - r0, 0.0, 1.0)[:, None]
        q = [
            self.rgb[r0 + dr, c0 + dc].astype(np.float32)
            for dr in (0, 1)
            for dc in (0, 1)
        ]
        top = q[0] * (1 - tc) + q[1] * tc
        bot = q[2] * (1 - tc) + q[3] * tc
        out = (top * (1 - tr) + bot * tr) / 255.0
        nodata = np.any([qq.sum(axis=1) == 0 for qq in q], axis=0)
        return out, inside & ~nodata


@dataclass
class Ortho:
    grids: list[OrthoGrid]
    source: str
    year: int | None

    def sample(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """RGB in [0, 1] (n, 3) + validity; the first grid with valid data wins."""
        x = np.asarray(x, float).ravel()
        y = np.asarray(y, float).ravel()
        out = np.zeros((x.size, 3), np.float32)
        todo = np.arange(x.size)
        for g in self.grids:
            if todo.size == 0:
                break
            rgb, ok = g.sample(x[todo], y[todo])
            out[todo[ok]] = rgb[ok]
            todo = todo[~ok]
        valid = np.ones(x.size, bool)
        valid[todo] = False
        return out, valid


def load_ortho(ortho_dir: Path) -> Ortho | None:
    """The ortho cache, or None when it has not been built (render falls back to hillshade)."""
    index_f = ortho_dir / "index.json"
    if not index_f.exists():
        return None
    index = json.loads(index_f.read_text())
    grids = []
    for g in index["grids"]:
        f = ortho_dir / g["file"]
        if not f.exists():
            return None
        arr = np.load(f, mmap_mode="r")
        if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
            raise RuntimeError(f"ortho grid {f.name} is not an (h, w, 3) uint8 array")
        grids.append(OrthoGrid(arr, float(g["x0"]), float(g["y0"]), float(g["res"])))
    return Ortho(grids, str(index["source"]), index.get("year"))
