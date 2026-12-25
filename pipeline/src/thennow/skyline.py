"""ML-free photo skyline detection: per-column dynamic programming over a gradient map.

Cell score (r, c) = vertical edge strength − α·mean texture above r (sky = smooth).
The DP maximises the total score with a jump penalty between columns.
Columns with a jagged high-frequency skyline (trees) or touching the top edge are marked invalid.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import median_filter

WORK_WIDTH = 600


@dataclass
class Skyline:
    rows: np.ndarray  # skyline row per column (original image pixels), float
    valid: np.ndarray  # bool per column
    mode: str  # "auto" | "corrected"


def _dp(score: np.ndarray, max_jump: int, jump_penalty: float) -> np.ndarray:
    h, w = score.shape
    acc = score[:, 0].copy()
    back = np.zeros((h, w), dtype=np.int32)
    rows = np.arange(h)
    for c in range(1, w):
        best = np.full(h, -np.inf)
        arg = np.zeros(h, dtype=np.int32)
        for d in range(-max_jump, max_jump + 1):
            src = rows + d
            ok = (src >= 0) & (src < h)
            cand = np.full(h, -np.inf)
            cand[ok] = acc[src[ok]] - jump_penalty * abs(d)
            better = cand > best
            best[better] = cand[better]
            arg[better] = src[better]
        acc = best + score[:, c]
        back[:, c] = arg
    path = np.zeros(w, dtype=np.int32)
    path[-1] = int(np.argmax(acc))
    for c in range(w - 1, 0, -1):
        path[c - 1] = back[path[c], c]
    return path


def detect_skyline(img_rgb: np.ndarray) -> Skyline:
    h0, w0 = img_rgb.shape[:2]
    scale = WORK_WIDTH / w0 if w0 > WORK_WIDTH else 1.0
    img = cv2.resize(
        img_rgb,
        (int(round(w0 * scale)), int(round(h0 * scale))),
        interpolation=cv2.INTER_AREA,
    )
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gray = cv2.GaussianBlur(gray, (0, 0), 1.2)
    h, w = gray.shape

    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    edge = np.hypot(gx, gy * 1.5)
    edge = edge / (np.percentile(edge, 99) + 1e-6)

    mean = cv2.blur(gray, (7, 7))
    sq = cv2.blur(gray * gray, (7, 7))
    texture = np.sqrt(np.maximum(sq - mean * mean, 0.0))
    texture = texture / (np.percentile(texture, 95) + 1e-6)
    # mean texture from row 0 to r (exclusive) per column
    cum = np.cumsum(texture, axis=0)
    above = np.vstack([np.zeros((1, w), np.float32), cum[:-1]]) / np.maximum(
        np.arange(h)[:, None], 1
    )

    # skyline = topmost significant edge: penalise the count of strong edge pixels above r
    # (keeps the DP from sliding down to snow/glacier edges as bright as a pale sky)
    strong = (edge > 0.45).astype(np.float32)
    strong_above = np.vstack(
        [np.zeros((1, w), np.float32), np.cumsum(strong, axis=0)[:-1]]
    )
    score = np.minimum(edge, 1.5) - 1.2 * above - 0.25 * np.minimum(strong_above, 8.0)
    score[:2] -= 1.0  # avoid sticking to the top edge
    path = _dp(score.astype(np.float64), max_jump=max(2, h // 40), jump_penalty=0.02)

    rows = path.astype(np.float64)
    valid = rows > 2
    # jagged trees/foreground: large deviation from the local median
    smooth = median_filter(rows, size=max(5, w // 40), mode="nearest")
    rough = median_filter(np.abs(rows - smooth), size=max(5, w // 40), mode="nearest")
    valid &= rough < max(2.0, h * 0.006)
    valid[:2] = valid[-2:] = False

    cols_orig = np.arange(w0)
    rows_orig = np.interp(cols_orig * scale, np.arange(w), rows) / scale
    valid_orig = np.interp(cols_orig * scale, np.arange(w), valid.astype(float)) > 0.5
    return Skyline(rows=rows_orig, valid=valid_orig, mode="auto")


def load_correction(path: Path, width: int) -> Skyline | None:
    """Manual correction: polyline of clicked points [[u, v], ...] and invalid column ranges."""
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    pts = np.array(sorted(data["points"]), dtype=float)
    if len(pts) < 2:
        return None
    cols = np.arange(width)
    rows = np.interp(cols, pts[:, 0], pts[:, 1])
    valid = (cols >= pts[0, 0]) & (cols <= pts[-1, 0])
    for a, b in data.get("invalid_ranges", []):
        valid &= ~((cols >= a) & (cols <= b))
    return Skyline(rows=rows, valid=valid, mode="corrected")
