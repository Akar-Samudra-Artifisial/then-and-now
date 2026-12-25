"""Metrics for the offline evaluation (`scripts/evaluate.py`); not used by the API.

Pure functions only: angular error of a pose against ground-control points, binomial
intervals for small samples, AUROC, seeded pin offsets for the position-sensitivity test and an
internal consistency check of a then-front against the USGS 1966 and 2015 outlines.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .camera import Pose, angle_between, pixel_to_dir
from .margins import Margins


@dataclass(frozen=True)
class Gcp:
    """Ground-control point: photo pixel (u, v) ↔ true direction (az, el) from the station."""

    u: float
    v: float
    az: float
    el: float


def gcp_errors(pose: Pose, gcps: Sequence[Gcp], w: int, h: int) -> np.ndarray:
    """Angular error (°) between the direction of each GCP pixel under `pose` and its target."""
    if not gcps:
        return np.zeros(0)
    u = np.array([g.u for g in gcps], float)
    v = np.array([g.v for g in gcps], float)
    a, e = pixel_to_dir(u, v, w, h, pose)
    return np.atleast_1d(
        angle_between(
            a, e, np.array([g.az for g in gcps]), np.array([g.el for g in gcps])
        )
    ).astype(float)


def median_error(pose: Pose, gcps: Sequence[Gcp], w: int, h: int) -> float:
    """Median GCP angular error (°): the spike's G1 metric (pass at ≤ 1°)."""
    errs = gcp_errors(pose, gcps, w, h)
    if len(errs) == 0:
        raise ValueError("median_error needs at least one GCP")
    return float(np.median(errs))


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval of a binomial proportion k/n (default 95 %); (nan, nan) for n = 0."""
    if n <= 0:
        return math.nan, math.nan
    if not 0 <= k <= n:
        raise ValueError(f"k={k} outside 0..{n}")
    p = k / n
    den = 1.0 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact (Clopper-Pearson) two-sided 1 − alpha interval of k/n; (nan, nan) for n = 0."""
    from scipy.stats import beta

    if n <= 0:
        return math.nan, math.nan
    if not 0 <= k <= n:
        raise ValueError(f"k={k} outside 0..{n}")
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


@dataclass(frozen=True)
class OperatingPoint:
    """Auto-accept rule: confidence ≥ `threshold` and ≥ `min_agree` agreeing jittered pins."""

    threshold: float
    min_agree: int


def accepts(op: OperatingPoint, conf: float, n_agree: int) -> bool:
    return conf >= op.threshold and n_agree >= op.min_agree


def select_operating_point(
    conf: Sequence[float],
    n_agree: Sequence[int],
    correct: Sequence[bool],
    min_agree_grid: Sequence[int],
    target: float,
) -> OperatingPoint:
    """Calibrate on one training set: the (threshold, min_agree) with the highest coverage whose
    in-sample precision is ≥ `target` (ties → the stricter rule: higher threshold, then higher
    min_agree). Candidate thresholds are the training confidences. When no rule reaches the
    target, the one with the highest precision (then coverage) is returned."""
    if not conf:
        raise ValueError("select_operating_point needs at least one sample")
    best: tuple[tuple[float, ...], OperatingPoint] | None = None
    for t in sorted(set(conf)):
        for m in min_agree_grid:
            op = OperatingPoint(float(t), int(m))
            acc = [accepts(op, c, a) for c, a in zip(conf, n_agree, strict=True)]
            n_acc = sum(acc)
            if not n_acc:
                continue
            prec = sum(ok for ok, a in zip(correct, acc, strict=True) if a) / n_acc
            meets = prec >= target
            key = (
                float(meets),
                n_acc if meets else prec,
                prec if meets else n_acc,
                t,
                m,
            )
            if best is None or key > best[0]:
                best = (key, op)
    if best is None:  # nothing accepted at any rule: accept nothing
        return OperatingPoint(math.inf, max(min_agree_grid))
    return best[1]


def auroc(scores: Sequence[float], labels: Sequence[bool]) -> float | None:
    """Area under the ROC curve (ties count half); None when one class is empty."""
    s = np.asarray(scores, float)
    y = np.asarray(labels, bool)
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return None
    diff = pos[:, None] - neg[None, :]
    return float(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / diff.size)


def selective_precision(
    conf: Sequence[float], correct: Sequence[bool], thr: float
) -> dict[str, float | int | None]:
    """Coverage (share with conf ≥ thr) and precision among those accepted (None when none)."""
    c = np.asarray(conf, float)
    ok = np.asarray(correct, bool)
    acc = c >= thr
    n_acc = int(acc.sum())
    return {
        "n": len(c),
        "accepted": n_acc,
        "coverage": float(acc.mean()) if len(c) else math.nan,
        "correct_accepted": int((acc & ok).sum()),
        "precision": float(ok[acc].mean()) if n_acc else None,
    }


def pin_offsets(
    seed: int, radii: Sequence[float], n_dirs: int
) -> list[tuple[float, float, float, float]]:
    """(radius, bearing°, dx east, dy north) per radius × n_dirs evenly spaced bearings, the
    first bearing drawn per radius from a fixed-seed generator (deterministic)."""
    if n_dirs < 1:
        raise ValueError("n_dirs must be at least 1")
    rng = np.random.default_rng(seed)
    out = []
    for r in radii:
        b0 = float(rng.uniform(0.0, 360.0))
        for k in range(n_dirs):
            b = (b0 + k * 360.0 / n_dirs) % 360.0
            out.append(
                (
                    float(r),
                    b,
                    float(r * math.sin(math.radians(b))),
                    float(r * math.cos(math.radians(b))),
                )
            )
    return out


def front_consistency(
    x: np.ndarray, y: np.ndarray, ref: Margins, old: Margins
) -> dict[str, float | None]:
    """Internal check of then-front ground points (UTM) against two later outlines.

    A front older than 1966 should lie outside the 1966 outline, and its distance to the 2015
    outline should be at least the local 1966→2015 gap. Per point: `d_2015` = distance to the
    2015 outline; `gap_66_15` = distance from the nearest 2015 boundary point to the 1966
    outline boundary (0 when the 2015 point lies outside the 1966 polygon)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if len(x) == 0 or not ref.glaciers or not old.glaciers:
        return {"inside_1966_frac": None, "d_2015_median_m": None,
                "gap_1966_2015_median_m": None, "excess_median_m": None}  # fmt: skip
    d15 = ref.distance(x, y)
    nx, ny = ref.nearest(x, y)
    inside = old.contains(nx, ny)
    gap = np.where(inside, _boundary_distance(old, nx, ny), 0.0)
    return {
        "inside_1966_frac": float(old.contains(x, y).mean()),
        "d_2015_median_m": float(np.median(d15)),
        "gap_1966_2015_median_m": float(np.median(gap)),
        "excess_median_m": float(np.median(d15 - gap)),
    }


def _boundary_distance(m: Margins, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Distance to the nearest ring boundary (also for points inside a polygon)."""
    bx, by = m.nearest(x, y)
    return np.hypot(np.asarray(x) - bx, np.asarray(y) - by)
