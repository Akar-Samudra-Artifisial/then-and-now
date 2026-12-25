"""Camera pose estimation (yaw, pitch, roll, FoV) by matching the photo skyline to a DEM panorama.

Coarse stage: FoV × roll grid; pitch approximated as an additive elevation offset (robust median);
yaw swept at 0.1° (a yaw rotation is a circular shift of the panorama, so it is cheap).
Fine stage: Nelder-Mead with the exact camera model on the best candidates.
Cost: one-sided truncated L1 — photo ABOVE the DEM (trees/foreground raise the photo skyline)
is clipped tightly at TAU_UP; photo BELOW the DEM is penalised fully up to TAU_DOWN.
GCPs are not used here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from .camera import Pose, pixel_to_dir
from .render import Panorama

TAU_UP = 0.5
TAU_DOWN = 3.0
FOV_GRID = np.arange(20.0, 80.0 + 1e-9, 2.0)
ROLL_GRID = np.arange(-5.0, 5.0 + 1e-9, 1.0)
PITCH_LIMIT = 30.0
FOV_MIN, FOV_MAX = 17.0, 85.0


@dataclass
class MatchResult:
    pose: Pose
    cost: float
    n_cols: int


FOV_REF = 60.0


def robust_cost(e: np.ndarray, fov: float | np.ndarray) -> np.ndarray:
    """e = photo_elev − DEM_elev (°), normalised to pixel scale (×FOV_REF/fov).

    Without normalisation small FoVs "win" because the photo skyline is angularly compressed.
    Averaged over the last axis.
    """
    e = np.asarray(e) * (FOV_REF / np.asarray(fov))
    up = np.minimum(np.maximum(e, 0.0), TAU_UP)
    down = np.minimum(np.maximum(-e, 0.0), TAU_DOWN)
    return (up + down).mean(axis=-1)


def _columns(
    rows: np.ndarray, valid: np.ndarray, max_cols: int
) -> tuple[np.ndarray, np.ndarray]:
    u = np.where(valid & np.isfinite(rows))[0]
    if len(u) > max_cols:
        u = u[np.linspace(0, len(u) - 1, max_cols).round().astype(int)]
    return u.astype(float), rows[u.astype(int)].astype(float)


def exact_cost(
    params: np.ndarray, u: np.ndarray, v: np.ndarray, w: int, h: int, pano: Panorama
) -> float:
    yaw, pitch, roll, fov = params
    if not (FOV_MIN <= fov <= FOV_MAX) or abs(roll) > 7.0 or abs(pitch) > PITCH_LIMIT:
        return 1e3
    az, el = pixel_to_dir(u, v, w, h, Pose(yaw, pitch, roll, fov))
    return float(robust_cost(el - pano.lookup(az), fov))


def coarse_search(
    u: np.ndarray,
    v: np.ndarray,
    w: int,
    h: int,
    pano: Panorama,
    fov_grid: np.ndarray = FOV_GRID,
    roll_grid: np.ndarray = ROLL_GRID,
    top_k: int = 6,
    pitch0: float = 0.0,
) -> list[tuple[float, Pose]]:
    """Sweep FoV × roll × yaw. Pitch = pitch0 + additive offset (median) — accurate when pitch0 is close."""
    n = len(pano.el)
    step = pano.az_step
    shifts = np.arange(n)
    cands: list[tuple[float, Pose]] = []
    for fov in fov_grid:
        for roll in roll_grid:
            az0, el0 = pixel_to_dir(
                u, v, w, h, Pose(0.0, pitch0, float(roll), float(fov))
            )
            idx = (np.rint(az0 / step).astype(int)[None, :] + shifts[:, None]) % n
            diff = el0[None, :] - pano.el[idx]  # (n_yaw, n_cols)
            dp = np.clip(
                -np.median(diff, axis=1), -PITCH_LIMIT - pitch0, PITCH_LIMIT - pitch0
            )
            cost = robust_cost(diff + dp[:, None], fov)
            # several best minima per combination so yaw ambiguity is still explored
            for k in np.argsort(cost)[:3]:
                pose = Pose(
                    float(k * step), float(pitch0 + dp[k]), float(roll), float(fov)
                )
                cands.append((float(cost[k]), pose))
    cands.sort(key=lambda c: c[0])
    picked: list[tuple[float, Pose]] = []
    for c, p in cands:
        if all(
            abs(((p.yaw - q.yaw + 180) % 360) - 180) > 1.0 or abs(p.fov - q.fov) > 6
            for _, q in picked
        ):
            picked.append((c, p))
        if len(picked) >= top_k:
            break
    return picked


def refine(
    pose: Pose, u: np.ndarray, v: np.ndarray, w: int, h: int, pano: Panorama
) -> tuple[Pose, float]:
    x = pose.as_array()
    fun = exact_cost(x, u, v, w, h, pano)
    # restart NM with a shrinking simplex: 4D NM easily stalls in the coupled yaw–FoV valley
    for scale in (1.0, 0.5, 0.25):
        steps = np.array([0.6, 0.6, 1.5, 3.0]) * scale
        simplex = np.vstack([x] + [x + np.eye(4)[i] * s for i, s in enumerate(steps)])
        res = minimize(
            exact_cost,
            x,
            args=(u, v, w, h, pano),
            method="Nelder-Mead",
            options={
                "xatol": 0.002,
                "fatol": 1e-7,
                "maxiter": 3000,
                "initial_simplex": simplex,
            },
        )
        if res.fun <= fun:
            x, fun = res.x, float(res.fun)
    y, p, r, f = x
    return Pose(float(y % 360.0), float(p), float(r), float(f)), fun


def yaw_dist(a: float, b: float) -> float:
    return abs(((a - b + 180.0) % 360.0) - 180.0)


def nms_yaw(results: list[MatchResult], k: int, min_sep: float) -> list[MatchResult]:
    """Non-maximum suppression in yaw: sort by ascending cost, drop candidates < min_sep° from picked ones."""
    picked: list[MatchResult] = []
    for r in sorted(results, key=lambda r: r.cost):
        if all(yaw_dist(r.pose.yaw, q.pose.yaw) >= min_sep for q in picked):
            picked.append(r)
        if len(picked) >= k:
            break
    return picked


def residuals(
    pose: Pose, u: np.ndarray, v: np.ndarray, w: int, h: int, pano: Panorama
) -> np.ndarray:
    """e = photo_elev − DEM_elev (°) per column, pixel scale (×FOV_REF/fov) as in robust_cost."""
    az, el = pixel_to_dir(u, v, w, h, pose)
    return (el - pano.lookup(az)) * (FOV_REF / pose.fov)


def local_refine(
    pose: Pose,
    u: np.ndarray,
    v: np.ndarray,
    w: int,
    h: int,
    pano: Panorama,
    yaw_win: float = 4.0,
) -> tuple[Pose, float]:
    """Dense grid search around the pose (yaw ±yaw_win, FoV ±20%, roll ±3°), then NM.

    For near misses: 4D NM often stalls in the coupled yaw–FoV valley.
    """
    n = len(pano.el)
    step = pano.az_step
    shifts = np.arange(-round(yaw_win / step), round(yaw_win / step) + 1)
    base = round(pose.yaw / step)
    best: list[tuple[float, Pose]] = []
    fovs = np.clip(pose.fov * np.linspace(0.8, 1.2, 21), FOV_MIN, FOV_MAX)
    for fov in np.unique(fovs):
        for roll in np.clip(pose.roll + np.arange(-3.0, 3.01, 0.5), -7.0, 7.0):
            az0, el0 = pixel_to_dir(
                u, v, w, h, Pose(0.0, pose.pitch, float(roll), float(fov))
            )
            idx = (
                np.rint(az0 / step).astype(int)[None, :] + (base + shifts)[:, None]
            ) % n
            diff = el0[None, :] - pano.el[idx]
            dp = np.clip(
                -np.median(diff, axis=1),
                -PITCH_LIMIT - pose.pitch,
                PITCH_LIMIT - pose.pitch,
            )
            cost = robust_cost(diff + dp[:, None], fov)
            j = int(np.argmin(cost))
            yaw = float(((base + shifts[j]) * step) % 360.0)
            best.append(
                (
                    float(cost[j]),
                    Pose(yaw, float(pose.pitch + dp[j]), float(roll), float(fov)),
                )
            )
    best.sort(key=lambda c: c[0])
    out = (pose, exact_cost(pose.as_array(), u, v, w, h, pano))
    for _, p in best[:3]:
        q, c = refine(p, u, v, w, h, pano)
        if c < out[1]:
            out = (q, c)
    return out


def estimate_pose_topk(
    rows: np.ndarray,
    valid: np.ndarray,
    width: int,
    height: int,
    pano: Panorama,
    k: int = 5,
    min_sep: float = 5.0,
    n_seeds: int = 16,
    local: bool = True,
    max_cols: int = 160,
) -> list[MatchResult]:
    """Top-k diverse pose hypotheses (yaw NMS ≥ min_sep), each refined; sorted by ascending cost."""
    u, v = _columns(rows, valid, max_cols)
    if len(u) < 10:
        raise ValueError(f"too few valid skyline columns ({len(u)})")
    cands = coarse_search(u, v, width, height, pano, FOV_GRID, ROLL_GRID, n_seeds)
    p1 = cands[0][1].pitch
    if abs(p1) > 2.0:
        cands = sorted(
            cands
            + coarse_search(
                u, v, width, height, pano, FOV_GRID, ROLL_GRID, n_seeds, pitch0=p1
            ),
            key=lambda c: c[0],
        )[: n_seeds + 4]
    uf, vf = _columns(rows, valid, max_cols * 3)
    refined = []
    for _, p in cands:
        q, c = refine(p, uf, vf, width, height, pano)
        refined.append(MatchResult(q, c, len(uf)))
    top = nms_yaw(refined, k, min_sep)
    if local:
        top = [
            MatchResult(*local_refine(r.pose, uf, vf, width, height, pano), len(uf))
            for r in top
        ]
        top = nms_yaw(top, k, min_sep)
    return top


def estimate_pose(
    rows: np.ndarray,
    valid: np.ndarray,
    width: int,
    height: int,
    pano: Panorama,
    max_cols: int = 160,
    fov_grid: np.ndarray = FOV_GRID,
    roll_grid: np.ndarray = ROLL_GRID,
    top_k: int = 6,
) -> MatchResult:
    u, v = _columns(rows, valid, max_cols)
    if len(u) < 10:
        raise ValueError(f"too few valid skyline columns ({len(u)})")
    cands = coarse_search(u, v, width, height, pano, fov_grid, roll_grid, top_k)
    p1 = cands[0][1].pitch
    if (
        abs(p1) > 2.0
    ):  # second pass around the best pitch (the additive approximation degrades at large pitch)
        cands = sorted(
            cands
            + coarse_search(
                u, v, width, height, pano, fov_grid, roll_grid, top_k, pitch0=p1
            ),
            key=lambda c: c[0],
        )[: top_k + 2]
    # refine with denser columns
    uf, vf = _columns(rows, valid, max_cols * 3)
    best: tuple[Pose, float] | None = None
    for _, p in cands:
        q, c = refine(p, uf, vf, width, height, pano)
        if best is None or c < best[1]:
            best = (q, c)
    assert best is not None
    return MatchResult(pose=best[0], cost=best[1], n_cols=len(uf))
