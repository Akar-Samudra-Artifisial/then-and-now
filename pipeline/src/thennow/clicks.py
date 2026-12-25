"""Camera pose from user clicks (hybrid fallback path) — moved from the spike's `pose_from_clicks.py`.

Click = pixel (u, v) ↔ named point (lat/lon/z) chosen by the user; its target direction is
computed from the known station. Two modes:
- 1 click   : each top-k candidate is aligned to the click (yaw/pitch), then refined with the
              joint skyline + click cost; the lowest joint cost wins.
- 2–3 clicks: pinhole fit (yaw/pitch/roll/FoV) from the clicks alone, then joint refinement.
The click weight W_CLICK was fixed a priori in the spike (not tuned on ground truth).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares, minimize

from .camera import Pose, angle_between, pixel_to_dir
from .match import FOV_MAX, FOV_MIN, FOV_REF, _columns, exact_cost, residuals
from .render import Panorama

W_CLICK = (
    1.0  # click penalty weight relative to the skyline cost (pixel scale @ 60° FoV)
)
INLIER_TOL = 0.25  # same as the spike's `inlier` feature (run_spike._save_hyps)


@dataclass(frozen=True)
class Click:
    u: float
    v: float
    az: float  # target direction from the station (°)
    el: float


def click_errors(pose: Pose, clicks: list[Click], w: int, h: int) -> np.ndarray:
    """Angular error (°) between the clicked pixel direction under the pose and the target."""
    u = np.array([c.u for c in clicks])
    v = np.array([c.v for c in clicks])
    a, e = pixel_to_dir(u, v, w, h, pose)
    return angle_between(
        a, e, np.array([c.az for c in clicks]), np.array([c.el for c in clicks])
    )


def joint_cost(
    params: np.ndarray, u: np.ndarray, v: np.ndarray, clicks: list[Click],
    w: int, h: int, pano: Panorama, w_click: float = W_CLICK,
) -> float:  # fmt: skip
    """Skyline cost (match.exact_cost) + w_click · mean((click_error · FOV_REF/fov)²)."""
    sky = exact_cost(params, u, v, w, h, pano)
    if sky >= 1e3:
        return sky
    err = click_errors(Pose(*params), clicks, w, h) * (FOV_REF / params[3])
    return float(sky + w_click * np.mean(err**2))


def refine_joint(
    pose: Pose, u: np.ndarray, v: np.ndarray, clicks: list[Click],
    w: int, h: int, pano: Panorama, w_click: float = W_CLICK,
) -> tuple[Pose, float]:  # fmt: skip
    x = pose.as_array()
    fun = joint_cost(x, u, v, clicks, w, h, pano, w_click)
    for scale in (1.0, 0.5, 0.25):
        steps = np.array([0.6, 0.6, 1.5, 3.0]) * scale
        simplex = np.vstack([x] + [x + np.eye(4)[i] * s for i, s in enumerate(steps)])
        res = minimize(
            joint_cost, x, args=(u, v, clicks, w, h, pano, w_click), method="Nelder-Mead",
            options={"xatol": 0.002, "fatol": 1e-7, "maxiter": 3000, "initial_simplex": simplex},
        )  # fmt: skip
        if res.fun <= fun:
            x, fun = res.x, float(res.fun)
    return Pose(float(x[0] % 360.0), float(x[1]), float(x[2]), float(x[3])), fun


def align_to_click(pose: Pose, click: Click, w: int, h: int) -> Pose:
    """Shift yaw/pitch (roll and FoV fixed) so the clicked pixel points exactly at the target."""
    p = pose
    for _ in range(4):
        a, e = pixel_to_dir(np.array([click.u]), np.array([click.v]), w, h, p)
        da = ((click.az - float(a[0]) + 180.0) % 360.0) - 180.0
        p = Pose(
            (p.yaw + da) % 360.0, p.pitch + (click.el - float(e[0])), p.roll, p.fov
        )
    return p


def pose_one_click(
    hyps: list[Pose], click: Click, rows: np.ndarray, valid: np.ndarray,
    w: int, h: int, pano: Panorama,
) -> tuple[Pose, float]:  # fmt: skip
    """Pick the top-k candidate most consistent with the click, then refine with the click constraint."""
    if not hyps:
        raise ValueError("one-click pose needs at least one top-k candidate")
    u, v = _columns(rows, valid, 480)
    best: tuple[Pose, float] | None = None
    for p in hyps:
        for seed in (p, align_to_click(p, click, w, h)):
            q, c = refine_joint(seed, u, v, [click], w, h, pano)
            if best is None or c < best[1]:
                best = (q, c)
    assert best is not None
    return best


def fit_clicks(clicks: list[Click], w: int, h: int) -> Pose:
    """Pinhole fit from ≥2 clicks only (angular least squares, several initial FoV guesses)."""
    u = np.array([c.u for c in clicks])
    v = np.array([c.v for c in clicks])
    az_t = np.array([c.az for c in clicks])
    el_t = np.array([c.el for c in clicks])

    def resid(q: np.ndarray) -> np.ndarray:
        a, e = pixel_to_dir(u, v, w, h, Pose(*q))
        da = ((a - az_t + 180) % 360 - 180) * np.cos(np.radians(el_t))
        return np.concatenate([da, e - el_t])

    i, j = int(np.argmin(u)), int(np.argmax(u))
    span = abs(((az_t[j] - az_t[i] + 180) % 360) - 180)
    fov0 = float(np.clip(span * w / max(u[j] - u[i], 1.0), FOV_MIN, FOV_MAX))
    yaw0 = float(
        (az_t[i] + ((az_t[j] - az_t[i] + 180) % 360 - 180)
         * ((w / 2 - u[i]) / max(u[j] - u[i], 1.0))) % 360
    )  # fmt: skip
    best = None
    for f0 in np.clip([fov0, fov0 * 0.8, fov0 * 1.25, 40.0], FOV_MIN, FOV_MAX):
        r = least_squares(resid, [yaw0, float(np.mean(el_t)), 0.0, float(f0)],
                          bounds=([-720, -40, -10, FOV_MIN], [720, 40, 10, FOV_MAX]))  # fmt: skip
        if best is None or r.cost < best.cost:
            best = r
    assert best is not None
    return Pose(float(best.x[0] % 360), *map(float, best.x[1:]))


def pose_multi_click(
    clicks: list[Click],
    rows: np.ndarray,
    valid: np.ndarray,
    w: int,
    h: int,
    pano: Panorama,
) -> tuple[Pose, float]:
    """2–3 clicks: pinhole fit from the clicks, then joint skyline + click refinement."""
    p0 = fit_clicks(clicks, w, h)
    u, v = _columns(rows, valid, 480)
    if len(u) < 10:
        return p0, float("nan")
    return refine_joint(p0, u, v, clicks, w, h, pano)


def inlier_frac(
    pose: Pose, rows: np.ndarray, valid: np.ndarray, w: int, h: int, pano: Panorama
) -> float:
    """Fraction of skyline columns with |residual| ≤ INLIER_TOL (pixel scale) — the spike confidence score."""
    u, v = _columns(rows, valid, 10_000)
    if len(u) == 0:
        return 0.0
    return float(np.mean(np.abs(residuals(pose, u, v, w, h, pano)) <= INLIER_TOL))
