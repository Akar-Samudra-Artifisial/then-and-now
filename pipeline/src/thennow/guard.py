"""Pin-stability guard: catch auto poses / retreat numbers that only hold for the exact pin.

A map pin (or a VLM guess) is rarely better than ~100 m. When the station is wrong, the skyline
search can still find a confident but wrong pose (evaluation: Chaney with the pin 250 m off →
686 / 655 m instead of ~408 m, Swiftcurrent 250 m off → 661 m instead of 286 m, both `auto`).
The guard re-runs the automatic pose at JITTER_M around the pin (N/E/S/W) and checks that the
answer does not depend on the exact pin:

- `pin_unstable` (pose): fewer than MIN_AGREE_JITTERS of the jittered pins give a pose (top-1,
  any status) whose yaw lies within the parallax of a JITTER_M move plus YAW_TOL_DEG of the pin
  pose → an `auto` pose is downgraded to `needs_click`.
- `retreat_pin_sensitive` (retreat): the median relative difference between the nominal retreat
  (no Monte Carlo) from the jittered pins and the nominal retreat at the pin exceeds
  RETREAT_REL_TOL (a jittered pin where it cannot be measured counts as infinitely different)
  → a measured retreat becomes qualitative with reason `pin_sensitive`.

The first draft ("≥ 3 of 4 jittered pins stay `auto`, pairwise yaw spread ≤ parallax + 1°",
"any jittered retreat > 15 % off") downgraded 8 of 9 correct GT auto poses and 12 of 14 correct
gallery retreats at a 100 m pin error: the skyline confidence and the retreat legitimately move
when the camera moves 100 m. The rules above are the variant chosen on the same (in-sample) data.
- `front_inside_1966` (retreat, independent of the pin): more than INSIDE_1966_MAX of the
  then-front points fall inside the 1966 outline (an older front lies outside it) → qualitative
  with reason `front_inside_1966`.

Official stations (USGS repeat-photography stations of the gallery, `official_station`) are not
jittered: their position is surveyed, so only `front_inside_1966` applies.
Thresholds and the evaluation behind them: docs/evaluation.md ("Pin-stability guard").
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from .camera import Pose, dir_to_pixel
from .render import Panorama

JITTER_M = 100.0
JITTER_BEARINGS = (0.0, 90.0, 180.0, 270.0)  # N, E, S, W
MIN_AGREE_JITTERS = 2  # of 4 (with the pin itself: a 3-of-5 majority)
YAW_TOL_DEG = 1.0  # on top of the parallax of a JITTER_M move
RETREAT_REL_TOL = 0.15
INSIDE_1966_MAX = 0.5

Flag = Literal["pin_unstable", "retreat_pin_sensitive", "front_inside_1966"]
StationSource = Literal["pin", "official_station"]
# order = priority of `guard_reason` (the first flag raised)
FLAG_ORDER: tuple[Flag, ...] = (
    "pin_unstable",
    "front_inside_1966",
    "retreat_pin_sensitive",
)


def jitter_offsets(dist_m: float = JITTER_M) -> list[tuple[float, float, float]]:
    """(bearing°, dx east, dy north) of the jittered pins."""
    out = []
    for b in JITTER_BEARINGS:
        r = math.radians(b)
        out.append((b, round(dist_m * math.sin(r), 6), round(dist_m * math.cos(r), 6)))
    return out


def parallax_deg(
    pano: Panorama, pose: Pose, w: int, h: int, shift_m: float = JITTER_M
) -> float:
    """Expected yaw change (°) when the camera moves `shift_m` across the line of sight:
    atan(shift / d) for the median distance d of the DEM skyline inside the photo frame
    (whole panorama when no skyline column falls in the frame)."""
    az = np.arange(len(pano.el)) * pano.az_step
    u, _, front = dir_to_pixel(az, pano.el, w, h, pose)
    inframe = front & (u >= 0) & (u <= w - 1) & np.isfinite(pano.dist) & (pano.dist > 0)
    d = (
        pano.dist[inframe]
        if inframe.any()
        else pano.dist[np.isfinite(pano.dist) & (pano.dist > 0)]
    )
    if not len(d):
        return 0.0
    return math.degrees(math.atan2(shift_m, float(np.median(d))))


def _dyaw(a: float, b: float) -> float:
    """Circular yaw difference (°)."""
    return abs((a - b + 180.0) % 360.0 - 180.0)


@dataclass(frozen=True)
class JitterRun:
    bearing: float
    dx: float
    dy: float
    status: str | None  # "auto" / "needs_click"; None when the pose failed (error)
    confidence: float | None
    pose: Pose | None
    error: str | None = None


def assess_pose(nominal_status: str, nominal: Pose, runs: list[JitterRun],
                parallax: float) -> dict[str, Any]:  # fmt: skip
    """Pose part of the guard; `status` = nominal status after the guard."""
    n_auto = sum(r.status == "auto" and r.pose is not None for r in runs)
    d = [_dyaw(r.pose.yaw, nominal.yaw) for r in runs if r.pose is not None]
    tol = parallax + YAW_TOL_DEG
    n_agree = sum(x <= tol for x in d)
    unstable = n_agree < MIN_AGREE_JITTERS
    flags: list[Flag] = (
        ["pin_unstable"] if unstable and nominal_status == "auto" else []
    )
    return {
        "n_auto": n_auto,
        "n_agree": n_agree,
        "n_jitters": len(runs),
        "yaw_spread_deg": round(max(d), 3) if d else None,
        "parallax_deg": round(parallax, 3),
        "yaw_tol_deg": round(tol, 3),
        "stable": not unstable,
        "status": "needs_click" if flags else nominal_status,
        "guard_flags": flags,
        "guard_reason": flags[0] if flags else None,
    }


def retreat_flags(nominal_m: float | None, jitter_m: list[float | None],
                  inside_1966_frac: float | None) -> list[Flag]:  # fmt: skip
    """Retreat part of the guard. `nominal_m` = nominal retreat at the pin, `jitter_m` = the
    nominal retreats at the jittered pins (empty: not checked, e.g. official station)."""
    flags: list[Flag] = []
    if inside_1966_frac is not None and inside_1966_frac > INSIDE_1966_MAX:
        flags.append("front_inside_1966")
    if jitter_m and nominal_m is not None and nominal_m > 0:
        dev = [
            math.inf if j is None else abs(j - nominal_m) / nominal_m for j in jitter_m
        ]
        if float(np.median(dev)) > RETREAT_REL_TOL:
            flags.append("retreat_pin_sensitive")
    return flags


def ordered(flags: list[Flag]) -> list[Flag]:
    return [f for f in FLAG_ORDER if f in flags]


def apply_retreat_guard(res: dict[str, Any], flags: list[Flag]) -> dict[str, Any]:
    """Turn a measured retreat into a qualitative one for the raised flags (in place + returned);
    adds `guard_flags` / `guard_reason`. A qualitative result keeps its reason (the guard only
    adds the flags)."""
    flags = ordered(flags)
    res["guard_flags"] = list(flags)
    res["guard_reason"] = flags[0] if flags else None
    down = [f for f in flags if f in ("front_inside_1966", "retreat_pin_sensitive")]
    if not down or res.get("status") != "measured":
        return res
    reason = "front_inside_1966" if down[0] == "front_inside_1966" else "pin_sensitive"
    # inside the 1966 outline contradicts "older front"; a pin-sensitive number still retreated
    direction = (
        "unknown" if reason == "front_inside_1966" else res.get("direction", "unknown")
    )
    res.update({"status": "qualitative", "direction": direction, "reason": reason,
                "retreat_m": None, "minus_m": None, "plus_m": None,
                "terminus_point_m": None, "p90_m": None})  # fmt: skip
    return res
