"""Glacier retreat in metres: then-front (photo polyline raycast onto the DEM) → modern outline.

1. The annotated polyline (`ice_front_px`, foot of the terminus in the historic photo, original
   pixel size) is resampled to N_RAYS points and raycast from the camera pose onto the DEM →
   then-front points on the ground.
2. Retreat of one realisation = median distance from the then-front points to the reference
   (2015) glacier outline. A hit inside the 2015 outline gets no number (that ray is invalid for
   the measurement).
3. Uncertainty: Monte Carlo over the camera pose (yaw/pitch/roll/FoV), station position and a
   surface raise dz ~ U(0, DZ_MAX_M) (the ice surface of the time was higher than today's DEM).
   Each sample is weighted by exp(−Δcost/T) with `match.exact_cost` of the photo skyline against
   the (parallax-shifted) DEM panorama; T starts at T0 and is raised until the effective sample
   size of the usable samples reaches MIN_ESS. Weighted p16/p50/p84 → retreat_m, minus_m,
   plus_m. Each side of the interval is at least the unweighted orientation spread (nominal
   pose at yaw ± sig_yaw and pitch ± sig_pitch, in quadrature): the skyline fit pins the
   orientation far more tightly than the hand-drawn front and the DEM can be trusted, so the
   weighting alone would report a falsely narrow interval — and never below MIN_HALF_WIDTH_M
   (one DEM cell).
4. Reference outline: the named glacier when known (gallery), otherwise the 2015 outline
   nearest to most of the then-front points (warning `reference_glacier_inferred`; qualitative
   `reference_ambiguous` when that outline is more than FAR_OUTLINE_M away).
5. Qualitative fallback when the half-width of the interval > MAX_HALF_WIDTH_M, fewer than
   MIN_VALID_FRACTION of the rays are measurable, or the pose is unconfirmed (`needs_click`).
6. Margin geometry (nominal realisation, no interval). The aggregate median mixes every part of
   the visible ice edge; a photo that shows the side of a glacier measures lateral thinning, not
   terminus retreat. Down-glacier direction = mean downhill direction of the DEM surface inside
   the reference outline (glacier surfaces slope along flow). Per measurable ray the retreat
   direction is the unit vector from the nearest point of the reference outline to the
   then-front point; `flow_alignment` = share of rays whose direction lies within
   TERMINUS_CONE_DEG of down-glacier. `front_flow_angle_deg` = angle between the principal axis
   of the then-front points and the flow (90° = edge across the flow, as a terminus; 0° = edge
   along the flow, as the side of a tongue; null when the front spans < MIN_FRONT_EXTENT_M).
   `margin_geometry` = "terminus" when the share reaches MIN_TERMINUS_SHARE and the angle is
   above 90° − TERMINUS_CONE_DEG, otherwise "lateral" (the visible edge runs along the flow, or
   lies beside / up the glacier); null without measurable rays or a usable surface slope.
   A lateral front then lies down-glacier of the modern outline yet still runs along the
   flow (Grinnell 1920: the north-east side of the former tongue), which the share alone
   misses — hence both tests.
   `terminus_point_m` = distance of the most down-glacier then-front point (largest projection
   on the flow direction) to the outline, `p90_m` = 90th percentile of the per-ray distances;
   both only when the retreat is measured.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from .camera import Pose
from .geo import utm_to_ll
from .margins import Margins
from .match import exact_cost
from .raycast import MAX_DIST_M, RayHits, cast_pixels
from .render import CAM_HEIGHT_M, HeightSampler, Panorama

REFERENCE_YEAR = 2015
N_RAYS = 40
FAR_OUTLINE_M = 3000.0

INFERRED_WARNING = "reference_glacier_inferred"
# margin geometry (see 6. above)
TERMINUS_CONE_DEG = 45.0
MIN_TERMINUS_SHARE = 0.5
FLOW_GRID = 30  # samples per bbox side when averaging the glacier surface slope
FLOW_STEP_M = 30.0  # central-difference half step (3 DEM cells)
MIN_FLOW_SLOPE = 0.02  # |mean gradient| below this (≈1°) → no usable flow direction
MIN_FRONT_EXTENT_M = 50.0  # shorter then-fronts have no usable orientation

MarginGeometry = Literal["terminus", "lateral"]

Reason = Literal[
    "uncertainty_too_large",
    "too_few_valid_rays",
    "pose_unconfirmed",
    "reference_ambiguous",
    # set by thennow.guard (pin-stability guard), never by measure_retreat itself
    "pin_sensitive",
    "front_inside_1966",
]


@dataclass(frozen=True)
class RetreatConfig:
    n_samples: int = 200
    seed: int = 0
    sig_yaw: float = 0.5  # °
    sig_pitch: float = 0.3  # °
    sig_roll: float = 0.5  # °
    sig_fov_rel: float = 0.03  # relative
    sig_pos_m: float = 30.0
    dz_max_m: float = 30.0
    t0: float = (
        0.02  # initial temperature (cost units: truncated L1, degrees @ 60° FoV)
    )
    min_ess: float = 40.0
    max_half_width_m: float = 100.0
    # each side of the interval is at least one cell of the near DEM (10 m): a ground hit is
    # not located more precisely than that
    min_half_width_m: float = 10.0
    min_valid_fraction: float = 0.6
    n_rays: int = N_RAYS
    sigma_scale: float = (
        1.0  # multiplies every pose/position sigma (tests, sensitivity)
    )


@dataclass
class Station:
    x: float  # UTM 12N
    y: float
    cam_height: float = CAM_HEIGHT_M


@dataclass
class _Sample:
    retreat: float | None
    n_valid: int


@dataclass
class RetreatInputs:
    sampler: HeightSampler
    station: Station
    pose: Pose
    width: int
    height: int
    front_px: np.ndarray  # (K, 2) polyline, original pixels
    reference: Margins
    pano: Panorama | None = None
    sky_u: np.ndarray = field(default_factory=lambda: np.zeros(0))
    sky_v: np.ndarray = field(default_factory=lambda: np.zeros(0))
    sanity: Margins | None = (
        None  # 1966 outlines: the then-front should lie outside them
    )
    # True when `reference` is every outline around the station (no glacier name given)
    reference_inferred: bool = False


def resample_polyline(pts: np.ndarray, n: int) -> np.ndarray:
    """n points evenly spaced by arc length along the polyline (endpoints included)."""
    pts = np.asarray(pts, float)
    seg = np.hypot(*np.diff(pts, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] <= 0:
        return np.repeat(pts[:1], n, axis=0)
    t = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])], axis=1)


def shift_panorama(pano: Panorama, dx: float, dy: float, dz: float) -> Panorama:
    """Approximate panorama from a camera moved by (dx, dy, dz): the skyline points are kept
    fixed in space and re-projected (parallax); occlusion changes are ignored."""
    n = len(pano.el)
    az = np.radians(np.arange(n) * pano.az_step)
    d = pano.dist
    px, py = np.sin(az) * d - dx, np.cos(az) * d - dy
    pz = np.tan(np.radians(pano.el)) * d - dz
    nd = np.hypot(px, py)
    naz = np.degrees(np.arctan2(px, py)) % 360.0
    nel = np.degrees(np.arctan2(pz, nd))
    order = np.argsort(naz)
    grid = np.arange(n) * pano.az_step
    el = np.interp(grid, naz[order], nel[order], period=360.0)
    return Panorama(el=el, dist=d, az_step=pano.az_step, cam_z=pano.cam_z + dz)


def _weighted_quantiles(
    x: np.ndarray, w: np.ndarray, qs: tuple[float, ...]
) -> list[float]:
    keep = w > 0  # zero-weight samples must not act as interpolation anchors
    x, w = x[keep], w[keep]
    o = np.argsort(x)
    x, w = x[o], w[o]
    c = np.cumsum(w) - 0.5 * w
    c /= w.sum()
    return [float(np.interp(q, c, x)) for q in qs]


def _ess(w: np.ndarray) -> float:
    s = w.sum()
    return float(s * s / max((w * w).sum(), 1e-300))


def _weights(costs: np.ndarray, t0: float, min_ess: float) -> tuple[np.ndarray, float]:
    finite = np.isfinite(costs)
    if not finite.any():
        return np.ones_like(costs), math.inf
    dc = np.where(finite, costs - costs[finite].min(), np.inf)
    t = t0
    for _ in range(40):
        w = np.exp(-dc / t)
        if _ess(w) >= min(min_ess, finite.sum()):
            return w, t
        t *= 1.5
    return np.where(finite, 1.0, 0.0), math.inf


def _cast(inp: RetreatInputs, pose: Pose, x: float, y: float, dz: float,
          uv: np.ndarray, max_dist: float) -> tuple[RayHits, float]:  # fmt: skip
    ground = float(inp.sampler.height(np.array([x]), np.array([y]))[0])
    cam_z = ground + inp.station.cam_height
    hits = cast_pixels(inp.sampler, x, y, cam_z, uv[:, 0], uv[:, 1], inp.width, inp.height,
                       pose, dz=dz, max_dist=max_dist)  # fmt: skip
    return hits, cam_z


def _measure(hits: RayHits, ref: Margins) -> tuple[np.ndarray, np.ndarray]:
    """Distances to the reference outline and the measurable-ray mask (hit, outside outline)."""
    d = np.full(hits.valid.shape, np.nan)
    if hits.valid.any():
        d[hits.valid] = ref.distance(hits.x[hits.valid], hits.y[hits.valid])
    ok = hits.valid & np.isfinite(d) & (d > 0.0)
    return d, ok


def _pick_reference(ref: Margins, hits: RayHits) -> tuple[Margins, str | None]:
    """Restrict `ref` to the glacier (by name) nearest to most then-front points."""
    names = sorted({g.name for g in ref.glaciers})
    if len(names) <= 1:
        return ref, (names[0] if names else None)
    if not hits.valid.any():
        return ref, None
    hx, hy = hits.x[hits.valid], hits.y[hits.valid]
    dist = np.stack([ref.named(n).distance(hx, hy) for n in names])  # (G, K)
    votes = np.bincount(dist.argmin(axis=0), minlength=len(names))
    # ties → smaller median distance
    best = max(range(len(names)), key=lambda i: (votes[i], -float(np.median(dist[i]))))
    return ref.named(names[best]), names[best]


def flow_direction(sampler: HeightSampler, ref: Margins) -> np.ndarray | None:
    """Unit down-glacier vector (east, north): minus the mean DEM gradient over a grid of points
    inside the reference outline; None when the outline holds no samples or is nearly flat."""
    if not ref.glaciers:
        return None
    allp = np.vstack([r for g in ref.glaciers for r in g.rings])
    x0, y0 = allp.min(axis=0)
    x1, y1 = allp.max(axis=0)
    gx, gy = np.meshgrid(np.linspace(x0, x1, FLOW_GRID), np.linspace(y0, y1, FLOW_GRID))
    inside = ref.contains(gx.ravel(), gy.ravel())
    px, py = gx.ravel()[inside], gy.ravel()[inside]
    if len(px) < 3:
        return None
    s = FLOW_STEP_M
    dzdx = (sampler.height(px + s, py) - sampler.height(px - s, py)) / (2 * s)
    dzdy = (sampler.height(px, py + s) - sampler.height(px, py - s)) / (2 * s)
    ok = np.isfinite(dzdx) & np.isfinite(dzdy)
    if ok.sum() < 3:
        return None
    g = np.array([float(dzdx[ok].mean()), float(dzdy[ok].mean())])
    norm = float(np.hypot(*g))
    if norm < MIN_FLOW_SLOPE:
        return None
    return -g / norm


def margin_geometry(hits: RayHits, ok: np.ndarray, d: np.ndarray, ref: Margins,
                    flow: np.ndarray | None) -> dict[str, Any]:  # fmt: skip
    """`margin_geometry`, `flow_alignment`, `terminus_point_m`, `p90_m` (unrounded) of the
    measurable rays `ok` with distances `d` (see 6. in the module docstring)."""
    out: dict[str, Any] = {"margin_geometry": None, "flow_alignment": None,
                           "front_flow_angle_deg": None, "terminus_point_m": None,
                           "p90_m": None}  # fmt: skip
    if not ok.any():
        return out
    hx, hy, dd = hits.x[ok], hits.y[ok], d[ok]
    out["p90_m"] = float(np.percentile(dd, 90))
    if flow is None:
        return out
    nx, ny = ref.nearest(hx, hy)
    vx, vy = hx - nx, hy - ny
    norm = np.maximum(np.hypot(vx, vy), 1e-9)
    cos_cone = math.cos(math.radians(TERMINUS_CONE_DEG))
    share = float(((vx * flow[0] + vy * flow[1]) / norm >= cos_cone).mean())
    out["flow_alignment"] = share
    # orientation of the visible edge: principal axis of the then-front points
    pts = np.stack([hx, hy], axis=1)
    pts = pts - pts.mean(axis=0)
    along = False
    if len(pts) >= 3:
        _, _, vt = np.linalg.svd(pts, full_matrices=False)
        axis = vt[0]
        proj = pts @ axis
        if float(proj.max() - proj.min()) >= MIN_FRONT_EXTENT_M:
            c = min(abs(float(axis @ flow)), 1.0)
            out["front_flow_angle_deg"] = math.degrees(math.acos(c))
            along = c >= cos_cone
    terminus = share >= MIN_TERMINUS_SHARE and not along
    out["margin_geometry"] = "terminus" if terminus else "lateral"
    out["terminus_point_m"] = float(dd[np.argmax(hx * flow[0] + hy * flow[1])])
    return out


def _pose_spread(inp: RetreatInputs, ref: Margins, uv: np.ndarray, dz: float,
                 cfg: RetreatConfig) -> float:  # fmt: skip
    """Unweighted 1σ retreat spread from the camera orientation: half the retreat change
    between yaw ∓ σ_yaw and between pitch ∓ σ_pitch (nominal pose otherwise), combined in
    quadrature. Yaw moves the front sideways, pitch along the line of sight (usually the larger
    term). A side that cannot be measured contributes nothing."""
    st, p, k = inp.station, inp.pose, cfg.sigma_scale
    total = 0.0
    for dyaw, dpitch in ((cfg.sig_yaw * k, 0.0), (0.0, cfg.sig_pitch * k)):
        r = []
        for sgn in (-1.0, 1.0):
            q = Pose(p.yaw + sgn * dyaw, p.pitch + sgn * dpitch, p.roll, p.fov)
            h, _ = _cast(inp, q, st.x, st.y, dz, uv, MAX_DIST_M)
            d, ok = _measure(h, ref)
            if ok.mean() >= cfg.min_valid_fraction:
                r.append(float(np.median(d[ok])))
        if len(r) == 2:
            total += ((r[1] - r[0]) / 2.0) ** 2
    return math.sqrt(total)


def nominal_retreat(
    inp: RetreatInputs, cfg: RetreatConfig = RetreatConfig()
) -> float | None:
    """Median then-front → reference distance (m) of the nominal realisation only (pose as
    given, mid surface raise, no Monte Carlo): the cheap retreat value the pin-stability guard
    compares between jittered pins. None when fewer than `min_valid_fraction` rays measure."""
    st = inp.station
    uv = resample_polyline(inp.front_px, cfg.n_rays)
    ref = inp.reference.near(st.x, st.y, MAX_DIST_M + FAR_OUTLINE_M)
    hits, _ = _cast(inp, inp.pose, st.x, st.y, cfg.dz_max_m / 2.0, uv, MAX_DIST_M)
    ref, _ = _pick_reference(ref, hits)
    d, ok = _measure(hits, ref)
    if not ok.any() or float(ok.mean()) < cfg.min_valid_fraction:
        return None
    return float(np.median(d[ok]))


def measure_retreat(
    inp: RetreatInputs, status: str, cfg: RetreatConfig = RetreatConfig()
) -> dict[str, Any]:
    st = inp.station
    uv = resample_polyline(inp.front_px, cfg.n_rays)
    ref = inp.reference.near(st.x, st.y, MAX_DIST_M + FAR_OUTLINE_M)
    dz0 = cfg.dz_max_m / 2.0

    # nominal realisation (pose as given, mid surface raise)
    hits, cam_z0 = _cast(inp, inp.pose, st.x, st.y, dz0, uv, MAX_DIST_M)
    ref, ref_name = _pick_reference(ref, hits)
    d0, ok0 = _measure(hits, ref)
    valid_fraction = float(ok0.mean())
    n_hit = int(hits.valid.sum())
    far = bool(ok0.any()) and float(np.median(d0[ok0])) > FAR_OUTLINE_M
    front = [{"lat": round(float(la), 6), "lon": round(float(lo), 6)}
             for la, lo in zip(*utm_to_ll(hits.x[hits.valid], hits.y[hits.valid]), strict=True)]  # fmt: skip
    warnings: list[str] = []
    inside66_frac: float | None = None
    if inp.sanity is not None and n_hit:
        near66 = inp.sanity.near(st.x, st.y, MAX_DIST_M + FAR_OUTLINE_M)
        inside66 = near66.contains(hits.x[hits.valid], hits.y[hits.valid])
        inside66_frac = float(inside66.mean())
        if inside66.mean() > 0.5:
            warnings.append(
                f"{inside66.mean():.0%} of the then-front points fall inside the 1966 outline; "
                "an older front is expected outside it (check the pose or the annotation)"
            )
    if inp.reference_inferred:
        warnings.append(INFERRED_WARNING)
    elif far:
        warnings.append(
            f"the nearest {inp.reference.year or REFERENCE_YEAR} outline is more than "
            f"{FAR_OUTLINE_M:.0f} m from the then-front; the glacier may not be the one in the photo"
        )

    # Monte Carlo
    rng = np.random.default_rng(cfg.seed)
    n, k = cfg.n_samples, cfg.sigma_scale
    p = inp.pose
    yaw = p.yaw + rng.normal(0, cfg.sig_yaw * k, n)
    pitch = p.pitch + rng.normal(0, cfg.sig_pitch * k, n)
    roll = p.roll + rng.normal(0, cfg.sig_roll * k, n)
    fov = p.fov * (1.0 + rng.normal(0, cfg.sig_fov_rel * k, n))
    dxy = rng.normal(0, cfg.sig_pos_m * k, (n, 2))
    dz = rng.uniform(0.0, cfg.dz_max_m, n)
    hit_d = hits.dist[hits.valid]
    max_dist = (
        MAX_DIST_M
        if not len(hit_d)
        else min(MAX_DIST_M, 2.0 * float(hit_d.max()) + 2000.0)
    )

    has_sky = inp.pano is not None and len(inp.sky_u) >= 10
    costs = np.zeros(n)
    retreats = np.full(n, np.nan)
    for j in range(n):
        pj = Pose(float(yaw[j]), float(pitch[j]), float(roll[j]), float(fov[j]))
        x, y = st.x + dxy[j, 0], st.y + dxy[j, 1]
        hj, cam_z = _cast(inp, pj, x, y, float(dz[j]), uv, max_dist)
        dj, okj = _measure(hj, ref)
        if okj.mean() >= cfg.min_valid_fraction:
            retreats[j] = float(np.median(dj[okj]))
        if has_sky:
            assert inp.pano is not None
            pano = shift_panorama(inp.pano, dxy[j, 0], dxy[j, 1], cam_z - cam_z0)
            costs[j] = exact_cost(
                pj.as_array(), inp.sky_u, inp.sky_v, inp.width, inp.height, pano
            )
    # only samples with a retreat value take part in the weighting (ESS, temperature)
    costs = np.where(np.isfinite(costs) & np.isfinite(retreats), costs, np.inf)
    w, temp = _weights(costs, cfg.t0, cfg.min_ess)
    usable = np.isfinite(retreats) & (w > 0)
    floor = max(_pose_spread(inp, ref, uv, dz0, cfg) if usable.any() else 0.0,
                cfg.min_half_width_m)  # fmt: skip
    geom = margin_geometry(hits, ok0, d0, ref, flow_direction(inp.sampler, ref))

    out: dict[str, Any] = {
        "status": "measured",
        "direction": "retreated",
        "retreat_m": None,
        "minus_m": None,
        "plus_m": None,
        "reference_year": inp.reference.year or REFERENCE_YEAR,
        "reference_glacier": ref_name,
        "front_then": front,
        "valid_fraction": round(valid_fraction, 3),
        "terminus_point_m": None,
        "p90_m": None,
        "margin_geometry": geom["margin_geometry"],
        "flow_alignment": None if geom["flow_alignment"] is None
        else round(geom["flow_alignment"], 2),
        "front_flow_angle_deg": None if geom["front_flow_angle_deg"] is None
        else round(geom["front_flow_angle_deg"]),
        "reason": None,
        "warnings": warnings,
        # share of the nominal then-front hits inside the 1966 outline (None: not checked)
        "inside_1966_frac": None if inside66_frac is None else round(inside66_frac, 3),
        # nominal-realisation median distance (no Monte Carlo), for thennow.guard
        "nominal_m": None if not ok0.any() or valid_fraction < cfg.min_valid_fraction
        else round(float(np.median(d0[ok0])), 1),
        "mc": {"samples": n, "usable": int(usable.sum()),
               "ess": round(_ess(w[usable]), 1) if usable.any() else 0.0,
               "temperature": None if not math.isfinite(temp) else round(temp, 4),
               "floor_m": round(floor, 1)},
    }  # fmt: skip
    reason: Reason | None = None
    if status == "needs_click":
        reason = "pose_unconfirmed"
    elif inp.reference_inferred and far:
        reason = "reference_ambiguous"
    elif valid_fraction < cfg.min_valid_fraction or usable.sum() < 0.5 * n:
        reason = "too_few_valid_rays"
    else:
        q16, q50, q84 = _weighted_quantiles(
            retreats[usable], w[usable], (0.16, 0.5, 0.84)
        )
        minus, plus = max(q50 - q16, floor), max(q84 - q50, floor)
        if (minus + plus) / 2.0 > cfg.max_half_width_m:
            reason = "uncertainty_too_large"
        else:
            out |= {"retreat_m": int(round(q50)), "minus_m": int(round(minus)),
                    "plus_m": int(round(plus))}  # fmt: skip
            for k in ("terminus_point_m", "p90_m"):
                if geom[k] is not None:
                    out[k] = int(round(geom[k]))
    if reason is not None:
        # retreated when most rays that hit the ground land outside the modern outline;
        # an unconfirmed pose or an ambiguous reference says nothing about the direction
        outside = int(ok0.sum())
        direction = (
            "retreated"
            if reason in ("uncertainty_too_large", "too_few_valid_rays")
            and n_hit
            and outside / n_hit >= 0.5
            and outside > 0
            else "unknown"
        )
        out |= {"status": "qualitative", "direction": direction, "reason": reason}
    return out
