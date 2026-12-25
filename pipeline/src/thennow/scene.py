"""Synthetic "today" view from the camera pose of a historic photo (CPU only, numpy).

Per work pixel (`WORK_WIDTH` px wide) a ray is marched over the DEM up to MAX_DIST_M in chunks of
CHUNK_RAYS rays; rays above the station panorama's skyline (`Panorama.lookup`) are sky and are
not marched. Ground colour = orthoimage × hillshade, then aerial haze 1 − exp(−d / FOG_M); sky is a
vertical gradient. The result is upscaled to the photo size.

The 2015 glacier outline is projected separately into a transparent PNG, with occlusion against
the rendered depth.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import maximum_filter

from .camera import Pose, dir_to_pixel, pixel_to_dir
from .geo import curvature_drop
from .margins import Margins
from .ortho import Ortho
from .render import HeightSampler, Panorama, march_distances

WORK_WIDTH = 640
MAX_DIST_M = 30_000.0
CHUNK_RAYS = 20_000
BLOCK_STEPS = 24  # samples marched per pass; rays that hit drop out between passes
GRAD_STEP_M = 10.0
FOG_M = 40_000.0
SUN_AZ, SUN_EL = 315.0, 45.0  # conventional hillshade light (NW, 45°)
FOG_RGB = np.array([0.80, 0.84, 0.89], np.float32)
SKY_HORIZON = np.array([0.82, 0.87, 0.93], np.float32)
SKY_ZENITH = np.array([0.36, 0.53, 0.80], np.float32)
NEUTRAL_RGB = np.array([0.62, 0.62, 0.58], np.float32)  # no-imagery ground
OUTLINE_RGBA = (80, 225, 255, 255)
HALO_RGBA = (0, 0, 0, 150)
# outline vertex visible when its distance ≤ D × (1 + rel) + min(abs, near_frac × D), D = 3×3 max
# of the terrain-hit depth (the absolute slack shrinks for near terrain)
OCCLUSION_REL = 0.03
OCCLUSION_ABS_M = 25.0
OCCLUSION_NEAR_FRAC = 0.02
# sky alignment mask: a skyline jump > JUMP_FRAC × height between neighbouring samples splits
# runs; jump-bounded runs with < MIN_RUN_FRAC of the samples are detection outliers
JUMP_FRAC = 0.04
MIN_RUN_FRAC = 0.2
# a steep ramp (consecutive samples with |dv/du| ≥ RAMP_SLOPE, same sign, total rise > the jump
# threshold) is the DP of `skyline.detect_skyline` climbing at its maximum slope onto a burned-in
# caption/frame: it splits runs like a jump and its interior samples are dropped. A run lifted
# above both neighbours by such breaks (an "island") with < ISLAND_FRAC of the samples is a
# caption band too (Chaney/Shepard titles: ~20 % of the columns, flat, 2–4 % below the top) —
# but only when flat (v range ≤ CAPTION_FLAT_FRAC × height) and near the top (median v ≤
# CAPTION_TOP_FRAC × height): a horn/pinnacle has steep flanks on both sides too, yet relief.
RAMP_SLOPE = (
    4.0  # ≈ 76° in the image; terrain edges in the gallery stay below this when long
)
ISLAND_FRAC = 0.35
CAPTION_FLAT_FRAC = 0.03  # Chaney 15 px / 894, Shepard 11 px / 865
CAPTION_TOP_FRAC = 0.08  # Chaney 3.3 %, Shepard 2.2 % of the height


def scene_distances(max_dist: float = MAX_DIST_M) -> np.ndarray:
    return march_distances(2.0, max_dist, 0.022, 4.0, 250.0)


@dataclass
class Scene:
    rgb: np.ndarray  # (h, w, 3) uint8, work size
    sky: np.ndarray  # (h, w) bool
    depth: np.ndarray  # horizontal distance of the terrain hit (m); NaN = sky / no hit
    hit: np.ndarray  # (h, w) bool: the ray met the DEM within max_dist
    width: int  # photo size the pose refers to
    height: int
    naip_fraction: float = (
        0.0  # share of the terrain pixels draped with orthoimagery (0..1)
    )

    @property
    def scale(self) -> tuple[float, float]:
        """(sx, sy): photo pixels per work pixel along u and v (separate: rounding of the work
        height must not shift the bottom edge)."""
        wh, ww = self.depth.shape
        return self.width / ww, self.height / wh


def work_size(width: int, height: int, work_width: int = WORK_WIDTH) -> tuple[int, int]:
    ww = min(work_width, width)
    return ww, max(1, round(height * ww / width))


def march(
    sampler: HeightSampler,
    cam_x: float,
    cam_y: float,
    cam_z: float,
    ground_z: float,
    az: np.ndarray,
    el: np.ndarray,
    dists: np.ndarray,
) -> np.ndarray:
    """Horizontal hit distance per ray (NaN = no hit), memory bounded by the caller's chunk."""
    n = az.size
    a = np.radians(az)
    sa, ca, te = np.sin(a), np.cos(a), np.tan(np.radians(el))
    drop = curvature_drop(dists)
    hit_d = np.full(n, np.nan)
    active = np.arange(n)
    # f = terrain − ray height (m); at d = 0 the ground is below the camera
    prev_f = np.full(n, ground_z - cam_z)
    prev_d = 0.0
    for k0 in range(0, len(dists), BLOCK_STEPS):
        dk = dists[k0 : k0 + BLOCK_STEPS]
        xs = cam_x + sa[active, None] * dk
        ys = cam_y + ca[active, None] * dk
        f = sampler.height(xs, ys) - drop[k0 : k0 + BLOCK_STEPS] - cam_z
        f -= dk * te[active, None]
        f = np.where(np.isfinite(f), f, -np.inf)  # outside the DEM: never a hit
        above = f >= 0.0
        got = above.any(axis=1)
        if got.any():
            rows = np.nonzero(got)[0]
            k = np.argmax(above[rows], axis=1)
            f1 = f[rows, k]
            f0 = np.where(k > 0, f[rows, np.maximum(k - 1, 0)], prev_f[active[rows]])
            d0 = np.where(k > 0, dk[np.maximum(k - 1, 0)], prev_d)
            with np.errstate(divide="ignore", invalid="ignore"):
                t = np.where(np.isfinite(f0), f0 / (f0 - f1), 1.0)
            hit_d[active[rows]] = d0 + np.clip(t, 0.0, 1.0) * (dk[k] - d0)
        prev_f[active] = f[:, -1]
        prev_d = float(dk[-1])
        active = active[~got]
        if active.size == 0:
            break
    return hit_d


def _sky_rgb(el: np.ndarray) -> np.ndarray:
    t = np.clip(el / 40.0, 0.0, 1.0)[:, None].astype(np.float32)
    return SKY_HORIZON * (1 - t) + SKY_ZENITH * t


def _haze(rgb: np.ndarray, d: np.ndarray) -> np.ndarray:
    f = (1.0 - np.exp(-d / FOG_M))[:, None].astype(np.float32)
    return rgb * (1 - f) + FOG_RGB * f


def _lambert(sampler: HeightSampler, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    s = GRAD_STEP_M
    gx = (sampler.height(x + s, y) - sampler.height(x - s, y)) / (2 * s)
    gy = (sampler.height(x, y + s) - sampler.height(x, y - s)) / (2 * s)
    sa, se = np.radians(SUN_AZ), np.radians(SUN_EL)
    lx, ly, lz = np.sin(sa) * np.cos(se), np.cos(sa) * np.cos(se), np.sin(se)
    lam = (-gx * lx - gy * ly + lz) / np.sqrt(gx * gx + gy * gy + 1.0)
    return np.clip(np.nan_to_num(lam, nan=lz), 0.0, 1.0).astype(np.float32)


def render_scene(
    sampler: HeightSampler,
    cam_x: float,
    cam_y: float,
    pano: Panorama,
    pose: Pose,
    width: int,
    height: int,
    ortho: Ortho | None = None,
    work_width: int = WORK_WIDTH,
    max_dist: float = MAX_DIST_M,
    cull_sky: bool = True,
) -> Scene:
    """Render the view of `pose` (photo `width`×`height`) from (cam_x, cam_y, pano.cam_z).

    `cull_sky=False` marches the sky pixels too (tests: the raycast skyline vs the panorama).
    """
    ww, wh = work_size(width, height, work_width)
    sx, sy = width / ww, height / wh  # work pixel centre → photo pixel coordinates
    uu, vv = np.meshgrid(
        (np.arange(ww) + 0.5) * sx - 0.5, (np.arange(wh) + 0.5) * sy - 0.5
    )
    az, el = pixel_to_dir(uu.ravel(), vv.ravel(), width, height, pose)
    sky = el > pano.lookup(az)
    cam_z = pano.cam_z
    ground_z = float(sampler.height(np.array([cam_x]), np.array([cam_y]))[0])
    dists = scene_distances(max_dist)
    depth = np.full(az.size, np.nan)
    todo = np.nonzero(~sky)[0] if cull_sky else np.arange(az.size)
    for i in range(0, todo.size, CHUNK_RAYS):
        idx = todo[i : i + CHUNK_RAYS]
        depth[idx] = march(
            sampler, cam_x, cam_y, cam_z, ground_z, az[idx], el[idx], dists
        )
    hit = np.isfinite(depth)
    if not cull_sky:
        depth[sky] = np.where(hit[sky], depth[sky], np.nan)

    rgb = np.empty((az.size, 3), np.float32)
    rgb[sky] = _sky_rgb(el[sky])
    g = np.nonzero(~sky & hit)[0]
    n_naip = 0
    if g.size:
        a = np.radians(az[g])
        hx = cam_x + np.sin(a) * depth[g]
        hy = cam_y + np.cos(a) * depth[g]
        lam = _lambert(sampler, hx, hy)[:, None]
        col = np.broadcast_to(NEUTRAL_RGB * (0.25 + 0.85 * lam), (g.size, 3)).copy()
        if ortho is not None:
            img, ok = ortho.sample(hx, hy)
            col[ok] = img[ok] * (0.7 + 0.5 * lam[ok])
            n_naip = int(ok.sum())
        rgb[g] = _haze(np.clip(col, 0.0, 1.0), depth[g])
    # ground per the panorama but beyond max_dist / grazing: neutral, hazed by the pano distance
    miss = np.nonzero(~sky & ~hit)[0]
    if miss.size:
        far = pano.lookup_dist(az[miss]).astype(float)
        rgb[miss] = _haze(np.broadcast_to(NEUTRAL_RGB * 0.6, (miss.size, 3)), far)
    n_ground = int((~sky).sum())
    out = np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8).reshape(wh, ww, 3)
    return Scene(out, sky.reshape(wh, ww), depth.reshape(wh, ww), hit.reshape(wh, ww),
                 width, height, n_naip / n_ground if n_ground else 0.0)  # fmt: skip


def visible(
    scene: Scene,
    cam_x: float,
    cam_y: float,
    cam_z: float,
    pose: Pose,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project world points into the photo: (u, v, visible). Visible = in frame, in front, and not
    behind the rendered terrain: distance ≤ the 3×3 max of the terrain-hit depths around its
    pixel (sky / no-hit pixels are ignored; a pixel with no terrain hit around never occludes)
    plus a tolerance that shrinks for near terrain."""
    x, y, z = (np.asarray(t, float).ravel() for t in (x, y, z))
    d = np.hypot(x - cam_x, y - cam_y)
    az = np.degrees(np.arctan2(x - cam_x, y - cam_y)) % 360.0
    el = np.degrees(np.arctan2(z - curvature_drop(d) - cam_z, d))
    u, v, front = dir_to_pixel(az, el, scene.width, scene.height, pose)
    wh, ww = scene.depth.shape
    sx, sy = scene.scale
    inframe = (
        front & (u >= 0) & (u <= scene.width - 1) & (v >= 0) & (v <= scene.height - 1)
    )
    dmap = np.where(scene.hit, scene.depth, -np.inf)  # only terrain hits take part
    dmax = maximum_filter(dmap, size=3, mode="nearest")
    dmax = np.where(
        np.isfinite(dmax), dmax, np.inf
    )  # nothing hit around: never occludes
    cu = np.clip(np.floor(np.nan_to_num((u + 0.5) / sx)), 0, ww - 1).astype(np.intp)
    cv = np.clip(np.floor(np.nan_to_num((v + 0.5) / sy)), 0, wh - 1).astype(np.intp)
    dm = dmax[cv, cu]
    tol = dm * OCCLUSION_REL + np.minimum(OCCLUSION_ABS_M, OCCLUSION_NEAR_FRAC * dm)
    ok = inframe & (d <= dm + tol)
    return u, v, ok


def draw_outline(
    scene: Scene,
    sampler: HeightSampler,
    cam_x: float,
    cam_y: float,
    cam_z: float,
    pose: Pose,
    margins: Margins,
    out: Path,
) -> int:
    """Transparent PNG (photo size) with the visible parts of `margins`; returns the number of
    visible vertices."""
    w, h = scene.width, scene.height
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    t = max(2, round(w / 500))
    jump = max(8.0, 0.04 * w)  # a longer step between neighbours is a gap, not a line
    n_vis = 0
    lines: list[list[tuple[float, float]]] = []
    for g in margins.near(cam_x, cam_y, MAX_DIST_M).glaciers:
        for ring in g.rings:
            r = np.vstack([ring, ring[:1]])  # closed
            z = sampler.height(r[:, 0], r[:, 1])
            u, v, ok = visible(scene, cam_x, cam_y, cam_z, pose, r[:, 0], r[:, 1], z)
            ok &= np.isfinite(z)
            n_vis += int(ok[:-1].sum())
            seg: list[tuple[float, float]] = []
            for i in range(len(r)):
                if (
                    ok[i]
                    and seg
                    and np.hypot(u[i] - seg[-1][0], v[i] - seg[-1][1]) > jump
                ):
                    lines.append(seg)
                    seg = []
                if ok[i]:
                    seg.append((float(u[i]), float(v[i])))
                elif seg:
                    lines.append(seg)
                    seg = []
            if seg:
                lines.append(seg)
    for seg in lines:
        if len(seg) > 1:
            draw.line(seg, fill=HALO_RGBA, width=t + 2, joint="curve")
    for seg in lines:
        if len(seg) > 1:
            draw.line(seg, fill=OUTLINE_RGBA, width=t, joint="curve")
    _save(canvas, out, "PNG")
    return n_vis


def save_render(scene: Scene, out: Path, quality: int = 88) -> None:
    """Upscale the work-size render to the photo size and write a JPEG."""
    im = Image.fromarray(scene.rgb, "RGB")
    if im.size != (scene.width, scene.height):
        im = im.resize((scene.width, scene.height), Image.Resampling.BICUBIC)
    _save(im, out, "JPEG", quality=quality)


def _save(im: Image.Image, out: Path, fmt: str, **kw: int) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f"{out.name}.{uuid.uuid4().hex[:8]}.tmp")  # concurrent writers
    im.save(tmp, format=fmt, **kw)
    tmp.replace(out)


def skyline_mask(sk: np.ndarray, height: int) -> np.ndarray:
    """Columns of a detected photo skyline (`sk` = [[u, v]] sorted by u) that are kept for the
    alignment score. The skyline is split into runs at sudden jumps (|Δv| > JUMP_FRAC × height)
    and at gaps in u; runs that start or end at such a jump and hold fewer than MIN_RUN_FRAC of
    the samples are dropped as detection outliers (caption boxes, clouds, frame edges).

    Steep ramps count as jumps: the skyline detector's DP can move at most a few pixels per
    column, so it climbs onto a burned-in caption as a run of maximum-slope steps (|dv/du| ≥
    RAMP_SLOPE) none of which alone exceeds the jump threshold. Such a ramp (total |Δv| above the
    jump threshold) splits runs; its interior samples are dropped only when a run it joins is
    dropped. A run that a rising break enters and a falling break leaves (it sits above both
    neighbours) with fewer than ISLAND_FRAC of the samples, a flat top (v range ≤
    CAPTION_FLAT_FRAC × height) and close to the top edge (median v ≤ CAPTION_TOP_FRAC × height)
    is dropped as a caption band. A rising ramp followed by a falling ramp around a top no wider
    than the two flanks is a horn: its ramps do not break the skyline at all. The mask uses
    only the photo skyline, never the render, so it cannot favour the render."""
    n = len(sk)
    if n == 0:
        return np.zeros(0, bool)
    if n == 1:
        return np.ones(1, bool)
    du, dvs = np.diff(sk[:, 0]), np.diff(sk[:, 1])
    dv = np.abs(dvs)
    step = float(np.median(du))
    gap = du > 2.5 * step
    thr = max(8.0, JUMP_FRAC * height)
    # break per step: +1 = skyline drops (v grows), −1 = skyline rises, 0 = none
    brk = np.where(~gap & (dv > thr), np.sign(dvs), 0.0)
    keep = np.ones(n, bool)
    on_ramp = np.zeros(n, bool)  # interior samples of a steep ramp
    ramps: list[tuple[int, int]] = []
    steep = ~gap & (dv >= RAMP_SLOPE * np.maximum(du, 1e-9)) & (dv > 0)
    i = 0
    while i < n - 1:
        if not steep[i]:
            i += 1
            continue
        j = i
        while j + 1 < n - 1 and steep[j + 1] and np.sign(dvs[j + 1]) == np.sign(dvs[i]):
            j += 1
        if dv[i : j + 1].sum() > thr:
            brk[i : j + 1] = np.sign(dvs[i])
            on_ramp[i + 1 : j + 1] = True
            ramps.append((i, j + 1))  # samples i (foot/top) … j + 1 (other end)
        i = j + 1
    # horn: a rising ramp followed (no other break in between) by a falling ramp around a top
    # no wider than its two flanks — a sharp peak, not a band the DP climbed onto; its ramps are
    # ordinary skyline (a caption/cloud band is many times wider than the max-slope ramps)
    u = sk[:, 0]
    for (a1, b1), (a2, b2) in zip(ramps, ramps[1:], strict=False):
        if not (
            brk[a1] < 0 < brk[a2] and not brk[b1:a2].any() and not gap[a1:b2].any()
        ):
            continue
        if u[a2] - u[b1] <= (u[b1] - u[a1]) + (u[b2] - u[a2]):
            brk[a1:b1] = brk[a2:b2] = 0.0
            on_ramp[a1:b2] = False
    ramps = [(a, b) for a, b in ramps if brk[a] != 0]
    cut = np.nonzero(gap | (brk != 0))[0]  # run boundary after sample i
    starts, ends = np.r_[0, cut + 1], np.r_[cut + 1, n]
    for a, b in zip(starts, ends, strict=True):
        real = ~on_ramp[a:b]
        size = int(real.sum())
        if size == 0:
            continue  # ramp interior: decided below from its neighbours
        left = brk[a - 1] if a > 0 else 0.0
        right = brk[b - 1] if b < n else 0.0
        jumpy = left != 0 or right != 0
        # entered rising, left falling: above both neighbours — a caption band only when it is
        # also flat and hugs the top of the frame; a horn/pinnacle has relief and sits lower
        vs = sk[a:b, 1][real]
        island = (
            left < 0
            and right > 0
            and size < ISLAND_FRAC * n
            and float(vs.max() - vs.min()) <= CAPTION_FLAT_FRAC * height
            and float(np.median(vs)) <= CAPTION_TOP_FRAC * height
        )
        if (jumpy and size < MIN_RUN_FRAC * n) or island:
            keep[a:b] = False
    # a ramp's own samples are dropped only when it climbs onto/off a dropped run (caption,
    # outlier); a ramp between two kept runs is a steep terrain flank (horn) and stays
    for a, b in ramps:
        if not (keep[a] and keep[b]):
            keep[a + 1 : b] = False
    return keep


@dataclass
class SkyAlignment:
    sky_iou: (
        float | None
    )  # global masked IoU (Σ intersection / Σ union over kept columns)
    coverage: float  # fraction of the photo columns used (0..1)
    sky_iou_median: (
        float | None
    )  # median of the per-column IoU (all detected columns), info only


def sky_iou(
    pano: Panorama, pose: Pose, width: int, height: int, sky_px: np.ndarray
) -> SkyAlignment:
    """Sky agreement of render and photo. For the photo columns with a detected skyline
    (`sky_px` = [[u, v]]) that pass `skyline_mask`, the render sky (above the DEM skyline) and the
    photo sky (above the detected skyline) are compared: global IoU = Σ intersection / Σ union.
    `coverage` = share of the photo columns that entered the score."""
    sk = np.asarray(sky_px, float).reshape(-1, 2)
    sk = sk[np.isfinite(sk).all(axis=1) & (sk[:, 0] >= 0) & (sk[:, 0] <= width - 1)]
    sk = sk[np.argsort(sk[:, 0], kind="stable")]
    if len(sk) < 10:
        return SkyAlignment(None, 0.0, None)
    vv = np.arange(height, dtype=float)
    uu = np.broadcast_to(sk[:, :1], (len(sk), height))
    az, el = pixel_to_dir(uu, np.broadcast_to(vv, uu.shape), width, height, pose)
    render_sky = el > pano.lookup(az)
    photo_sky = vv[None, :] < sk[:, 1:2]
    union = (render_sky | photo_sky).sum(axis=1)
    inter = (render_sky & photo_sky).sum(axis=1)
    has = union > 0
    median = float(np.median(inter[has] / union[has])) if has.sum() >= 10 else None
    keep = skyline_mask(sk, height) & has
    # each sample stands for one sampling step of photo columns
    step = float(np.median(np.diff(sk[:, 0])))
    cols = np.zeros(width, bool)
    half = max(0.5, step / 2)
    for u in sk[keep, 0]:
        cols[max(0, int(np.floor(u - half + 0.5))) : int(np.floor(u + half + 0.5))] = (
            True
        )
    coverage = float(cols.mean())
    if keep.sum() < 10:
        return SkyAlignment(None, coverage, median)
    return SkyAlignment(float(inter[keep].sum() / union[keep].sum()), coverage, median)
