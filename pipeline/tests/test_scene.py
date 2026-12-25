"""Synthetic "today" render: sky mask vs panorama skyline, determinism, occlusion, outline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scipy.ndimage import maximum_filter

from thennow.camera import Pose
from thennow.geo import curvature_drop
from thennow.margins import Glacier, Margins
from thennow.ortho import Ortho, OrthoGrid
from thennow.render import render_panorama
from thennow.scene import draw_outline, render_scene, save_render, sky_iou, visible
from thennow.synthetic import skyline_from_pano, synthetic_terrain

W, H = 360, 240
POSE = Pose(40.0, 3.0, 1.5, 55.0)
GALLERY = Path(__file__).resolve().parents[2] / "data" / "gallery"
SKY_IOU_GOLDEN = (
    0.85  # floor of the global masked sky IoU (see test_gallery_render_golden)
)


@pytest.fixture(scope="module")
def world():
    terrain = synthetic_terrain(seed=3)
    pano = render_panorama(terrain, 0.0, 0.0, max_dist=38_000.0)
    return terrain, pano


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum() / (a | b).sum())


def test_raycast_sky_matches_panorama_skyline(world):
    terrain, pano = world
    sc = render_scene(terrain, 0.0, 0.0, pano, POSE, W, H, work_width=W, max_dist=38_000.0,
                      cull_sky=False)  # fmt: skip
    assert sc.sky.any() and (~sc.sky).any()
    assert _mask_iou(~sc.hit, sc.sky) >= 0.98
    # the panorama sky mask equals the photo-convention skyline (rows above it)
    rows, ok = skyline_from_pano(pano, W, H, POSE)
    sky_rows = np.arange(H)[:, None] < rows[None, :]
    assert ok.mean() > 0.9
    assert _mask_iou(sc.sky[:, ok], sky_rows[:, ok]) >= 0.98


def _skyline(pano):
    rows, ok = skyline_from_pano(pano, W, H, POSE)
    cols = np.nonzero(ok)[0]
    return np.stack([cols, rows[cols]], axis=1).astype(float)


def test_sky_iou_of_exact_skyline_is_one(world):
    _, pano = world
    sk = _skyline(pano)
    al = sky_iou(pano, POSE, W, H, sk)
    assert al.sky_iou is not None and al.sky_iou >= 0.98
    assert al.coverage == pytest.approx(len(sk) / W, abs=0.01)
    shifted = sky_iou(pano, POSE, W, H, sk + [0, 40]).sky_iou
    assert shifted is not None and shifted < al.sky_iou


def test_sky_iou_global_is_not_inflated_by_a_wrong_minority(world):
    # 30 % of the columns (one contiguous run) detected far too low: the per-column median
    # stays high, the global masked IoU must drop (the run is too long to count as an outlier)
    _, pano = world
    sk = _skyline(pano)
    bad = sk.copy()
    n = len(bad)
    bad[n // 3 : n // 3 + int(0.3 * n), 1] += 90
    al = sky_iou(pano, POSE, W, H, bad)
    assert al.sky_iou_median is not None and al.sky_iou_median >= 0.95
    assert al.sky_iou is not None and al.sky_iou < al.sky_iou_median - 0.1
    assert al.coverage > 0.9  # nothing masked


def test_sky_iou_masks_short_jump_bounded_outliers(world):
    # a caption box: 10 % of the columns jump to the frame top → masked, coverage drops
    _, pano = world
    sk = _skyline(pano)
    cap = sk.copy()
    n = len(cap)
    cap[: int(0.1 * n), 1] = 3.0
    clean, al = sky_iou(pano, POSE, W, H, sk), sky_iou(pano, POSE, W, H, cap)
    assert al.sky_iou == pytest.approx(clean.sky_iou, abs=0.01)
    assert al.coverage == pytest.approx(clean.coverage - 0.1 * n / W, abs=0.02)


def _caption(
    sk: np.ndarray, frac: float, top: float = 8.0, slope: float = 8.0
) -> np.ndarray:
    """Replace the first `frac` of the columns by a burned-in caption as the detector sees it:
    a max-slope ramp up from the ridge to a flat band near the top edge, and a ramp back down
    (|Δv| per column below the jump threshold, as the DP limits it)."""
    out = sk.copy()
    n = int(frac * len(sk))
    v0, v1 = out[0, 1], out[n, 1]
    band = np.full(n, top) + 2.0 * np.sin(np.arange(n))  # text: a few px of wiggle
    up = np.maximum(v0 - slope * np.arange(n), band)  # ramp up from the left
    down = np.maximum(v1 - slope * (n - np.arange(n)), band)  # ramp down to the ridge
    out[:n, 1] = np.maximum(up, down)
    return out


def test_skyline_mask_drops_steep_ramp_caption(world):
    # Chaney/Shepard-like title: ~20 % of the columns, entered and left by ramps whose single
    # steps (8 px) stay below the jump threshold (0.04 × 240 ≈ 9.6 px)
    from thennow.scene import skyline_mask

    _, pano = world
    sk = _skyline(pano)
    assert np.abs(np.diff(sk[:, 1])).max() < 0.04 * H  # the clean ridge has no jumps
    for frac in (0.15, 0.22, 0.3):
        cap = _caption(sk, frac)
        assert np.abs(np.diff(cap[:, 1])).max() <= 0.04 * H + 1e-9  # no single jump
        m = skyline_mask(cap, H)
        n = int(frac * len(sk))
        bad = cap[:, 1] < sk[:, 1] - 3  # samples moved onto the caption/ramps
        assert not m[bad].any(), frac
        assert m[n + 5 :].all(), frac  # the ridge right of the caption is kept
        clean, al = sky_iou(pano, POSE, W, H, sk), sky_iou(pano, POSE, W, H, cap)
        assert al.sky_iou == pytest.approx(clean.sky_iou, abs=0.01)


def test_skyline_mask_keeps_mountain_skyline(world):
    from thennow.scene import skyline_mask

    _, pano = world
    sk = _skyline(pano)
    assert skyline_mask(sk, H).all()
    # a sharp pinnacle (steep but lower than the jump threshold) and a long steep face that
    # rises once (no matching fall: not an island) keep every off-ramp sample
    peak = sk.copy()
    c = len(sk) // 2
    peak[c - 2 : c + 3, 1] -= np.array([0.0, 4.0, 8.0, 4.0, 0.0])
    assert skyline_mask(peak, H).all()
    face = sk.copy()
    face[c:, 1] -= 40.0 * np.clip(
        (np.arange(len(sk) - c)) / 8.0, 0.0, 1.0
    )  # 5 px/col, 40 px
    m = skyline_mask(face, H)
    assert m[: c + 1].all() and m[c + 8 :].all() and (~m).sum() <= 8


@pytest.mark.parametrize("top_cols", [0, 3])
def test_skyline_mask_keeps_horn(world, top_cols):
    # a horn (Gould/Reynolds-like): steep flanks on both sides (6 px/col ≥ RAMP_SLOPE, each step
    # below the jump threshold), narrow (< ISLAND_FRAC of the columns) and its summit near the
    # frame top — geometrically a rising + falling ramp like a caption, but the top is no wider
    # than its flanks, so every sample is kept
    from thennow.scene import ISLAND_FRAC, RAMP_SLOPE, skyline_mask

    _, pano = world
    sk = _skyline(pano)
    n = len(sk)
    c = n // 2
    apex, slope = 12.0, 6.0
    k = int((sk[c, 1] - apex) / slope)  # flank width (samples)
    assert k >= 5 and 2 * k + top_cols < ISLAND_FRAC * n
    assert (
        slope >= RAMP_SLOPE * float(np.median(np.diff(sk[:, 0]))) and slope < 0.04 * H
    )
    horn = sk.copy()
    d = np.arange(n) - c
    flank = np.clip(np.abs(d) - top_cols // 2, 0, None)
    near = flank <= k
    horn[near, 1] = np.minimum(sk[near, 1], apex + slope * flank[near])
    assert horn[:, 1].min() <= apex + 1e-9
    assert skyline_mask(horn, H).all()


def test_naip_fraction(world):
    terrain, pano = world
    none = render_scene(terrain, 0.0, 0.0, pano, POSE, W, H, work_width=W)
    assert none.naip_fraction == 0.0
    full = Ortho([OrthoGrid(np.full((900, 900, 3), 120, np.uint8), -45_000.0, 45_000.0, 100.0)],
                 "NAIP", 2021)  # fmt: skip
    sc = render_scene(terrain, 0.0, 0.0, pano, POSE, W, H, full, work_width=W)
    ground = (~sc.sky).sum()
    assert sc.naip_fraction == pytest.approx(sc.hit[~sc.sky].sum() / ground, abs=1e-9)
    assert sc.naip_fraction > 0.9
    # the east half only (x ≥ 0)
    half = Ortho([OrthoGrid(np.full((900, 450, 3), 120, np.uint8), 0.0, 45_000.0, 100.0)],
                 "NAIP", 2021)  # fmt: skip
    sh = render_scene(terrain, 0.0, 0.0, pano, POSE, W, H, half, work_width=W)
    assert 0.0 < sh.naip_fraction < sc.naip_fraction


def test_scale_per_axis():
    # 1000×601 at work width 640 → work height 385 (rounded); v must use its own scale
    from thennow.scene import Scene

    sc = Scene(np.zeros((385, 640, 3), np.uint8), np.zeros((385, 640), bool),
               np.zeros((385, 640)), np.zeros((385, 640), bool), 1000, 601)  # fmt: skip
    sx, sy = sc.scale
    assert sx == pytest.approx(1000 / 640) and sy == pytest.approx(601 / 385)
    assert 385 * sy == pytest.approx(601, abs=1e-9)  # bottom edge = photo bottom edge
    assert abs(385 * sx - 601) > 0.5  # a single scale would shift it


def test_render_is_deterministic(world, tmp_path):
    terrain, pano = world
    ortho = Ortho([OrthoGrid(np.full((400, 400, 3), 120, np.uint8), -10_000.0, 10_000.0, 50.0)],
                  "NAIP", 2021)  # fmt: skip
    a = render_scene(terrain, 0.0, 0.0, pano, POSE, W * 2, H * 2, ortho, work_width=W)
    b = render_scene(terrain, 0.0, 0.0, pano, POSE, W * 2, H * 2, ortho, work_width=W)
    np.testing.assert_array_equal(a.rgb, b.rgb)
    np.testing.assert_array_equal(a.depth, b.depth)
    save_render(a, tmp_path / "a.jpg")
    save_render(b, tmp_path / "b.jpg")
    assert (tmp_path / "a.jpg").read_bytes() == (tmp_path / "b.jpg").read_bytes()
    with Image.open(tmp_path / "a.jpg") as im:
        assert im.size == (W * 2, H * 2)  # upscaled to the photo size


def test_occlusion(world):
    terrain, pano = world
    sc = render_scene(terrain, 0.0, 0.0, pano, POSE, W, H, work_width=W)
    from thennow.camera import pixel_to_dir

    # away from silhouettes (the 3×3 depth max there is the farther surface, by design)
    dmax = maximum_filter(np.where(sc.hit, sc.depth, np.inf), size=3, mode="nearest")
    vv, uu = np.nonzero(sc.hit & (sc.depth > 300) & (dmax < sc.depth * 1.3))
    pick = np.linspace(0, len(uu) - 1, 300).round().astype(int)
    uu, vv = uu[pick], vv[pick]
    az, el = pixel_to_dir(uu.astype(float), vv.astype(float), W, H, POSE)
    d = sc.depth[vv, uu]
    a = np.radians(az)
    cam_z = pano.cam_z
    # terrain hit points are visible
    hx, hy = np.sin(a) * d, np.cos(a) * d
    _, _, ok = visible(sc, 0.0, 0.0, cam_z, POSE, hx, hy, terrain.height(hx, hy))
    assert ok.mean() >= 0.99
    # points further along the same rays lie behind the terrain → hidden
    far = d * 1.6
    fx, fy = np.sin(a) * far, np.cos(a) * far
    fz = cam_z + far * np.tan(np.radians(el)) + curvature_drop(far)
    u, v, ok = visible(sc, 0.0, 0.0, cam_z, POSE, fx, fy, fz)
    np.testing.assert_allclose(u, uu, atol=0.6)  # same pixel …
    np.testing.assert_allclose(v, vv, atol=0.6)
    assert not ok.any()  # … but occluded


class _RidgeValley:
    """Flat plain, an east–west ridge (400 m, crest at y = 2150 m), a valley floor behind it."""

    def height(self, x, y):
        y = np.asarray(y, float)
        return np.broadcast_to(400.0 * np.clip(1 - np.abs(y - 2150.0) / 300.0, 0, 1),
                               np.broadcast(np.asarray(x), y).shape).copy()  # fmt: skip


def test_occlusion_valley_behind_ridge(tmp_path):
    from thennow.camera import pixel_to_dir

    terrain = _RidgeValley()
    pose = Pose(0.0, 4.0, 0.0, 50.0)
    pano = render_panorama(terrain, 0.0, 0.0, max_dist=20_000.0)
    sc = render_scene(terrain, 0.0, 0.0, pano, pose, W, H, work_width=W)
    # valley floor 4 km away, hidden by the ridge
    ring = np.array([[-150, 3900], [150, 3900], [150, 4200], [-150, 4200]], float)
    valley = Margins([Glacier("V", 2015, (ring,))], 2015)
    assert (
        draw_outline(
            sc, terrain, 0.0, 0.0, pano.cam_z, pose, valley, tmp_path / "v.png"
        )
        == 0
    )
    assert np.asarray(Image.open(tmp_path / "v.png"))[..., 3].max() == 0
    # points beyond the ridge projecting onto its crest row (sky right above): the sky pixels
    # must not count as "infinitely far" terrain in the 3×3 max
    col = np.arange(20, W - 20, 10)
    top = np.argmax(sc.hit[:, col], axis=0)
    assert (top > 0).all() and (~sc.hit[top - 1, col]).all()
    az, el = pixel_to_dir(col.astype(float), top.astype(float), W, H, pose)
    d = sc.depth[top, col] * 1.8
    a = np.radians(az)
    px, py = np.sin(a) * d, np.cos(a) * d
    pz = pano.cam_z + d * np.tan(np.radians(el)) + curvature_drop(d)
    _, _, ok = visible(sc, 0.0, 0.0, pano.cam_z, pose, px, py, pz)
    assert not ok.any()
    # the near face of the ridge stays visible
    face = np.array([[-150, 1950], [150, 1950], [150, 2050], [-150, 2050]], float)
    fz = terrain.height(face[:, 0], face[:, 1])
    _, _, ok = visible(sc, 0.0, 0.0, pano.cam_z, pose, face[:, 0], face[:, 1], fz)
    assert ok.all()


def test_outline_png(world, tmp_path):
    terrain, pano = world
    sc = render_scene(terrain, 0.0, 0.0, pano, POSE, W, H, work_width=W)
    vv, uu = np.nonzero(sc.hit & (sc.depth > 500) & (sc.depth < 3000))
    from thennow.camera import pixel_to_dir

    az, el = pixel_to_dir(np.array([float(uu[len(uu) // 2])]), np.array([float(vv[len(vv) // 2])]),
                          W, H, POSE)  # fmt: skip
    d = sc.depth[vv[len(vv) // 2], uu[len(uu) // 2]]
    cx, cy = np.sin(np.radians(az[0])) * d, np.cos(np.radians(az[0])) * d
    sq = np.array(
        [[cx - 60, cy - 60], [cx + 60, cy - 60], [cx + 60, cy + 60], [cx - 60, cy + 60]]
    )
    behind = sq - 2 * np.array([cx, cy])  # opposite direction: behind the camera
    seen = Margins([Glacier("A", 2015, (sq,))], 2015)
    n = draw_outline(sc, terrain, 0.0, 0.0, pano.cam_z, POSE, seen, tmp_path / "o.png")
    alpha = np.asarray(Image.open(tmp_path / "o.png"))[..., 3]
    assert n >= 2 and alpha.max() == 255
    hidden = Margins([Glacier("B", 2015, (behind,))], 2015)
    assert (
        draw_outline(
            sc, terrain, 0.0, 0.0, pano.cam_z, POSE, hidden, tmp_path / "h.png"
        )
        == 0
    )
    assert np.asarray(Image.open(tmp_path / "h.png"))[..., 3].max() == 0


def test_gallery_render_golden():
    items = [json.loads(f.read_text()) for f in sorted(GALLERY.glob("*.json"))]
    assert len(items) == 6
    for doc in items:
        r = doc.get("render")
        assert r is not None, f"{doc['id']}: no render"
        assert (GALLERY / r["file"]).is_file() and (
            GALLERY / r["outline_file"]
        ).is_file()
        with Image.open(GALLERY / r["file"]) as im:
            assert im.size == (doc["width"], doc["height"]) == (r["width"], r["height"])
        al, im = r["alignment"], r["imagery"]
        assert al["method"] == "global_masked" and 0.5 <= al["coverage"] <= 1, doc["id"]
        assert im["source"] == "NAIP" and im["year"] == 2021 and im["coverage"] > 0.9, (
            doc["id"]
        )
        if doc["pose"]["status"] == "auto":
            # global masked IoU of the six auto poses is 0.92–0.995 since skyline_mask drops
            # steep-ramp caption bands (shepard 0.897 → 0.98: its burned-in title had been scored;
            # jackson 0.990 → 0.995; chaney 0.995 now also without its manual
            # skyline_invalid_ranges). The floor stays 0.85 (not tuned up): the gain comes from
            # masking detector errors, not from better poses
            assert al["sky_iou"] >= SKY_IOU_GOLDEN, doc["id"]
