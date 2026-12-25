"""Repeatable accuracy evaluation of the Then & Now pipeline → data/eval/results.json + tables in
docs/evaluation.md (between `<!-- eval:<name>:begin/end -->` markers; the prose is hand-written).

    cd pipeline && uv run python ../scripts/evaluate.py [--quick] [--source ../../then-and-now-spike]

What is measured (methodology and caveats: docs/evaluation.md):
1. Automatic pose with the station known (pin/metadata) on the photos with agent-visual ground
   truth (GCPs) from the spike: 14 USGS repeat photos + 12 Wikimedia Commons photos (frozen test
   set). Median GCP angular error, top-k oracle, coverage/precision at the frozen threshold, AUROC
   of the confidence; simulated 1-click and 2–3-click fallback (leave-one-out) and the hybrid flow.
2. Pin sensitivity: the station is moved 100/250/500 m in seeded directions, the pose is
   re-estimated and scored against the GCP directions from the true station.
3. Gallery (6 items): pose reproducibility, sky IoU + coverage, retreat (Monte Carlo) with seed
   stability, internal consistency against the USGS 1966/2015 outlines, retreat under pin offsets.
4. CPU runtime per stage.

Deterministic: fixed seeds; the panorama disk cache (data/cache) only changes the runtime.
Locate (VLM) and the ice-front VLM need NEBIUS_API_KEY and are reported as pending.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
import platform
import statistics
import sys
import tempfile
import time
import uuid
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from thennow.camera import Pose
from thennow.clicks import (
    Click,
    fit_clicks,
    inlier_frac,
    pose_multi_click,
    pose_one_click,
)
from thennow.evaluation import (
    Gcp,
    OperatingPoint,
    accepts,
    auroc,
    clopper_pearson,
    front_consistency,
    gcp_errors,
    pin_offsets,
    select_operating_point,
    selective_precision,
    wilson,
)
from thennow.geo import direction_to_point, ll_to_utm, utm_to_ll
from thennow.match import _columns, estimate_pose_topk
from thennow.pose import MAX_SKY_POINTS, TOP_K, PoseEngine, PoseError, load_threshold
from thennow.render import CAM_HEIGHT_M, render_panorama
from thennow.retreat import RetreatConfig
from thennow.scene import sky_iou
from thennow.skyline import detect_skyline

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
GALLERY = DATA / "gallery"
ANNOTATIONS = DATA / "annotations"
GT_EXTRA = DATA / "gt"  # read only (owned by the GT annotation work)
OUT_JSON = DATA / "eval" / "results.json"
OUT_QUICK = DATA / "eval" / "results_quick.json"  # --quick: smoke run, report untouched
REPORT = ROOT / "docs" / "evaluation.md"

SEED = 20261225
G1_DEG = 1.0  # pose counted correct when the median GCP error is ≤ 1° (spike gate G1)
GROSS_DEG = 10.0  # wrong candidate / wrong peak rather than an imprecise fit
TARGET_PRECISION = (
    0.90  # precision target used to freeze threshold.json ("proksi presisi 90%")
)
RADII_M = (100.0, 250.0, 500.0)
MC_SEEDS = (0, 1, 2, 3, 4)
QUICK_PHOTOS = 6

_engine: PoseEngine | None = None


def engine() -> PoseEngine:
    global _engine
    if _engine is None:
        _engine = PoseEngine(DATA)
    return _engine


def _r(x: float | None, nd: int = 3) -> float | None:
    return None if x is None or not np.isfinite(x) else round(float(x), nd)


def _pose_d(p: Pose) -> dict[str, float | None]:
    return {
        "yaw": _r(p.yaw),
        "pitch": _r(p.pitch),
        "roll": _r(p.roll),
        "fov": _r(p.fov),
    }


# ------------------------------------------------------------------------------ pose core


def _auto(img: np.ndarray, x: float, y: float) -> dict[str, Any]:
    """Product auto pose at UTM station (x, y): same steps as PoseEngine.pose_auto, timed."""
    eng = engine()
    lat, lon = (float(t) for t in utm_to_ll(x, y))
    t0 = time.perf_counter()
    xs, ys, pano = eng.station(lat, lon)
    t_pano = time.perf_counter() - t0
    h, w = img.shape[:2]
    t0 = time.perf_counter()
    sky = detect_skyline(img)
    t_sky = time.perf_counter() - t0
    t0 = time.perf_counter()
    hyps = estimate_pose_topk(sky.rows, sky.valid, w, h, pano, k=TOP_K)
    t_topk = time.perf_counter() - t0
    conf = inlier_frac(hyps[0].pose, sky.rows, sky.valid, w, h, pano)
    return {"xs": xs, "ys": ys, "pano": pano, "sky": sky, "hyps": hyps, "conf": conf,
            "w": w, "h": h, "t": {"pano_or_cache_s": t_pano, "skyline_s": t_sky,
                                  "topk_s": t_topk}}  # fmt: skip


def _targets(
    entry: dict[str, Any], cam: tuple[float, float, float]
) -> list[tuple[float, float]]:
    out = []
    for p in entry["peaks"]:
        px, py = (float(t) for t in ll_to_utm(p["lat"], p["lon"]))
        out.append(direction_to_point(cam, (px, py, float(p["z"]))))
    return [(float(a), float(e)) for a, e in out]


def _gcps(entry: dict[str, Any], tg: list[tuple[float, float]], w: int) -> list[Gcp]:
    sx = w / entry.get("width", w)  # photos may be resized after annotation
    return [Gcp(p["u"] * sx, p["v"] * sx, a, e) for p, (a, e) in zip(entry["peaks"], tg, strict=True)]  # fmt: skip


def _true_cam(x: float, y: float) -> tuple[float, float, float]:
    z = float(engine().sampler.height(np.array([x]), np.array([y]))[0])
    return x, y, z + CAM_HEIGHT_M


def _err(pose: Pose, gcps: list[Gcp], idx: list[int], w: int, h: int) -> float:
    return float(np.median(gcp_errors(pose, [gcps[i] for i in idx], w, h)))


# ------------------------------------------------------------------------------ tasks


def task_pose(job: dict[str, Any]) -> dict[str, Any]:
    """Auto pose + simulated clicks (leave-one-out) for one GT photo at its true station."""
    entry, row = job["entry"], job["row"]
    img = np.asarray(Image.open(job["file"]).convert("RGB"))
    x, y = (
        float(t)
        for t in ll_to_utm(float(row["station_lat"]), float(row["station_lon"]))
    )
    a = _auto(img, x, y)
    w, h, pano, sky = a["w"], a["h"], a["pano"], a["sky"]
    gt = _gcps(entry, _targets(entry, _true_cam(x, y)), w)
    # click targets as the product computes them: from the snapped station
    ck = _gcps(entry, _targets(entry, (a["xs"], a["ys"], pano.cam_z)), w)
    n = len(gt)
    allp = list(range(n))
    hyps = [m.pose for m in a["hyps"]]
    errs_k = [_err(p, gt, allp, w, h) for p in hyps]
    u, v = _columns(sky.rows, sky.valid, MAX_SKY_POINTS)
    al = sky_iou(pano, hyps[0], w, h, np.stack([u, v], axis=1))
    rec: dict[str, Any] = {
        "id": job["id"], "set": job["set"], "pair": job.get("pair", job["id"]),
        "era": row.get("era", ""), "n_gcp": n,
        "width": w, "height": h, "conf": _r(a["conf"], 4),
        "status": "auto" if a["conf"] >= load_threshold() else "needs_click",
        "pose": _pose_d(hyps[0]), "err_deg": _r(errs_k[0]),
        "err_topk_deg": [_r(e) for e in errs_k],
        "sky_iou": _r(al.sky_iou), "sky_coverage": _r(al.coverage),
        "t": {k: _r(t, 2) for k, t in a["t"].items()},
    }  # fmt: skip
    t0 = time.perf_counter()
    one = []
    for i in range(n):
        held = [j for j in allp if j != i]
        cl = Click(ck[i].u, ck[i].v, ck[i].az, ck[i].el)
        p, _ = pose_one_click(hyps, cl, sky.rows, sky.valid, w, h, pano)
        one.append({"click": [i], "err_deg": _r(_err(p, gt, held, w, h)),
                    "conf": _r(inlier_frac(p, sky.rows, sky.valid, w, h, pano), 4)})  # fmt: skip
    rec["t"]["one_click_s"] = _r((time.perf_counter() - t0) / n, 2)
    k = min(3, n - 1)
    multi = []
    for combo in itertools.combinations(allp, k):
        held = [j for j in allp if j not in combo]
        cls = [Click(ck[i].u, ck[i].v, ck[i].az, ck[i].el) for i in combo]
        p, _ = pose_multi_click(cls, sky.rows, sky.valid, w, h, pano)
        multi.append({"click": list(combo), "err_deg": _r(_err(p, gt, held, w, h))})
    rec["one"], rec["multi"], rec["multi_k"] = one, multi, k
    return rec


GT_SKY_IOU_MIN = (
    0.85  # GT sanity gate: sky IoU of the render at the GT pose (scripts/gt_solve.py)
)


def task_gt_sky(job: dict[str, Any]) -> dict[str, Any]:
    """Sky IoU of the DEM render at the *GT* pose (pinhole fit through all GCPs, from the
    station the product snaps to) against the detected photo skyline. A GT whose points are
    hidden behind a nearer ridge (wrong peak identification) fits its GCPs well but its render
    does not overlap the photo sky → low IoU."""
    entry, row = job["entry"], job["row"]
    out: dict[str, Any] = {
        "id": job["id"],
        "set": job.get("set"),
        "n_gcp": len(entry["peaks"]),
    }
    try:
        img = np.asarray(Image.open(job["file"]).convert("RGB"))
        lat, lon = float(row["station_lat"]), float(row["station_lon"])
        xs, ys, pano = engine().station(lat, lon)
        h, w = img.shape[:2]
        tg = _gcps(entry, _targets(entry, (xs, ys, pano.cam_z)), w)
        pose = fit_clicks([Click(g.u, g.v, g.az, g.el) for g in tg], w, h)
        sky = detect_skyline(img)
        u, v = _columns(sky.rows, sky.valid, MAX_SKY_POINTS)
        al = sky_iou(pano, pose, w, h, np.stack([u, v], axis=1))
    except (PoseError, ValueError, OSError) as e:
        return out | {"error": f"{type(e).__name__}: {e}"}
    return out | {"pose": _pose_d(pose), "sky_iou": _r(al.sky_iou),
                  "sky_coverage": _r(al.coverage),
                  "ok": al.sky_iou is not None and al.sky_iou >= GT_SKY_IOU_MIN}  # fmt: skip


def gt_sky_iou_file(path: Path, source: Path) -> dict[str, Any]:
    """task_gt_sky for one data/gt-style document (used by scripts/gt_solve.py finalize)."""
    doc = json.loads(path.read_text())
    row = {"station_lat": doc["station_lat"], "station_lon": doc["station_lon"]}
    return task_gt_sky({"id": doc.get("id", path.stem), "entry": doc, "row": row,
                        "file": str(source / doc["image_file"])})  # fmt: skip


def task_sens(job: dict[str, Any]) -> dict[str, Any]:
    """Auto pose with the pin moved by (dx, dy); scored against the true-station GCPs."""
    entry, row = job["entry"], job["row"]
    img = np.asarray(Image.open(job["file"]).convert("RGB"))
    x, y = (
        float(t)
        for t in ll_to_utm(float(row["station_lat"]), float(row["station_lon"]))
    )
    out = {"id": job["id"], "radius_m": job["radius"], "bearing": _r(job["bearing"], 1)}
    try:
        a = _auto(img, x + job["dx"], y + job["dy"])
    except (PoseError, ValueError) as e:
        return out | {"error": str(e)}
    gt = _gcps(entry, _targets(entry, _true_cam(x, y)), a["w"])
    err = _err(a["hyps"][0].pose, gt, list(range(len(gt))), a["w"], a["h"])
    return out | {"err_deg": _r(err), "conf": _r(a["conf"], 4),
                  "status": "auto" if a["conf"] >= load_threshold() else "needs_click",
                  "parallax_floor_deg": _r(parallax_floor(entry, row, job["dx"], job["dy"]))}  # fmt: skip


def parallax_floor(
    entry: dict[str, Any], row: dict[str, str], dx: float, dy: float
) -> float:
    """Median angle (°) between the GCP directions seen from the true and the moved station: no
    rotation-only pose estimated at the moved pin can score below this against the true view."""
    x, y = (
        float(t)
        for t in ll_to_utm(float(row["station_lat"]), float(row["station_lon"]))
    )
    t0, t1 = (
        _targets(entry, _true_cam(x, y)),
        _targets(entry, _true_cam(x + dx, y + dy)),
    )
    a0, e0 = np.array(t0).T
    a1, e1 = np.array(t1).T
    from thennow.camera import angle_between

    return float(np.median(angle_between(a0, e0, a1, e1)))


def _doc_pose(doc: dict[str, Any]) -> Pose:
    p = doc["pose"]["pose"]
    return Pose(p["yaw"], p["pitch"], p["roll"], p["fov_deg"])


def _gallery_doc(gid: str) -> tuple[dict[str, Any], dict[str, Any] | None]:
    doc = json.loads((GALLERY / f"{gid}.json").read_text())
    f = ANNOTATIONS / f"{gid}.json"
    ann = json.loads(f.read_text()) if f.exists() else None
    if ann:  # same filtering as build_gallery.apply_skyline_invalid (idempotent)
        ranges = ann.get("skyline_invalid_ranges") or []
        doc["pose"]["skyline_px"] = [[u, v] for u, v in doc["pose"]["skyline_px"]
                                     if not any(a <= u <= b for a, b in ranges)]  # fmt: skip
    return doc, ann


def _retreat(doc: dict[str, Any], ann: dict[str, Any], pose: Pose, status: str,
             lat: float, lon: float, cfg: RetreatConfig) -> dict[str, Any]:  # fmt: skip
    return engine().retreat(lat, lon, pose, doc["width"], doc["height"],
                            np.array(ann["ice_front_px"], float),
                            np.array(doc["pose"]["skyline_px"], float), status=status,
                            glacier=doc["glacier"], cfg=cfg)  # fmt: skip


def _retreat_summary(r: dict[str, Any]) -> dict[str, Any]:
    keys = ("status", "direction", "retreat_m", "minus_m", "plus_m", "terminus_point_m", "p90_m",
            "margin_geometry", "flow_alignment", "front_flow_angle_deg", "valid_fraction",
            "reason", "warnings", "reference_glacier")  # fmt: skip
    out = {k: r.get(k) for k in keys}
    out["mc"] = r.get("mc")
    return out


def task_gallery(job: dict[str, Any]) -> dict[str, Any]:
    gid, n_mc, seeds = job["id"], job["n_mc"], job["seeds"]
    doc, ann = _gallery_doc(gid)
    eng = engine()
    st = doc["station"]
    img = np.asarray(Image.open(GALLERY / doc["then_file"]).convert("RGB"))
    x, y = (float(t) for t in ll_to_utm(st["lat"], st["lon"]))
    stored = _doc_pose(doc)
    a = _auto(img, x, y)
    rerun = a["hyps"][0].pose
    xs, ys, pano = eng.station(st["lat"], st["lon"])
    t0 = time.perf_counter()
    render_panorama(eng.sampler, xs, ys)  # timing only (the cached panorama is used)
    t_render_pano = time.perf_counter() - t0
    sky = np.array(doc["pose"]["skyline_px"], float)
    al = sky_iou(pano, stored, doc["width"], doc["height"], sky)
    rec: dict[str, Any] = {
        "id": gid, "glacier": doc["glacier"], "years": [doc["year_then"], doc["year_now"]],
        "status": doc["pose"]["status"], "conf": doc["pose"]["confidence"],
        "pose": _pose_d(stored),
        "rerun": {"conf": _r(a["conf"], 4), "pose": _pose_d(rerun),
                  "d_yaw": _r(abs((rerun.yaw - stored.yaw + 180) % 360 - 180)),
                  "d_pitch": _r(abs(rerun.pitch - stored.pitch)),
                  "d_fov": _r(abs(rerun.fov - stored.fov))},
        "sky_iou": _r(al.sky_iou), "sky_coverage": _r(al.coverage),
        "sky_iou_stored": (doc.get("render") or {}).get("alignment", {}).get("sky_iou"),
        "t": {k: _r(t, 2) for k, t in a["t"].items()} | {"render_pano_s": _r(t_render_pano, 2)},
        "retreat": None,
    }  # fmt: skip
    with tempfile.TemporaryDirectory(prefix="tn-eval-") as td:
        t0 = time.perf_counter()
        eng.render_now(st["lat"], st["lon"], stored, doc["width"], doc["height"], sky,
                       Path(td) / "r.jpg", Path(td) / "o.png")  # fmt: skip
        rec["t"]["render_now_s"] = _r(time.perf_counter() - t0, 2)
    if not ann or ann.get("ice_front_px") is None:
        return rec
    status = doc["pose"]["status"]
    runs = []
    for s in seeds:
        t0 = time.perf_counter()
        r = _retreat(doc, ann, stored, status, st["lat"], st["lon"],
                     RetreatConfig(n_samples=n_mc, seed=s))  # fmt: skip
        dt = time.perf_counter() - t0
        runs.append((s, r, dt))
    s0, r0, dt0 = runs[0]
    rs = _retreat_summary(r0)
    rs["seed_retreat_m"] = {str(s): r["retreat_m"] for s, r, _ in runs}
    rs["stored_retreat_m"] = (doc.get("retreat") or {}).get("retreat_m")
    rec["t"]["retreat_s"] = _r(dt0, 2)
    # internal consistency against the 1966 / 2015 outlines
    fx, fy = (np.array([float(t) for t in c]) for c in zip(
        *[ll_to_utm(p["lat"], p["lon"]) for p in r0["front_then"]], strict=True))  # fmt: skip
    ref = eng.margins(2015).named(doc["glacier"])
    old66 = eng.margins(1966)
    old = old66.named(doc["glacier"]) if old66.named(doc["glacier"]).glaciers else old66.near(
        x, y, 20000.0)  # fmt: skip
    rs["consistency"] = {
        k: _r(v, 3) for k, v in front_consistency(fx, fy, ref, old).items()
    }
    rec["retreat"] = rs
    return rec


def task_retreat_sens(job: dict[str, Any]) -> dict[str, Any]:
    """Gallery item with the pin moved: auto pose re-estimated there, then retreat (product flow)."""
    doc, ann = _gallery_doc(job["id"])
    assert ann is not None
    st = doc["station"]
    img = np.asarray(Image.open(GALLERY / doc["then_file"]).convert("RGB"))
    x, y = (float(t) for t in ll_to_utm(st["lat"], st["lon"]))
    xn, yn = x + job["dx"], y + job["dy"]
    lat, lon = (float(t) for t in utm_to_ll(xn, yn))
    out = {"id": job["id"], "radius_m": job["radius"], "bearing": _r(job["bearing"], 1)}
    try:
        a = _auto(img, xn, yn)
        pose = a["hyps"][0].pose
        status = "auto" if a["conf"] >= load_threshold() else "needs_click"
        cfg = RetreatConfig(n_samples=job["n_mc"], seed=0)
        r = _retreat(doc, ann, pose, status, lat, lon, cfg)
        forced = (
            r if status == "auto" else _retreat(doc, ann, pose, "auto", lat, lon, cfg)
        )
    except (PoseError, ValueError) as e:
        return out | {"error": str(e)}
    return out | {"pose_status": status, "conf": _r(a["conf"], 4), "status": r["status"],
                  "retreat_m": r["retreat_m"], "reason": r["reason"],
                  "retreat_if_accepted_m": forced["retreat_m"],
                  "reason_if_accepted": forced["reason"]}  # fmt: skip


def _guard_run(img: np.ndarray, x: float, y: float) -> dict[str, Any]:
    a = _auto(img, x, y)
    p = a["hyps"][0].pose
    return {"a": a, "pose": p, "rec": {
        "status": "auto" if a["conf"] >= load_threshold() else "needs_click",
        "conf": _r(a["conf"], 4), "pose": _pose_d(p)}}  # fmt: skip


def task_guard(job: dict[str, Any]) -> dict[str, Any]:
    """Pin-stability guard experiment: auto pose at a centre pin and at guard.JITTER_M N/E/S/W of
    it (product jitter, around the snapped station). `kind`: `gt` (GT photo, centre = true
    station; errors scored against the true GCPs), `gal_offset` (gallery item, centre = the
    retreat pin-offset of the sensitivity run) or `gal_station` (gallery item at its official
    station, informational: the product does not jitter official stations). Gallery runs also
    get the nominal retreat (no MC) at every pin, with the jittered pose and with the centre
    pose held fixed, plus the full product retreat at the centre."""
    from thennow import guard

    kind = job["kind"]
    out: dict[str, Any] = {"kind": kind, "id": job["id"], "radius_m": job.get("radius", 0.0),
                           "bearing": _r(job.get("bearing", 0.0), 1)}  # fmt: skip
    if kind == "gt":
        entry, row = job["entry"], job["row"]
        img = np.asarray(Image.open(job["file"]).convert("RGB"))
        x0, y0 = (float(t) for t in ll_to_utm(float(row["station_lat"]),
                                              float(row["station_lon"])))  # fmt: skip
        doc = ann = None
    else:
        doc, ann = _gallery_doc(job["id"])
        st = doc["station"]
        img = np.asarray(Image.open(GALLERY / doc["then_file"]).convert("RGB"))
        x0, y0 = (float(t) for t in ll_to_utm(st["lat"], st["lon"]))
        entry = row = None
    xc, yc = x0 + job.get("dx", 0.0), y0 + job.get("dy", 0.0)
    try:
        c = _guard_run(img, xc, yc)
    except (PoseError, ValueError) as e:
        return out | {"error": str(e)}
    a = c["a"]
    xs, ys = a["xs"], a["ys"]
    out["centre"] = c["rec"]
    out["parallax_deg"] = _r(guard.parallax_deg(a["pano"], c["pose"], a["w"], a["h"]))
    gt = (
        _gcps(entry, _targets(entry, _true_cam(x0, y0)), a["w"])
        if kind == "gt"
        else None
    )
    if gt is not None:
        out["centre"]["err_deg"] = _r(
            _err(c["pose"], gt, list(range(len(gt))), a["w"], a["h"])
        )
    front = None
    if ann is not None and ann.get("ice_front_px") is not None:
        front = np.array(ann["ice_front_px"], float)
        lat, lon = (float(t) for t in utm_to_ll(xc, yc))
        cfg = RetreatConfig(n_samples=job["n_mc"], seed=0)
        r = _retreat(doc, ann, c["pose"], c["rec"]["status"], lat, lon, cfg)
        forced = r if c["rec"]["status"] == "auto" else _retreat(doc, ann, c["pose"], "auto",
                                                                 lat, lon, cfg)  # fmt: skip
        out["centre"] |= {"retreat_status": r["status"], "retreat_m": r["retreat_m"],
                          "reason": r["reason"], "retreat_if_accepted_m": forced["retreat_m"],
                          "reason_if_accepted": forced["reason"],
                          "nominal_m": forced["nominal_m"],
                          "inside_1966_frac": forced["inside_1966_frac"]}  # fmt: skip
    jit = []
    for b, dx, dy in guard.jitter_offsets():
        jx, jy = xs + dx, ys + dy
        rec: dict[str, Any] = {"bearing": b}
        try:
            j = _guard_run(img, jx, jy)
        except (PoseError, ValueError) as e:
            jit.append(rec | {"error": str(e)})
            continue
        rec |= j["rec"]
        if gt is not None:
            rec["err_deg"] = _r(
                _err(j["pose"], gt, list(range(len(gt))), j["a"]["w"], j["a"]["h"])
            )
            rec["parallax_floor_deg"] = _r(parallax_floor(entry, row, jx - x0, jy - y0))
        if front is not None:
            jl, jo = (float(t) for t in utm_to_ll(jx, jy))
            eng = engine()
            rec["nominal_m"] = _r(
                eng.nominal_retreat(
                    jl,
                    jo,
                    j["pose"],
                    doc["width"],
                    doc["height"],
                    front,
                    doc["glacier"],
                ),
                1,
            )
            rec["nominal_fixed_pose_m"] = _r(eng.nominal_retreat(
                jl, jo, c["pose"], doc["width"], doc["height"], front, doc["glacier"]), 1)  # fmt: skip
        jit.append(rec)
    out["jitters"] = jit
    return out


def runtime_serial(gid: str, n_mc: int) -> dict[str, float]:
    """Per-stage CPU time for one gallery item in this (single) process, no other load: the
    pooled tasks run 8 at a time and their timings are inflated by contention."""
    doc, ann = _gallery_doc(gid)
    eng = engine()
    st = doc["station"]
    w, h = doc["width"], doc["height"]
    img = np.asarray(Image.open(GALLERY / doc["then_file"]).convert("RGB"))
    xs, ys, pano = eng.station(st["lat"], st["lon"])
    t: dict[str, float] = {}

    def clock(name: str, fn: Any) -> Any:
        t0 = time.perf_counter()
        out = fn()
        t[name] = round(time.perf_counter() - t0, 3)
        return out

    clock("render_pano_s", lambda: render_panorama(eng.sampler, xs, ys))
    sky = clock("skyline_s", lambda: detect_skyline(img))
    hyps = clock(
        "topk_s", lambda: estimate_pose_topk(sky.rows, sky.valid, w, h, pano, k=TOP_K)
    )
    stored = _doc_pose(doc)
    # simulated click: the DEM skyline point at the photo centre column under the stored pose
    from thennow.camera import dir_to_pixel

    az = np.arange(len(pano.el)) * pano.az_step
    u, v, front = dir_to_pixel(az, pano.el, w, h, stored)
    i = int(np.nanargmin(np.where(front, np.abs(u - w / 2), np.inf)))
    cl = Click(float(u[i]), float(v[i]), float(az[i]), float(pano.el[i]))
    clock("one_click_s", lambda: pose_one_click([m.pose for m in hyps], cl, sky.rows, sky.valid,
                                                w, h, pano))  # fmt: skip
    sk = np.array(doc["pose"]["skyline_px"], float)
    if ann and ann.get("ice_front_px") is not None:
        clock("retreat_s", lambda: _retreat(doc, ann, stored, doc["pose"]["status"], st["lat"],
                                            st["lon"], RetreatConfig(n_samples=n_mc)))  # fmt: skip
    with tempfile.TemporaryDirectory(prefix="tn-eval-") as td:
        clock("render_now_s", lambda: eng.render_now(st["lat"], st["lon"], stored, w, h, sk,
                                                     Path(td) / "r.jpg", Path(td) / "o.png"))  # fmt: skip
    return t


# ------------------------------------------------------------------------------ aggregation


def _load_gt(source: Path) -> list[dict[str, Any]]:
    jobs = []
    for set_name, man_p, gcp_p in (
        ("usgs", source / "data/manifest.csv", source / "data/gcp.json"),
        (
            "commons",
            source / "data/testset/manifest.csv",
            source / "data/testset/gcp.json",
        ),
    ):
        if not gcp_p.exists():
            raise SystemExit(f"ground truth not found: {gcp_p} (pass --source)")
        with man_p.open() as f:
            man = {r["id"]: r for r in csv.DictReader(f)}
        for pid, entry in sorted(json.loads(gcp_p.read_text()).items()):
            if pid not in man or len(entry["peaks"]) < 3:
                continue
            jobs.append({"id": pid, "set": set_name, "entry": entry, "row": man[pid],
                         "pair": man[pid].get("pair") or pid,
                         "file": str(source / man[pid]["file"])})  # fmt: skip
    # extra agent-visual GT of this repo (data/gt/<id>.json; photos stay in the spike)
    seen = {j["id"] for j in jobs}
    man_x = GT_EXTRA / "manifest.json"
    accepted = ({r["photo_id"] for r in json.loads(man_x.read_text())["photos"]
                 if r.get("status") == "accepted"} if man_x.exists() else None)  # fmt: skip
    for p in sorted(GT_EXTRA.glob("*.json")):
        doc = json.loads(p.read_text())
        if "peaks" not in doc or doc.get("id", p.stem) in seen or len(doc["peaks"]) < 3:
            continue  # manifest.json / decisions.json, duplicates, too few GCPs
        if doc.get("status") == "rejected" or (
            accepted is not None and doc.get("id", p.stem) not in accepted
        ):
            continue  # rejected after an audit (file kept for the record)
        pid = doc.get("id", p.stem)
        f = source / doc["image_file"]
        if not f.exists():
            raise SystemExit(f"photo of {p.name} not found: {f} (pass --source)")
        row = {"station_lat": doc["station_lat"], "station_lon": doc["station_lon"],
               "era": doc.get("era", ""), "pair": doc.get("pair_id") or pid}  # fmt: skip
        jobs.append({"id": pid, "set": "usgs", "entry": doc, "row": row, "pair": row["pair"],
                     "file": str(f), "gt_source": "data/gt"})  # fmt: skip
    return jobs


def _pct(k: int, n: int) -> dict[str, Any]:
    lo, hi = wilson(k, n)
    return {
        "k": k,
        "n": n,
        "p": _r(k / n if n else float("nan"), 3),
        "ci95": [_r(lo), _r(hi)],
    }


def summarize_pose(recs: list[dict[str, Any]], thr: float) -> dict[str, Any]:
    if not recs:
        return {}
    ok = [r["err_deg"] <= G1_DEG for r in recs]
    conf = [r["conf"] for r in recs]
    sel = selective_precision(conf, ok, thr)
    out: dict[str, Any] = {
        "n": len(recs),
        "top1_correct": _pct(sum(ok), len(recs)),
        "median_err_deg": _r(statistics.median(r["err_deg"] for r in recs)),
        "oracle_top3": _pct(sum(min(r["err_topk_deg"][:3]) <= G1_DEG for r in recs), len(recs)),
        "oracle_top5": _pct(sum(min(r["err_topk_deg"]) <= G1_DEG for r in recs), len(recs)),
        "auroc_conf": _r(auroc(conf, ok)),
        "coverage_auto": _pct(sel["accepted"], len(recs)),
        "precision_auto": _pct(sel["correct_accepted"], sel["accepted"]) if sel["accepted"]
        else None,
        "median_err_auto_deg": _r(statistics.median(r["err_deg"] for r in recs
                                                    if r["conf"] >= thr))
        if sel["accepted"] else None,
    }  # fmt: skip
    # simulated clicks (mean over the click choices per photo, then over photos)
    one = [np.mean([o["err_deg"] <= G1_DEG for o in r["one"]]) for r in recs]
    multi = [np.mean([m["err_deg"] <= G1_DEG for m in r["multi"]]) for r in recs]
    hyb, clicks = [], []
    for r, c in zip(recs, ok, strict=True):
        if r["conf"] >= thr:
            hyb.append(float(c))
            clicks.append(0.0)
            continue
        g, k = [], []
        for o in r["one"]:
            if o["conf"] >= thr:
                g.append(o["err_deg"] <= G1_DEG)
                k.append(1.0)
            else:
                ms = [m for m in r["multi"] if o["click"][0] in m["click"]] or r[
                    "multi"
                ]
                g.append(float(np.mean([m["err_deg"] <= G1_DEG for m in ms])))
                k.append(float(r["multi_k"]))
        hyb.append(float(np.mean(g)))
        clicks.append(float(np.mean(k)))
    out |= {"one_click_correct": _r(float(np.mean(one))),
            "multi_click_correct": _r(float(np.mean(multi))),
            "hybrid_correct": _r(float(np.mean(hyb))),
            "hybrid_mean_clicks": _r(float(np.mean(clicks)), 2),
            "recovered_by_one_click": _r(float(np.mean(
                [o for o, c in zip(one, ok, strict=True) if not c]))) if not all(ok) else None}  # fmt: skip
    return out


def summarize_sens(sens: list[dict[str, Any]], pose: list[dict[str, Any]], thr: float) -> list[dict[str, Any]]:  # fmt: skip
    base_ok = {r["id"]: r["err_deg"] <= G1_DEG for r in pose}
    base_err = {r["id"]: r["err_deg"] for r in pose}
    rows = [{"radius_m": 0.0, "n": len(pose),
             "correct": _pct(sum(base_ok.values()), len(pose)),
             "median_err_deg": _r(statistics.median(base_err.values())) if pose else None,
             "auto_share": _r(np.mean([r["conf"] >= thr for r in pose])) if pose else None,
             "correct_given_base_ok": _pct(sum(base_ok.values()), sum(base_ok.values())),
             "floor_median_deg": 0.0,
             "within_floor": _pct(sum(base_ok.values()), len(pose)),
             "auto_within_floor": _pct(sum(r["err_deg"] <= G1_DEG for r in pose if r["conf"] >= thr),
                                       sum(r["conf"] >= thr for r in pose)),
             "gross": _pct(sum(r["err_deg"] > GROSS_DEG for r in pose), len(pose))}]  # fmt: skip
    for rad in sorted({s["radius_m"] for s in sens}):
        ss = [s for s in sens if s["radius_m"] == rad and "err_deg" in s]
        if not ss:
            continue
        ok = [s["err_deg"] <= G1_DEG for s in ss]
        sub = [s for s in ss if base_ok.get(s["id"])]
        rows.append({"radius_m": rad, "n": len(ss), "correct": _pct(sum(ok), len(ss)),
                     "median_err_deg": _r(statistics.median(s["err_deg"] for s in ss)),
                     "auto_share": _r(np.mean([s["status"] == "auto" for s in ss])),
                     "auto_precision": _pct(sum(s["err_deg"] <= G1_DEG for s in ss
                                                if s["status"] == "auto"),
                                            sum(s["status"] == "auto" for s in ss)),
                     "correct_given_base_ok": _pct(sum(s["err_deg"] <= G1_DEG for s in sub),
                                                   len(sub)),
                     "errors": len([s for s in sens if s["radius_m"] == rad and "error" in s]),
                     "floor_median_deg": _r(statistics.median(s["parallax_floor_deg"] for s in ss)),
                     "within_floor": _pct(sum(_within(s) for s in ss), len(ss)),
                     "auto_within_floor": _pct(sum(_within(s) for s in ss if s["status"] == "auto"),
                                               sum(s["status"] == "auto" for s in ss)),
                     "gross": _pct(sum(s["err_deg"] > GROSS_DEG for s in ss), len(ss))})  # fmt: skip
    return rows


def _within(s: dict[str, Any]) -> bool:
    """Pose error within the unavoidable parallax of the moved pin + the 1° tolerance."""
    return s["err_deg"] <= s["parallax_floor_deg"] + G1_DEG


# ------------------------------------------------------------------------------ report


def _fmt_p(d: dict[str, Any] | None) -> str:
    if not d or not d["n"]:
        return "–"
    lo, hi = d["ci95"]
    return f"{d['p'] * 100:.0f} % ({d['k']}/{d['n']}; 95 % CI {lo * 100:.0f}–{hi * 100:.0f} %)"


def _f(x: Any, nd: int = 2, unit: str = "") -> str:
    if x is None:
        return "–"
    if isinstance(x, float):
        return f"{x:.{nd}f}{unit}"
    return f"{x}{unit}"


def _precision_note(res: dict[str, Any]) -> str:
    """Generated paragraph: auto-accept precision vs the target the threshold was frozen for."""
    prec = res["pose"]["summary"]["all"]["precision_auto"]
    if not prec["n"]:
        return "No photo was auto-accepted, so the auto-accept precision is undefined."
    auto = [p for p in res["pose"]["photos"] if p["status"] == "auto"]
    misses = sorted(
        (p for p in auto if p["err_deg"] > G1_DEG), key=lambda p: p["err_deg"]
    )
    lo, hi = prec["ci95"]
    target = f"{TARGET_PRECISION * 100:.0f} %"
    if prec["p"] >= TARGET_PRECISION:
        return (
            f"**Auto-accept precision vs target.** {_fmt_p(prec)} meets the {target} precision "
            f"target used to freeze the threshold (`pipeline/src/thennow/threshold.json`)."
        )
    gross = [p for p in misses if p["err_deg"] > GROSS_DEG]
    miss_txt = ", ".join(
        f"{p['id']} {p['err_deg']:.1f}° (confidence {p['conf']:.2f})" for p in misses
    )
    min_miss_conf = min((p["conf"] for p in misses), default=None)
    max_miss_conf = max((p["conf"] for p in misses), default=None)
    above = (
        sum(p["conf"] > max_miss_conf for p in auto if p["err_deg"] <= G1_DEG)
        if misses
        else 0
    )
    near = (
        "all near-misses below the gross-error level"
        if not gross
        else f"{len(gross)} of them gross"
    )
    ci_txt = "includes" if hi >= TARGET_PRECISION else "excludes"
    raise_txt = ""
    if misses and min_miss_conf > res["meta"]["threshold"] + 0.1:
        raise_txt = (
            "The misses do not sit just above the threshold, so raising it is not a cheap "
            f"fix: excluding every miss (threshold above {max_miss_conf:.2f}) would keep only "
            f"{above} correct accepted photo(s) out of {prec['k']}. "
        )
    return (
        f"**Auto-accept precision is below target.** The measured precision, {prec['p'] * 100:.0f} % "
        f"({prec['k']}/{prec['n']}; 95 % CI {lo * 100:.0f}–{hi * 100:.0f} %), is **below the {target} "
        f"precision target** used to choose the frozen threshold "
        f"(`pipeline/src/thennow/threshold.json`, value {res['meta']['threshold']}). The sample is "
        f"small (n = {prec['n']} accepted photos; the CI {ci_txt} {target}) and the "
        f"{len(misses)} misses are {near}: {miss_txt}. {raise_txt}Implication: "
        f"the threshold must be recalibrated on a larger ground-truth set before quoting a "
        f"\"≥ {target}\" precision. Options that do not change the algorithm: recalibrate with more "
        f"agent-visual GCP photos (and check the station/GCPs of the missed photos); report "
        f"precision at a looser tolerance alongside 1°; and keep the UI showing the overlay so the "
        f"user can reject an auto pose."
    )  # fmt: skip


def render_tables(res: dict[str, Any]) -> dict[str, str]:
    t: dict[str, str] = {}
    ps = res["pose"]["summary"]
    a = ps["all"]
    gal = res["gallery"]["items"]
    measured = [
        g for g in gal if g["retreat"] and g["retreat"]["retreat_m"] is not None
    ]
    ious = [g["sky_iou"] for g in gal if g["sky_iou"] is not None]
    sens = {s["radius_m"]: s for s in res["sensitivity"]["summary"]}
    t["headline"] = "\n".join([
        "| Metric | Value |", "|---|---|",
        f"| Automatic pose correct (median GCP error ≤ 1°), station known, n = {a['n']} | "
        f"{_fmt_p(a['top1_correct'])} |",
        f"| Share of photos the system accepts automatically (frozen threshold {res['meta']['threshold']}) | "
        f"{_fmt_p(a['coverage_auto'])} |",
        f"| Precision of the automatically accepted poses | {_fmt_p(a['precision_auto'])} |",
        f"| AUROC of the confidence score (correct vs wrong pose) | {_f(a['auroc_conf'])} |",
        f"| Hybrid flow correct (auto, else simulated clicks) / mean clicks per photo | "
        f"{a['hybrid_correct'] * 100:.0f} % / {a['hybrid_mean_clicks']:.2f} |",
        *(f"| Pin {r:.0f} m off: pose within parallax + 1° / gross error > 10° (true pin: "
          f"{sens[0.0]['within_floor']['p'] * 100:.0f} % / {sens[0.0]['gross']['p'] * 100:.0f} %) | "
          f"{sens[r]['within_floor']['p'] * 100:.0f} % / {sens[r]['gross']['p'] * 100:.0f} % "
          f"(n = {sens[r]['n']}) |"
          for r in res["meta"]["radii_m"] if r in sens and sens[r].get("within_floor")),
        f"| Gallery sky IoU (render vs photo), {len(ious)} items | "
        f"{min(ious):.3f}–{max(ious):.3f} |" if ious else "| Gallery sky IoU | – |",
        f"| Gallery retreat measured in metres | {len(measured)}/{len(gal)} items: "
        + ", ".join(f"{g['glacier']} {g['retreat']['retreat_m']} m ({g['retreat']['margin_geometry']})"
                    for g in measured) + " |",
    ])  # fmt: skip
    t["headline"] += "\n\n" + _precision_note(res)
    lines = ["| Set | n | Auto top-1 ≤ 1° | Median error | Auto-accepted (coverage) | "
             "Precision on accepted | AUROC conf | Oracle top-5 |",
             "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for name in ("all", "usgs", "commons"):
        s = ps.get(name) or {}
        if not s:
            continue
        lines.append(
            f"| {name} | {s['n']} | {_fmt_p(s['top1_correct'])} | {_f(s['median_err_deg'])}° | "
            f"{_fmt_p(s['coverage_auto'])} | {_fmt_p(s['precision_auto'])} | "
            f"{_f(s['auroc_conf'])} | {_fmt_p(s['oracle_top5'])} |"
        )
    lines += ["", "| Set | 1 click | 2–3 clicks | Hybrid (auto → 1 click → 2–3) | Mean clicks "
              "(hybrid) | Failed auto poses recovered by 1 click |",
              "|---|---|---|---|---|---|"]  # fmt: skip
    for name in ("all", "usgs", "commons"):
        s = ps.get(name) or {}
        if not s:
            continue
        rec = s["recovered_by_one_click"]
        lines.append(
            f"| {name} | {s['one_click_correct'] * 100:.0f} % | {s['multi_click_correct'] * 100:.0f} % | "
            f"{s['hybrid_correct'] * 100:.0f} % | {s['hybrid_mean_clicks']:.2f} | "
            f"{'–' if rec is None else f'{rec * 100:.0f} %'} |"
        )
    t["pose-summary"] = "\n".join(lines)

    lines = ["| Photo | Set | GCPs | Confidence | Status | Error top-1 | Best of top-5 | "
             "1-click (mean) | Sky IoU |", "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in res["pose"]["photos"]:
        one = np.mean([o["err_deg"] for o in r["one"]])
        lines.append(
            f"| {r['id']} | {r['set']} | {r['n_gcp']} | {r['conf']:.3f} | {r['status']} | "
            f"{r['err_deg']:.2f}° | {min(r['err_topk_deg']):.2f}° | {one:.2f}° | "
            f"{_f(r['sky_iou'], 3)} |"
        )
    t["pose-photos"] = "\n".join(lines)

    lines = ["| Pin error | n runs | Parallax floor (median) | Top-1 ≤ 1° | Within parallax + 1° | "
             "Gross error > 10° | Share auto | Auto poses within parallax + 1° | "
             "≤ 1° among photos correct at the true pin |",
             "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for s in res["sensitivity"]["summary"]:
        lines.append(
            f"| {s['radius_m']:.0f} m | {s['n']} | {_f(s.get('floor_median_deg'))}° | "
            f"{_fmt_p(s['correct'])} | {_fmt_p(s.get('within_floor'))} | {_fmt_p(s.get('gross'))} | "
            f"{_f(s['auto_share'] * 100 if s['auto_share'] is not None else None, 0)} % | "
            f"{_fmt_p(s.get('auto_within_floor'))} | {_fmt_p(s['correct_given_base_ok'])} |"
        )
    t["sensitivity"] = "\n".join(lines)

    lines = ["| Item | Pose | Conf | Re-run Δyaw / Δpitch | Sky IoU | Sky coverage | Retreat (MC) | "
             "Terminus pt / p90 | Geometry | MC seeds 0–4 |",
             "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for g in res["gallery"]["items"]:
        r = g["retreat"]
        if r is None:
            rt, tp, geo, seeds = "no terminus annotated", "–", "–", "–"
        elif r["retreat_m"] is None:
            rt, tp, geo = f"qualitative ({r['reason']})", "–", _f(r["margin_geometry"])
            seeds = "–"
        else:
            rt = f"{r['retreat_m']} −{r['minus_m']}/+{r['plus_m']} m"
            tp = f"{_f(r['terminus_point_m'])} / {_f(r['p90_m'])} m"
            geo = _f(r["margin_geometry"])
            vals = [v for v in r["seed_retreat_m"].values() if v is not None]
            seeds = f"{min(vals)}–{max(vals)} m" if vals else "–"
        rr = g["rerun"]
        lines.append(
            f"| {g['id']} | {g['status']} | {g['conf']:.3f} | {rr['d_yaw']:.2f}° / {rr['d_pitch']:.2f}° | "
            f"{_f(g['sky_iou'], 3)} | {_f(g['sky_coverage'], 2)} | {rt} | {tp} | {geo} | {seeds} |"
        )
    t["gallery"] = "\n".join(lines)

    lines = ["| Item | Then-front inside 1966 outline | Median distance then-front → 2015 | "
             "Median local 1966 → 2015 gap | Excess (then→2015 minus gap) | Consistent |",
             "|---|---|---|---|---|---|"]  # fmt: skip
    for g in res["gallery"]["items"]:
        r = g["retreat"]
        if r is None:
            continue
        c = r["consistency"]
        if c["d_2015_median_m"] is None:
            lines.append(f"| {g['id']} | – | – | – | – | n/a |")
            continue
        ok = c["inside_1966_frac"] <= 0.5 and c["excess_median_m"] >= 0
        lines.append(
            f"| {g['id']} | {c['inside_1966_frac'] * 100:.0f} % | {c['d_2015_median_m']:.0f} m | "
            f"{c['gap_1966_2015_median_m']:.0f} m | {c['excess_median_m']:.0f} m | "
            f"{'yes' if ok else 'no'} |"
        )
    t["consistency"] = "\n".join(lines)

    lines = ["| Item | Pin error | Runs | Pose still `auto` | Retreat reported (product flow) | "
             "Retreat if the pose were accepted: range |", "|---|---|---|---|---|---|"]  # fmt: skip
    base = {
        g["id"]: (g["retreat"] or {}).get("retreat_m") for g in res["gallery"]["items"]
    }
    for (gid, rad), ss in _group(res["gallery"]["retreat_sensitivity"]).items():
        ok = [s for s in ss if "error" not in s]
        auto = sum(s["pose_status"] == "auto" for s in ok)
        meas = [s["retreat_m"] for s in ok if s["retreat_m"] is not None]
        forced = [
            s["retreat_if_accepted_m"]
            for s in ok
            if s["retreat_if_accepted_m"] is not None
        ]
        rep = f"{len(meas)}/{len(ss)} measured" + (
            f" ({min(meas)}–{max(meas)} m)" if meas else ""
        )
        rng = (
            f"{min(forced)}–{max(forced)} m (base {base.get(gid)} m)" if forced else "–"
        )
        lines.append(
            f"| {gid} | {rad:.0f} m | {len(ss)} | {auto}/{len(ok)} | {rep} | {rng} |"
        )
    t["retreat-sensitivity"] = "\n".join(lines)

    rt = res["runtime"]
    lines = ["| Stage | Median | Max | n |", "|---|---|---|---|"]
    for k, label in (("render_pano_s", "DEM panorama render (50 km ray-march, no cache)"),
                     ("skyline_s", "Photo skyline detection"),
                     ("topk_s", "Top-5 pose search"),
                     ("one_click_s", "Pose from 1 click"),
                     ("retreat_s", "Retreat (raycast + Monte Carlo)"),
                     ("render_now_s", "Synthetic \"today\" render + outline")):  # fmt: skip
        if isinstance(rt.get(k), dict):
            lines.append(
                f"| {label} | {rt[k]['median']:.2f} s | {rt[k]['max']:.2f} s | {rt[k]['n']} |"
            )
    t["runtime"] = "\n".join(lines)
    if (res.get("guard") or {}).get("summary"):
        t["guard"] = _guard_table(res["guard"])
    if res.get("calibration"):
        t["calibration"] = _calibration_table(res["calibration"])
    if res.get("calibration") and res.get("calibration_sensitivity"):
        t["calibration-sensitivity"] = _sensitivity_table(res["calibration"],
                                                          res["calibration_sensitivity"])  # fmt: skip
    if res.get("gt_audit"):
        a = res["gt_audit"]
        rows = sorted(a["photos"], key=lambda r: (r.get("sky_iou") is not None,
                                                  r.get("sky_iou") or 0.0))  # fmt: skip
        lines = [f"Sky IoU of the DEM render at the GT pose (gate ≥ {a['min_sky_iou']}; "
                 f"{len(a['below'])} of {len(rows)} GT photos below, listed, not removed):", "",
                 "| GT photo | Set | GCPs | Sky IoU at GT pose | Coverage | ≥ gate | "
                 "Sky IoU at matcher pose | Matcher error |",
                 "|---|---|---|---|---|---|---|---|"]  # fmt: skip
        mp = {p["id"]: p for p in res["pose"]["photos"]}
        for r in rows:
            m = mp.get(r["id"], {})
            lines.append(f"| {r['id']} | {r.get('set') or '–'} | {r['n_gcp']} | "
                         f"{_f(r.get('sky_iou'), 3)} | {_f(r.get('sky_coverage'), 2)} | "
                         f"{'yes' if r.get('ok') else '**no**'} | {_f(m.get('sky_iou'), 3)} | "
                         f"{_f(m.get('err_deg'), 2, '°')} |")  # fmt: skip
        t["gt-audit"] = "\n".join(lines)
    return t


def _guard_table(g: dict[str, Any]) -> str:
    s = g["summary"]
    gt, off = s["gt"], s["gallery_offset"]
    lines = ["| GT photos (true station) | Before guard | After guard |", "|---|---|---|",
             f"| Auto-accepted (coverage), n = {gt['n']} | {gt['auto_before']} "
             f"({_f(gt['coverage_before'] * 100, 0)} %) | {gt['auto_after']} "
             f"({_f(gt['coverage_after'] * 100, 0)} %) |",
             f"| Correct among accepted (precision) | {gt['auto_correct_before']}/"
             f"{gt['auto_before']} | {gt['auto_correct_after']}/{gt['auto_after']} |",
             f"| Wrong auto poses caught | – | {', '.join(gt['caught']) or 'none'} |",
             f"| Correct auto poses downgraded (false downgrades) | – | "
             f"{', '.join(gt['false_downgrades']) or 'none'} |",
             f"| Wrong auto poses still accepted | {len(gt['caught']) + len(gt['missed'])} | "
             f"{', '.join(gt['missed']) or 'none'} |",
             "", "| Gallery pin error | Runs | Retreat measured before → after | Wrong "
             "(> 15 % off the station value) measured before → after | Correct measured kept |",
             "|---|---|---|---|---|"]  # fmt: skip
    for k, v in off.items():
        if not k.endswith("m") or not isinstance(v, dict):
            continue
        lines.append(f"| {k[:-1]} m | {v['n']} | {v['measured_before']} → {v['measured_after']} | "
                     f"{v['wrong_before']} → {v['wrong_after']} | {v['correct_kept']}/"
                     f"{v['measured_before'] - v['wrong_before']} |")  # fmt: skip
    lines += ["", "| Wrong gallery retreat (pin offset) | Retreat | Max jitter Δyaw / tolerance | "
              "After guard |", "|---|---|---|---|"]  # fmt: skip
    for x in off["targets"]:
        lines.append(f"| {x['id']} {x['radius_m']:.0f} m @ {x['bearing']:.0f}° | {x['retreat_m']} m "
                     f"| {_f(x['yaw_spread_deg'], 1)}° / {_f(x['yaw_tol_deg'], 1)}° | "
                     f"{x['retreat_after']} ({x['reason_after']}) |")  # fmt: skip
    lines += ["", "| Official gallery station (not jittered) | Retreat | After guard | "
              "Flags if it were jittered |", "|---|---|---|---|"]  # fmt: skip
    for x in s["gallery_station"]:
        rt = (
            f"{x['retreat_m']} m" if x["retreat_m"] is not None else x["retreat_before"]
        )
        after = (f"{x['retreat_after']}" + (f" ({x['reason_after']})" if x["reason_after"]
                                             else ""))  # fmt: skip
        lines.append(
            f"| {x['id']} | {rt} | {after} | "
            f"{', '.join(x['flags_if_jittered']) or 'none'} |"
        )
    return "\n".join(lines)


def _group(rows: list[dict[str, Any]]) -> dict[tuple[str, float], list[dict[str, Any]]]:
    g: dict[tuple[str, float], list[dict[str, Any]]] = {}
    for r in rows:
        g.setdefault((r["id"], r["radius_m"]), []).append(r)
    return dict(sorted(g.items()))


def write_report(tables: dict[str, str], meta: dict[str, Any]) -> None:
    if not REPORT.exists():
        raise SystemExit(
            f"{REPORT} not found (the hand-written report holds the markers)"
        )
    txt = REPORT.read_text()
    for name, body in tables.items():
        b, e = f"<!-- eval:{name}:begin -->", f"<!-- eval:{name}:end -->"
        if b not in txt or e not in txt:
            raise SystemExit(f"{REPORT}: markers for {name!r} are missing")
        pre, rest = txt.split(b, 1)
        txt = pre + b + "\n" + body + "\n" + e + rest.split(e, 1)[1]
    b, e = "<!-- eval:meta:begin -->", "<!-- eval:meta:end -->"
    if b in txt and e in txt:
        pre, rest = txt.split(b, 1)
        body = (f"Generated by `scripts/evaluate.py{' --quick' if meta['quick'] else ''}` on "
                f"{meta['date']} ({meta['machine']}, {meta['workers']} worker processes, "
                f"{meta['duration_s']:.0f} s wall clock).")  # fmt: skip
        txt = pre + b + "\n" + body + "\n" + e + rest.split(e, 1)[1]
    tmp = REPORT.with_name(f".{REPORT.name}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(txt)
    tmp.replace(REPORT)


# ------------------------------------------------------------------------------ main


def _save(res: dict[str, Any], path: Path = OUT_JSON) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float))
    tmp.replace(path)


def _prune_to_gt(res: dict[str, Any], ids: set[str]) -> list[str]:
    """Drop the recorded pose / pin-offset / guard runs of photos that left the GT (e.g. a
    data/gt photo rejected by an audit); returns the dropped ids."""
    gone = sorted({p["id"] for p in res["pose"]["photos"]} - ids)
    if gone:
        res["pose"]["photos"] = [p for p in res["pose"]["photos"] if p["id"] in ids]
        res["sensitivity"]["runs"] = [
            s for s in res["sensitivity"]["runs"] if s["id"] in ids
        ]
        if res.get("guard", {}).get("runs"):
            res["guard"]["runs"] = [r for r in res["guard"]["runs"]
                                    if r["kind"] != "gt" or r["id"] in ids]  # fmt: skip
        if res.get("gt_audit"):
            res["gt_audit"]["photos"] = [
                a for a in res["gt_audit"]["photos"] if a["id"] in ids
            ]
    return gone


def _summarize_pose_all(res: dict[str, Any], thr: float) -> None:
    photos = res["pose"]["photos"]
    res["pose"]["summary"] = {
        "all": summarize_pose(photos, thr),
        "usgs": summarize_pose([r for r in photos if r["set"] == "usgs"], thr),
        "commons": summarize_pose([r for r in photos if r["set"] == "commons"], thr),
    }


def gt_audit_only(gt: list[dict[str, Any]], workers: int, no_report: bool) -> int:
    """Sky IoU at the GT pose for every GT photo (task_gt_sky) → `gt_audit` in results.json.
    Informational: photos below GT_SKY_IOU_MIN are listed, not removed."""
    if not OUT_JSON.exists():
        raise SystemExit(f"{OUT_JSON} not found; run the full evaluation first")
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(task_gt_sky, gt))
    res = json.loads(OUT_JSON.read_text())
    res["gt_audit"] = {"date": time.strftime("%Y-%m-%d"), "min_sky_iou": GT_SKY_IOU_MIN,
                       "duration_s": round(time.time() - t0, 1), "photos": rows,
                       "below": [r["id"] for r in rows if not r.get("ok")]}  # fmt: skip
    _save(res)
    if not no_report:
        write_report(render_tables(res), res["meta"])
    print(json.dumps({k: res["gt_audit"][k] for k in ("duration_s", "below")}))
    return 0


def report_only(gt: list[dict[str, Any]], thr: float, no_report: bool) -> int:
    if not OUT_JSON.exists():
        raise SystemExit(f"{OUT_JSON} not found; run without --report-only first")
    res = json.loads(OUT_JSON.read_text())
    meta = res["meta"]
    jobs = {j["id"]: j for j in gt}
    dropped = _prune_to_gt(res, set(jobs))
    if dropped:
        print(f"report-only: dropped recorded runs of photos no longer in the GT: {dropped}",
              flush=True)  # fmt: skip
    _summarize_pose_all(res, thr)
    offs = {(r, round(b, 1)): (dx, dy)
            for r, b, dx, dy in pin_offsets(meta["seed"], meta["radii_m"], meta["offset_dirs"])}  # fmt: skip
    for s in res["sensitivity"]["runs"]:
        if "err_deg" in s and s.get("parallax_floor_deg") is None:
            dx, dy = offs[(s["radius_m"], s["bearing"])]
            j = jobs[s["id"]]
            s["parallax_floor_deg"] = _r(parallax_floor(j["entry"], j["row"], dx, dy))
    res["sensitivity"]["summary"] = summarize_sens(res["sensitivity"]["runs"],
                                                   res["pose"]["photos"], thr)  # fmt: skip
    if res.get("guard", {}).get("runs"):  # guard rules re-applied to the recorded runs
        res["guard"]["summary"] = summarize_guard(res)
    pairs = {j["id"]: j["pair"] for j in gt}
    res["calibration"] = summarize_calibration(res, pairs)
    res["calibration_sensitivity"] = calibration_sensitivity(res, pairs)
    _save(res)
    if not no_report:
        write_report(render_tables(res), meta)
    print(
        json.dumps(
            {"status": "report_only", "results": str(OUT_JSON.relative_to(ROOT))}
        )
    )
    return 0


def _guard_key(j: dict[str, Any]) -> str:
    return (
        f"{j['kind']}:{j['id']}:{j.get('radius', 0.0):.0f}:{j.get('bearing', 0.0):.1f}"
    )


def _guard_partial_meta(n_mc: int) -> dict[str, Any]:
    from thennow import guard

    return {"n_mc": n_mc, "seed": SEED, "jitter_m": guard.JITTER_M,
            "threshold": load_threshold()}  # fmt: skip


def load_guard_partial(part: Path, meta: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Resume state of `--guard` from its checkpoint (JSON lines: a `{"meta": …}` header, then
    `{"key", "run"}` per finished centre). A checkpoint written with other settings (header
    missing or different) is discarded. Unreadable lines (e.g. the torn last line of a killed
    run) are dropped and the file is rewritten from the valid lines, so that new lines are
    appended after a newline. Afterwards the file exists and starts with the current header."""
    done: dict[str, dict[str, Any]] = {}
    lines = part.read_text().splitlines() if part.exists() else []
    head: Any = None
    if lines:
        try:
            head = json.loads(lines[0]).get("meta")
        except (json.JSONDecodeError, AttributeError):
            head = None
    if head == meta:
        for line in lines[1:]:
            try:
                rec = json.loads(line)
                done[str(rec["key"])] = dict(rec["run"])
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                continue
    elif lines:
        print(
            f"guard: ignoring {part.name} (written with other settings: {head})",
            flush=True,
        )
    body = [json.dumps({"meta": meta}, default=float)]
    body += [json.dumps({"key": k, "run": r}, default=float) for k, r in done.items()]
    part.parent.mkdir(parents=True, exist_ok=True)
    tmp = part.with_name(f".{part.name}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text("\n".join(body) + "\n")
    tmp.replace(part)
    return done


def guard_only(gt: list[dict[str, Any]], workers: int, no_report: bool) -> int:
    """Pin-stability guard experiment (task_guard) → `guard` section of results.json."""
    if not OUT_JSON.exists():
        raise SystemExit(f"{OUT_JSON} not found; run the full evaluation first")
    t0 = time.time()
    res = json.loads(OUT_JSON.read_text())
    n_mc = res["meta"]["mc_samples"]
    measured = sorted({r["id"] for r in res["gallery"]["retreat_sensitivity"]})
    jobs: list[dict[str, Any]] = [j | {"kind": "gt"} for j in gt]
    jobs += [{"kind": "gal_offset", "id": gid, "radius": r, "bearing": b, "dx": dx, "dy": dy,
              "n_mc": n_mc}
             for gid in measured for r, b, dx, dy in pin_offsets(SEED + 1, RADII_M, 4)]  # fmt: skip
    jobs += [{"kind": "gal_station", "id": p.stem, "n_mc": n_mc}
             for p in sorted(GALLERY.glob("*.json"))]  # fmt: skip
    # checkpoint: one JSON line per finished centre; a re-run resumes from it (removed at the end)
    part = OUT_JSON.with_name("guard_partial.jsonl")
    done = load_guard_partial(part, _guard_partial_meta(n_mc))
    todo = [j for j in jobs if _guard_key(j) not in done]
    print(f"guard: {len(jobs)} centres × 5 pins ({len(done)} resumed), {workers} workers",
          flush=True)  # fmt: skip
    with ProcessPoolExecutor(max_workers=workers) as ex, part.open("a") as fp:
        futs = {ex.submit(task_guard, j): _guard_key(j) for j in todo}
        for fut in as_completed(futs):
            done[futs[fut]] = run = fut.result()
            fp.write(json.dumps({"key": futs[fut], "run": run}, default=float) + "\n")
            fp.flush()
            print(f"guard: {len(done)}/{len(jobs)} {futs[fut]}", flush=True)
    runs = [done[_guard_key(j)] for j in jobs]
    from thennow import guard

    res["guard"] = {
        "meta": {"date": time.strftime("%Y-%m-%d"), "jitter_m": guard.JITTER_M,
                 "bearings": list(guard.JITTER_BEARINGS), "workers": workers,
                 "duration_s": round(time.time() - t0, 1)},
        "runs": runs,
    }  # fmt: skip
    res["guard"]["summary"] = summarize_guard(res)
    _save(res)
    part.unlink(missing_ok=True)
    if not no_report:
        write_report(render_tables(res), res["meta"])
    print(json.dumps({"guard_duration_s": res["guard"]["meta"]["duration_s"],
                      "summary": res["guard"]["summary"]}, default=float))  # fmt: skip
    return 0


def _pose_from(p: dict[str, Any] | None) -> Pose | None:
    return None if p is None else Pose(p["yaw"], p["pitch"], p["roll"], p["fov"])


def _guard_verdict(r: dict[str, Any]) -> dict[str, Any]:
    """guard.assess_pose on a recorded task_guard run."""
    from thennow import guard

    c = r["centre"]
    jr = [guard.JitterRun(j["bearing"], 0.0, 0.0, j.get("status"), j.get("conf"),
                          _pose_from(j.get("pose")), j.get("error"))
          for j in r["jitters"]]  # fmt: skip
    return guard.assess_pose(
        c["status"], _pose_from(c["pose"]), jr, r["parallax_deg"] or 0.0
    )


def summarize_guard(res: dict[str, Any]) -> dict[str, Any]:
    """Apply the guard rules (thennow.guard) to the recorded runs: GT photos (pose part: caught
    wrong auto poses, false downgrades of correct ones, coverage), gallery pin-offsets (product
    flow: pose part, then retreat part on the jittered poses) and the official gallery stations
    (informational — the product does not jitter them)."""
    from thennow import guard

    verdict = _guard_verdict
    runs = [r for r in res["guard"]["runs"] if "error" not in r]
    errors = [f"{r['kind']}:{r['id']}" for r in res["guard"]["runs"] if "error" in r]
    gt = [r for r in runs if r["kind"] == "gt"]
    rows = []
    for r in gt:
        v = verdict(r)
        ok = r["centre"]["err_deg"] is not None and r["centre"]["err_deg"] <= 1.0
        rows.append({"id": r["id"], "status": r["centre"]["status"], "correct": ok,
                     "err_deg": r["centre"]["err_deg"], "after": v["status"],
                     "n_auto": v["n_auto"], "yaw_spread_deg": v["yaw_spread_deg"],
                     "yaw_tol_deg": v["yaw_tol_deg"]})  # fmt: skip
    auto_b = [x for x in rows if x["status"] == "auto"]
    auto_a = [x for x in rows if x["after"] == "auto"]

    def p(xs: list[dict[str, Any]]) -> float | None:
        return None if not xs else round(sum(x["correct"] for x in xs) / len(xs), 3)

    gt_sum = {
        "n": len(rows),
        "auto_before": len(auto_b), "auto_correct_before": sum(x["correct"] for x in auto_b),
        "auto_after": len(auto_a), "auto_correct_after": sum(x["correct"] for x in auto_a),
        "coverage_before": round(len(auto_b) / len(rows), 3) if rows else None,
        "coverage_after": round(len(auto_a) / len(rows), 3) if rows else None,
        "precision_before": p(auto_b), "precision_after": p(auto_a),
        "false_downgrades": [x["id"] for x in auto_b if x["correct"] and x["after"] != "auto"],
        "caught": [x["id"] for x in auto_b if not x["correct"] and x["after"] != "auto"],
        "missed": [x["id"] for x in auto_a if not x["correct"]],
        "photos": rows,
    }  # fmt: skip

    base = {
        g["id"]: (g["retreat"] or {}).get("retreat_m") for g in res["gallery"]["items"]
    }
    gal = []
    for r in runs:
        if r["kind"] == "gt" or "retreat_status" not in r["centre"]:
            continue
        c = r["centre"]
        v = verdict(r)
        official = r["kind"] == "gal_station"
        jm = [j.get("nominal_m") for j in r["jitters"]]
        jf = [j.get("nominal_fixed_pose_m") for j in r["jitters"]]
        measured = c["retreat_status"] == "measured"
        pose_down = (not official) and "pin_unstable" in v["guard_flags"]
        rflags = guard.retreat_flags(c["nominal_m"], [] if official else jm,
                                     c["inside_1966_frac"])  # fmt: skip
        if not measured:
            after, reason = c["retreat_status"], c["reason"]
        elif pose_down:
            after, reason = "qualitative", "pose_unconfirmed"
        elif rflags:
            after = "qualitative"
            reason = (
                "front_inside_1966"
                if "front_inside_1966" in rflags
                else "pin_sensitive"
            )
        else:
            after, reason = "measured", None
        b = base.get(r["id"])
        wrong = (measured and b is not None and c["retreat_m"] is not None
                 and abs(c["retreat_m"] - b) / b > guard.RETREAT_REL_TOL)  # fmt: skip
        gal.append({"kind": r["kind"], "id": r["id"], "radius_m": r["radius_m"],
                    "bearing": r["bearing"], "pose_status": c["status"],
                    "pose_after": v["status"] if not official else c["status"],
                    "yaw_spread_deg": v["yaw_spread_deg"], "yaw_tol_deg": v["yaw_tol_deg"],
                    "n_auto": v["n_auto"], "retreat_before": c["retreat_status"],
                    "retreat_m": c["retreat_m"], "base_m": b, "wrong": wrong,
                    "nominal_m": c["nominal_m"], "jitter_nominal_m": jm,
                    "jitter_fixed_pose_m": jf, "inside_1966_frac": c["inside_1966_frac"],
                    "retreat_after": after, "reason_after": reason,
                    "retreat_flags": rflags,
                    # what the guard would say if this pin were not an official station
                    "flags_if_jittered": guard.ordered(
                        [f for f in v["guard_flags"]]
                        + guard.retreat_flags(c["nominal_m"], jm, None)),
                    "fixed_pose_sensitive": "retreat_pin_sensitive" in guard.retreat_flags(
                        c["nominal_m"], jf, None)})  # fmt: skip
    off = [g for g in gal if g["kind"] == "gal_offset"]
    st = [g for g in gal if g["kind"] == "gal_station"]

    def cnt(xs: list[dict[str, Any]], **kw: Any) -> int:
        return sum(all(x[k] == val for k, val in kw.items()) for x in xs)

    off_sum: dict[str, Any] = {"n": len(off)}
    for rad in sorted({g["radius_m"] for g in off}):
        xs = [g for g in off if g["radius_m"] == rad]
        off_sum[f"{rad:.0f}m"] = {
            "n": len(xs),
            "measured_before": cnt(xs, retreat_before="measured"),
            "measured_after": cnt(xs, retreat_after="measured"),
            "wrong_before": cnt(xs, wrong=True),
            "wrong_after": cnt(xs, wrong=True, retreat_after="measured"),
            "correct_kept": cnt(xs, wrong=False, retreat_before="measured",
                                retreat_after="measured"),
        }  # fmt: skip
    off_sum["targets"] = [
        {k: g[k] for k in ("id", "radius_m", "bearing", "retreat_m", "pose_after",
                           "yaw_spread_deg", "yaw_tol_deg", "retreat_after", "reason_after")}
        for g in off if g["wrong"]
    ]  # fmt: skip
    st_sum = [{k: g[k] for k in ("id", "pose_status", "retreat_before", "retreat_m",
                                 "retreat_after", "reason_after", "inside_1966_frac",
                                 "flags_if_jittered")}
              for g in st]  # fmt: skip
    return {
        "errors": errors,
        "gt": gt_sum,
        "gallery_offset": off_sum,
        "gallery_offset_runs": off,
        "gallery_station": st_sum,
    }


MIN_AGREE_GRID = (0, 1, 2, 3, 4)  # 0 = no pose guard
CV_TARGET_PRECISION = TARGET_PRECISION
CV_LOWER_BOUND_GOAL = 0.80


def _cp(k: int, n: int) -> dict[str, Any]:
    """Proportion with its exact 95 % Clopper-Pearson interval."""
    if not n:  # no NaN in the JSON
        return {"k": k, "n": n, "p": None, "ci95": [None, None]}
    lo, hi = clopper_pearson(k, n)
    return {"k": k, "n": n, "p": _r(k / n), "ci95": [_r(lo), _r(hi)]}


def _thr(x: float) -> float | None:
    """Threshold for JSON: `inf` (= accept nothing) becomes null."""
    return _r(x, 4) if math.isfinite(x) else None


def summarize_calibration(res: dict[str, Any], pairs: dict[str, str]) -> dict[str, Any]:
    """Leave-one-pair-out cross-validation of the auto-accept rule (confidence threshold +
    guard min_agree) on the GT photos: for every pair (historic + modern of one repeat pair,
    or a single photo) the rule is calibrated on all other photos (select_operating_point,
    precision target CV_TARGET_PRECISION) and applied to the held-out pair. Reported
    out-of-fold: precision of the auto-accepted poses, coverage and false downgrades (correct
    top-1 poses that are not auto-accepted → an unnecessary click), each with the exact 95 %
    Clopper-Pearson interval. Also: the fixed rules (frozen threshold ± the in-sample guard)
    and the rule calibrated on all photos (proposal) with its effect on the gallery."""
    from thennow import guard

    gv = {r["id"]: _guard_verdict(r) for r in (res.get("guard") or {}).get("runs", [])
          if r.get("kind") == "gt" and "error" not in r}  # fmt: skip
    # photos without a recorded guard run have no n_agree: they must not take part in choosing
    # min_agree (an n_agree of 0 would look like an unstable pin) → left out and listed
    missing = [p["id"] for p in res["pose"]["photos"] if p["id"] not in gv]
    rows = []
    for p in res["pose"]["photos"]:
        if p["id"] not in gv:
            continue
        rows.append({"id": p["id"], "pair": p.get("pair") or pairs.get(p["id"], p["id"]),
                     "conf": p["conf"], "correct": p["err_deg"] <= G1_DEG,
                     "n_agree": gv[p["id"]]["n_agree"]})  # fmt: skip
    if not rows:
        return {"n": 0, "missing_guard": missing,
                "error": "no GT photo has a guard run (run scripts/evaluate.py --guard / --add-gt)"}  # fmt: skip
    groups = sorted({r["pair"] for r in rows})
    thr = res["meta"]["threshold"]

    def metrics(acc: list[bool], ops: list[OperatingPoint]) -> dict[str, Any]:
        ok = [r["correct"] for r in rows]
        conf_ok = [r["conf"] >= o.threshold for r, o in zip(rows, ops, strict=True)]
        n_acc = sum(acc)
        return {
            "precision": _cp(sum(a and c for a, c in zip(acc, ok, strict=True)), n_acc),
            "coverage": _cp(n_acc, len(rows)),
            "false_downgrade": _cp(sum(c and not a for a, c in zip(acc, ok, strict=True)),
                                   sum(ok)),
            # correct poses above the threshold that only the pose guard rejected
            "guard_downgrade": _cp(sum(c and f and not a for a, c, f
                                       in zip(acc, ok, conf_ok, strict=True)),
                                   sum(c and f for c, f in zip(ok, conf_ok, strict=True))),
            "accepted_wrong": [r["id"] for r, a in zip(rows, acc, strict=True)
                               if a and not r["correct"]],
            "downgraded_correct": [r["id"] for r, a in zip(rows, acc, strict=True)
                                   if r["correct"] and not a],
        }  # fmt: skip

    def fixed(op: OperatingPoint) -> dict[str, Any]:
        ops = [op] * len(rows)
        out = metrics([accepts(op, r["conf"], r["n_agree"]) for r in rows], ops)
        return out | {"threshold": _thr(op.threshold), "min_agree": op.min_agree}

    def cv(grid: tuple[int, ...]) -> dict[str, Any]:
        acc = [False] * len(rows)
        ops: list[OperatingPoint] = [OperatingPoint(math.inf, 0)] * len(rows)
        folds = []
        for g in groups:
            tr = [r for r in rows if r["pair"] != g]
            op = select_operating_point([r["conf"] for r in tr], [r["n_agree"] for r in tr],
                                        [r["correct"] for r in tr], grid,
                                        CV_TARGET_PRECISION)  # fmt: skip
            for i, r in enumerate(rows):
                if r["pair"] == g:
                    acc[i], ops[i] = accepts(op, r["conf"], r["n_agree"]), op
            folds.append({"pair": g, "threshold": _thr(op.threshold),
                          "min_agree": op.min_agree})  # fmt: skip
        ths = [f["threshold"] for f in folds if f["threshold"] is not None]
        out = metrics(acc, ops)
        return out | {"folds": folds, "threshold_range": [min(ths), max(ths)] if ths else None,
                      "min_agree_values": sorted({f["min_agree"] for f in folds})}  # fmt: skip

    # proposal = the cv_threshold_guard procedure on all photos (the product keeps its guard)
    prop = select_operating_point([r["conf"] for r in rows], [r["n_agree"] for r in rows],
                                  [r["correct"] for r in rows], (guard.MIN_AGREE_JITTERS,),
                                  CV_TARGET_PRECISION)  # fmt: skip
    gal = []
    for g in res["gallery"]["items"]:
        after = "auto" if g["conf"] >= prop.threshold else "needs_click"
        r = g["retreat"] or {}
        rt = r.get("retreat_m")
        gal.append({"id": g["id"], "conf": g["conf"], "status_now": g["status"],
                    "status_proposed": after,
                    "retreat_now": f"{rt} m" if rt is not None else (r.get("status") or "none"),
                    "retreat_proposed": ("qualitative (pose_unconfirmed) unless a click "
                                         "confirms the pose")
                    if after == "needs_click" and rt is not None else "unchanged"})  # fmt: skip
    schemes = {
        "frozen": fixed(OperatingPoint(thr, 0)),
        "frozen_guard": fixed(OperatingPoint(thr, guard.MIN_AGREE_JITTERS)),
        "cv_threshold": cv((0,)),
        "cv_threshold_guard": cv((guard.MIN_AGREE_JITTERS,)),
        "cv_joint": cv(MIN_AGREE_GRID),
    }
    return {
        "n": len(rows), "n_pairs": len(groups), "n_correct": sum(r["correct"] for r in rows),
        "missing_guard": missing,
        "target_precision": CV_TARGET_PRECISION, "lower_bound_goal": CV_LOWER_BOUND_GOAL,
        "min_agree_grid": list(MIN_AGREE_GRID), "schemes": schemes,
        "lower_bound_goal_met": {k: (s["precision"]["ci95"][0] or 0.0) >= CV_LOWER_BOUND_GOAL
                                 for k, s in schemes.items()},
        "proposal": fixed(prop) | {"note": "in-sample on all GT photos; threshold.json unchanged"},
        "gallery_proposal": gal,
    }  # fmt: skip


# GT photos whose visual audit (overlay GCP vs DEM skyline, sky IoU at the GT pose < 0.85) was
# inconclusive: the GCPs sit on the DEM skyline (≤ 0.11°), but part of the photo skyline does
# not match the DEM render. Kept in the GT (headline n = 27); the calibration is repeated
# without them as a sensitivity check.
GT_UNCERTAIN: dict[str, str] = {
    "blackfoot_and_jackson_1914_2009_historic": "stitched panorama; Jackson GCP in the sky, "
    "photo peak ~55 px to the right",
    "harrison_1913_2009_modern": "DEM right side ~70 px higher than the photo",
    "shepard_1913_2005_modern": "right peak off by ~50 px",
    "sperry_1908_2015_modern": "right side off by ~80 px (sky IoU 0.841)",
}


def calibration_sensitivity(
    res: dict[str, Any], pairs: dict[str, str]
) -> dict[str, Any]:
    """summarize_calibration again without the GT_UNCERTAIN photos (recorded runs only)."""
    present = [p["id"] for p in res["pose"]["photos"] if p["id"] in GT_UNCERTAIN]
    sub = res | {"pose": res["pose"] | {"photos": [p for p in res["pose"]["photos"]
                                                   if p["id"] not in GT_UNCERTAIN]}}  # fmt: skip
    return {"excluded": present, "reasons": {k: GT_UNCERTAIN[k] for k in present},
            "without_uncertain": summarize_calibration(sub, pairs)}  # fmt: skip


def _cp_text(d: dict[str, Any]) -> str:
    if not d["n"]:
        return "–"
    lo, hi = d["ci95"]
    return f"{d['p'] * 100:.0f} % ({d['k']}/{d['n']}; {lo * 100:.0f}–{hi * 100:.0f} %)"


CAL_NAMES = {"frozen": "Frozen threshold, no guard (fixed)",
             "frozen_guard": "Frozen threshold + pin guard ≥ 2 agree (fixed; guard chosen in-sample)",
             "cv_threshold": "Threshold calibrated per fold (no guard)",
             "cv_threshold_guard": "Threshold calibrated per fold + pin guard ≥ 2 agree",
             "cv_joint": "Threshold + guard min_agree calibrated per fold"}  # fmt: skip


def _sensitivity_table(full: dict[str, Any], sens: dict[str, Any]) -> str:
    sub = sens["without_uncertain"]
    if full.get("error") or sub.get("error"):
        return f"Not computed: {full.get('error') or sub.get('error')}."
    goal = full["lower_bound_goal"] * 100
    lines = [f"All GT: n = {full['n']} ({full['n_pairs']} pairs, {full['n_correct']} correct "
             f"top-1 poses). Without the {len(sens['excluded'])} uncertain GT photos "
             f"({', '.join(sens['excluded'])}): n = {sub['n']} ({sub['n_pairs']} pairs, "
             f"{sub['n_correct']} correct). Exact 95 % Clopper-Pearson intervals.", "",
             f"| Rule | Precision n = {full['n']} | Precision n = {sub['n']} | Lower bound ≥ "
             f"{goal:.0f} % ({full['n']} / {sub['n']}) | Coverage n = {full['n']} | Coverage "
             f"n = {sub['n']} | Wrong poses accepted (n = {sub['n']}) |",
             "|---|---|---|---|---|---|---|"]  # fmt: skip
    for k, s in full["schemes"].items():
        t = sub["schemes"][k]
        met = "/".join(
            "yes" if c["lower_bound_goal_met"][k] else "**no**" for c in (full, sub)
        )
        lines.append(f"| {CAL_NAMES[k]} | {_cp_text(s['precision'])} | "
                     f"{_cp_text(t['precision'])} | {met} | {_cp_text(s['coverage'])} | "
                     f"{_cp_text(t['coverage'])} | {', '.join(t['accepted_wrong']) or 'none'} |")  # fmt: skip
    p = sub["proposal"]
    lines += ["", f"Proposal on n = {sub['n']} (not applied): threshold {p['threshold']}, "
              f"min_agree {p['min_agree']} (in-sample precision {_cp_text(p['precision'])}, "
              f"coverage {_cp_text(p['coverage'])})."]  # fmt: skip
    return "\n".join(lines)


def _calibration_table(c: dict[str, Any]) -> str:
    def cp(d: dict[str, Any]) -> str:
        if not d["n"]:
            return "–"
        lo, hi = d["ci95"]
        return (
            f"{d['p'] * 100:.0f} % ({d['k']}/{d['n']}; {lo * 100:.0f}–{hi * 100:.0f} %)"
        )

    names = {"frozen": "Frozen threshold, no guard (fixed)",
             "frozen_guard": "Frozen threshold + pin guard ≥ 2 agree (fixed; guard chosen in-sample)",
             "cv_threshold": "Threshold calibrated per fold (no guard)",
             "cv_threshold_guard": "Threshold calibrated per fold + pin guard ≥ 2 agree",
             "cv_joint": "Threshold + guard min_agree calibrated per fold"}  # fmt: skip
    if c.get("error"):
        return f"Not computed: {c['error']}."
    miss = (f" Left out (no guard run): {', '.join(c['missing_guard'])}."
            if c["missing_guard"] else "")  # fmt: skip
    lines = [f"n = {c['n']} GT photos in {c['n_pairs']} pairs ({c['n_correct']} with a correct "
             f"top-1 pose); exact 95 % Clopper-Pearson intervals; precision target per fold "
             f"{c['target_precision'] * 100:.0f} %.{miss}", "",
             "| Rule (evaluated out-of-fold unless fixed) | Rule per fold | Precision of auto | "
             f"Lower bound ≥ {c['lower_bound_goal'] * 100:.0f} %? | Coverage (auto share) | "
             "False downgrade (correct → click) | Wrong poses accepted |",
             "|---|---|---|---|---|---|---|"]  # fmt: skip
    for k, s in c["schemes"].items():
        if "folds" in s:
            tr = s["threshold_range"]
            rule = (f"threshold {tr[0]:.3f}–{tr[1]:.3f}, min_agree "
                    f"{'/'.join(map(str, s['min_agree_values']))}") if tr else "accept nothing"  # fmt: skip
        elif s["threshold"] is None:
            rule = "accept nothing"
        else:
            rule = f"threshold {s['threshold']:.4f}, min_agree {s['min_agree']}"
        met = "yes" if c["lower_bound_goal_met"][k] else "**no**"
        lines.append(f"| {names[k]} | {rule} | {cp(s['precision'])} | {met} | "
                     f"{cp(s['coverage'])} | {cp(s['false_downgrade'])} | "
                     f"{', '.join(s['accepted_wrong']) or 'none'} |")  # fmt: skip
    p = c["proposal"]
    lines += ["", f"**Proposal (not applied; `threshold.json` unchanged):** threshold "
              f"{p['threshold']}, pin guard min_agree {p['min_agree']} — calibrated on all "
              f"{c['n']} photos (in-sample: precision {cp(p['precision'])}, coverage "
              f"{cp(p['coverage'])}). Effect on the gallery (official stations, no guard):", "",
              "| Gallery item | Confidence | Pose now → proposed | Retreat now → proposed |",
              "|---|---|---|---|"]  # fmt: skip
    for g in c["gallery_proposal"]:
        lines.append(f"| {g['id']} | {g['conf']:.3f} | {g['status_now']} → {g['status_proposed']}"
                     f" | {g['retreat_now']} → {g['retreat_proposed']} |")  # fmt: skip
    return "\n".join(lines)


def add_gt_only(gt: list[dict[str, Any]], workers: int, no_report: bool) -> int:
    """Pose, pin-sensitivity and guard runs for GT photos not yet in results.json (e.g. new
    data/gt/ photos); the recorded runs of the others are kept. Then every summary (pose,
    sensitivity, guard, calibration) is recomputed."""
    if not OUT_JSON.exists():
        raise SystemExit(f"{OUT_JSON} not found; run the full evaluation first")
    t0 = time.time()
    res = json.loads(OUT_JSON.read_text())
    meta = res["meta"]
    have = {p["id"] for p in res["pose"]["photos"]}
    new = [j for j in gt if j["id"] not in have]
    have_g = {
        r["id"] for r in (res.get("guard") or {}).get("runs", []) if r["kind"] == "gt"
    }
    g_jobs = [j | {"kind": "gt"} for j in gt if j["id"] not in have_g]
    s_jobs = [j | {"radius": r, "bearing": b, "dx": dx, "dy": dy} for j in new
              for r, b, dx, dy in pin_offsets(meta["seed"], meta["radii_m"], meta["offset_dirs"])]  # fmt: skip
    print(f"add-gt: {len(new)} new GT photos ({', '.join(j['id'] for j in new) or 'none'}), "
          f"{len(s_jobs)} pin-offset runs, {len(g_jobs)} guard centres", flush=True)  # fmt: skip
    with ProcessPoolExecutor(max_workers=workers) as ex:
        pose = list(ex.map(task_pose, new))
        sens = list(ex.map(task_sens, s_jobs))
        grd = list(ex.map(task_guard, g_jobs))
    res["pose"]["photos"] += pose
    res["sensitivity"]["runs"] += sens
    if grd:
        res.setdefault("guard", {"meta": {}, "runs": []})["runs"] += grd
    pairs = {j["id"]: j["pair"] for j in gt}
    for p in res["pose"]["photos"]:
        p.setdefault("pair", pairs.get(p["id"], p["id"]))
    thr = meta["threshold"]
    photos = res["pose"]["photos"]
    res["pose"]["summary"] = {"all": summarize_pose(photos, thr),
                              "usgs": summarize_pose([r for r in photos if r["set"] == "usgs"], thr),
                              "commons": summarize_pose([r for r in photos if r["set"] == "commons"], thr)}  # fmt: skip
    res["sensitivity"]["summary"] = summarize_sens(
        res["sensitivity"]["runs"], photos, thr
    )
    if res.get("guard", {}).get("runs"):
        res["guard"]["summary"] = summarize_guard(res)
    res["calibration"] = summarize_calibration(res, pairs)
    res["calibration_sensitivity"] = calibration_sensitivity(res, pairs)
    meta["gt_extra"] = sorted({j["id"] for j in gt if j.get("gt_source")})
    meta["add_gt"] = {"date": time.strftime("%Y-%m-%d"), "ids": [j["id"] for j in new],
                      "duration_s": round(time.time() - t0, 1)}  # fmt: skip
    _save(res)
    if not no_report:
        write_report(render_tables(res), meta)
    c = res["calibration"]
    print(json.dumps({"add_gt_duration_s": meta["add_gt"]["duration_s"], "n_gt": len(photos),
                      "new": [{k: p[k] for k in ("id", "conf", "status", "err_deg")} for p in pose],
                      "cv": {k: {m: s[m]["p"] for m in ("precision", "coverage", "false_downgrade")}
                             for k, s in c["schemes"].items()}}, default=float))  # fmt: skip
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", type=Path, default=ROOT.parent / "then-and-now-spike",
                    help="spike repository with the ground truth (data/gcp.json, data/testset)")  # fmt: skip
    ap.add_argument("--quick", action="store_true",
                    help=f"smoke run: {QUICK_PHOTOS} GT photos, 1 offset direction, 50 MC samples")  # fmt: skip
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument(
        "--no-report", action="store_true", help="do not touch docs/evaluation.md"
    )
    ap.add_argument("--report-only", action="store_true",
                    help="re-summarise the existing data/eval/results.json (back-fills derived "
                         "fields such as the parallax floor) and rewrite the report; no pose runs")  # fmt: skip
    ap.add_argument("--guard", action="store_true",
                    help="only the pin-stability guard experiment: adds/replaces the `guard` "
                         "section of data/eval/results.json (other sections untouched)")  # fmt: skip
    ap.add_argument("--add-gt", action="store_true",
                    help="only run pose / pin-offset / guard for GT photos missing from "
                         "data/eval/results.json, then recompute all summaries incl. calibration")  # fmt: skip
    ap.add_argument("--gt-audit", action="store_true",
                    help="sky IoU of the render at the GT pose for every GT photo → `gt_audit` "
                         f"(photos below {GT_SKY_IOU_MIN} are listed, not removed)")  # fmt: skip
    ap.add_argument("--gt-sky-iou", type=Path, metavar="GT_JSON",
                    help="print the GT-pose sky IoU of one data/gt-style document as JSON "
                         "(used by scripts/gt_solve.py finalize) and exit")  # fmt: skip
    args = ap.parse_args()
    t_start = time.time()
    if args.gt_sky_iou:
        print(json.dumps(gt_sky_iou_file(args.gt_sky_iou, args.source.resolve())))
        return 0
    thr = load_threshold()
    gt = _load_gt(args.source.resolve())
    if args.gt_audit:
        return gt_audit_only(gt, args.workers, args.no_report)
    if args.report_only:
        return report_only(gt, thr, args.no_report)
    if args.guard:
        return guard_only(gt, args.workers, args.no_report)
    if args.add_gt:
        return add_gt_only(gt, args.workers, args.no_report)
    if args.quick:
        gt = [j for j in gt if j["set"] == "usgs"][: QUICK_PHOTOS // 2] + [
            j for j in gt if j["set"] == "commons"][: QUICK_PHOTOS - QUICK_PHOTOS // 2]  # fmt: skip
    n_dirs, n_mc = (1, 50) if args.quick else (4, RetreatConfig().n_samples)
    seeds = MC_SEEDS[:1] if args.quick else MC_SEEDS
    gal_ids = sorted(p.stem for p in GALLERY.glob("*.json"))
    offsets = pin_offsets(SEED, RADII_M, n_dirs)
    sens_jobs = [j | {"radius": r, "bearing": b, "dx": dx, "dy": dy}
                 for j in gt for r, b, dx, dy in offsets]  # fmt: skip
    measured = []
    for gid in gal_ids:
        doc = json.loads((GALLERY / f"{gid}.json").read_text())
        if (doc.get("retreat") or {}).get("retreat_m") is not None:
            measured.append(gid)
    rsens_jobs = [{"id": gid, "radius": r, "bearing": b, "dx": dx, "dy": dy, "n_mc": n_mc}
                  for gid in measured for r, b, dx, dy in pin_offsets(SEED + 1, RADII_M, n_dirs)]  # fmt: skip
    gal_jobs = [{"id": gid, "n_mc": n_mc, "seeds": list(seeds)} for gid in gal_ids]
    print(f"evaluate: {len(gt)} GT photos, {len(sens_jobs)} pin-offset runs, {len(gal_ids)} "
          f"gallery items, {len(rsens_jobs)} retreat pin-offset runs, {args.workers} workers",
          flush=True)  # fmt: skip
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        f_pose = ex.map(task_pose, gt)
        f_gal = ex.map(task_gallery, gal_jobs)
        f_sens = ex.map(task_sens, sens_jobs)
        f_rs = ex.map(task_retreat_sens, rsens_jobs)
        pose = list(f_pose)
        print(f"  pose done ({time.time() - t_start:.0f} s)", flush=True)
        gallery = list(f_gal)
        print(f"  gallery done ({time.time() - t_start:.0f} s)", flush=True)
        sens = list(f_sens)
        print(f"  pin sensitivity done ({time.time() - t_start:.0f} s)", flush=True)
        rsens = list(f_rs)
    print(f"  retreat pin sensitivity done ({time.time() - t_start:.0f} s); serial runtime ...",
          flush=True)  # fmt: skip
    serial = [runtime_serial(gid, n_mc) for gid in gal_ids]
    duration = time.time() - t_start
    runtime: dict[str, Any] = {
        "note": "serial, one process, gallery items (photo ~1260 px wide)"
    }
    for k in (
        "render_pano_s",
        "skyline_s",
        "topk_s",
        "one_click_s",
        "retreat_s",
        "render_now_s",
    ):
        v = [t[k] for t in serial if k in t]
        if v:
            runtime[k] = {
                "median": _r(statistics.median(v), 2),
                "max": _r(max(v), 2),
                "n": len(v),
            }
    res: dict[str, Any] = {
        "meta": {"date": time.strftime("%Y-%m-%d"), "quick": args.quick, "seed": SEED,
                 "threshold": thr, "g1_deg": G1_DEG, "radii_m": list(RADII_M),
                 "offset_dirs": n_dirs, "mc_samples": n_mc, "mc_seeds": list(seeds),
                 "workers": args.workers, "duration_s": round(duration, 1),
                 "machine": f"{platform.system()} {platform.machine()}, {os.cpu_count()} CPU",
                 "ground_truth": "agent-visual GCPs from the spike (not human annotation)",
                 "pending": {"locate_vlm": "pending API key (NEBIUS_API_KEY)",
                             "ice_front_vlm": "pending API key; run scripts/eval_ice_front.py"}},
        "pose": {"summary": {"all": summarize_pose(pose, thr),
                             "usgs": summarize_pose([r for r in pose if r["set"] == "usgs"], thr),
                             "commons": summarize_pose([r for r in pose if r["set"] == "commons"], thr)},
                 "photos": pose},
        "sensitivity": {"summary": summarize_sens(sens, pose, thr), "runs": sens},
        "gallery": {"items": gallery, "retreat_sensitivity": rsens},
        "runtime": runtime,
    }  # fmt: skip
    # a smoke run never overwrites the full results or the report
    out = OUT_QUICK if args.quick else OUT_JSON
    _save(res, out)
    if not args.no_report and not args.quick:
        write_report(render_tables(res), res["meta"])
    s = res["pose"]["summary"]["all"]
    print(json.dumps({"duration_s": round(duration, 1), "n_gt": s["n"],
                      "top1_correct": s["top1_correct"]["p"],
                      "coverage_auto": s["coverage_auto"]["p"],
                      "precision_auto": (s["precision_auto"] or {}).get("p"),
                      "hybrid_correct": s["hybrid_correct"],
                      "results": str(out.relative_to(ROOT))}))  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
