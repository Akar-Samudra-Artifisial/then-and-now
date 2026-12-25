"""Precompute the sample gallery: Glacier NP then/now photo pairs + pose of the "then" photo.

    cd pipeline && uv run python ../scripts/build_gallery.py --source ../../then-and-now-spike

Source: the spike manifest (USGS Repeat Photography, doi:10.5066/P9CQDA7S). Only pairs whose
photos are both marked USGS public domain in the manifest and whose historic pose was visually
checked in the spike (DEM skyline on top of the photo skyline). Output: data/gallery/<id>.json,
data/gallery/img/<id>_{then,now}.jpg, data/gallery/overlay/<id>.png.

`retreat` (glacier retreat since the photo, see thennow.retreat) comes from the ice-front
annotation in data/annotations/<id>.json; null when an item has none. Recompute only that field
on the existing JSON files (no spike source needed):

    cd pipeline && uv run python ../scripts/build_gallery.py --retreat-only

`render` (synthetic "today" view from the historic pose, see thennow.scene) is written to
data/gallery/render/<id>.jpg + <id>_outline.png (2015 glacier outline); it uses the NAIP cache
from scripts/build_ortho.py when present, otherwise neutral hillshade. Recompute only that field:

    cd pipeline && uv run python ../scripts/build_gallery.py --render-only

Every item must carry attribution (credit, rights_url, source_url); the build fails otherwise.
`rights_url` points to the archive item page (ScienceBase), which lists the item's rights.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from thennow.camera import Pose
from thennow.pose import PoseEngine

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = DATA / "gallery"
ANNOTATIONS = DATA / "annotations"

# Pairs chosen from the spike results (historic inlier ≥ frozen threshold, overlay checked).
PAIRS = (
    "chaney_1911_2005",
    "grinnell_gem_salamander_1911_2008",
    "swiftcurrent_1911_2013",
    "grinnell_1920_2008_2",
    "jackson_1941_2019",
    "shepard_1913_2005",
)
# Literal license value used by the spike manifest for USGS public-domain photos.
SPIKE_PD_LICENSE = "USGS — domain publik"
# Historic photos from non-USGS archives: rights as stated on the holding archive's record.
RIGHTS_NOTES = {
    "jackson_1941_2019": (
        "Historic photo: Marion Post Wolcott, August 1941, Library of Congress FSA/OWI "
        "Black-and-White Negatives (fsa 8c15403). Rights advisory: No known restrictions; "
        "public domain. https://www.loc.gov/item/2017807470/"
    )
}
# Historic-photo credit replacing the manifest's abbreviated one (archive credit line verbatim).
THEN_CREDIT = {
    "jackson_1941_2019": (
        "Marion Post Wolcott (1941). Library of Congress, Prints & Photographs Division, "
        "Farm Security Administration/Office of War Information Black-and-White Negatives"
    )
}


def _write_json(path: Path, doc: dict[str, Any]) -> None:
    """Atomic write (unique tmp + rename): a running API never reads a half-written item."""
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(json.dumps(doc, indent=1, ensure_ascii=False))
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _row(rows: dict[str, dict[str, str]], pid: str) -> dict[str, str]:
    r = rows.get(pid)
    if r is None:
        raise SystemExit(f"{pid}: not found in the manifest")
    if not r["license"].startswith(SPIKE_PD_LICENSE):
        raise SystemExit(
            f"{pid}: unclear license ({r['license']!r}); not allowed in the gallery"
        )
    return r


def _years(pair: str) -> tuple[int, int]:
    """Then/now years from the pair id (the manifest `date` column is not uniform)."""
    ys = [int(y) for y in re.findall(r"(?<!\d)(1[89]\d\d|20\d\d)(?!\d)", pair)]
    if len(ys) < 2:
        raise SystemExit(f"{pair}: cannot read the years from the id")
    return ys[0], ys[1]


def _credit(
    pair: str, then: dict[str, str], now: dict[str, str], years: tuple[int, int]
) -> str:
    def one(r: dict[str, str], year: int) -> str:
        src = r["source_archive"] or "USGS"
        return f"{r['photographer']} ({year}, {src})"

    then_credit = THEN_CREDIT.get(pair) or one(then, years[0])
    return (f"Then: {then_credit}; Now: {one(now, years[1])}. "
            "USGS Repeat Photography Project.")  # fmt: skip


def _require_attribution(doc: dict[str, object]) -> None:
    missing = [k for k in ("credit", "rights_url", "source_url")
               if not isinstance(doc.get(k), str) or not str(doc[k]).strip()]  # fmt: skip
    if missing:
        raise SystemExit(f"{doc['id']}: missing attribution fields {missing}")
    bad = [k for k in ("rights_url", "source_url")
           if not re.match(r"^https?://\S+$", str(doc[k]))]  # fmt: skip
    if bad:
        raise SystemExit(f"{doc['id']}: fields {bad} must be http(s) URLs")


def apply_skyline_invalid(doc: dict[str, Any]) -> None:
    """Drop photo skyline samples in the annotated column ranges (`skyline_invalid_ranges`,
    [[u0, u1], ...] in photo pixels) where the detector follows burned-in captions or frames
    instead of the terrain. Idempotent; the pose itself is not re-estimated."""
    f = ANNOTATIONS / f"{doc['id']}.json"
    if not f.exists():
        return
    ranges = json.loads(f.read_text()).get("skyline_invalid_ranges") or []
    if not ranges:
        return
    p = doc["pose"]
    p["skyline_px"] = [[u, v] for u, v in p["skyline_px"]
                       if not any(a <= u <= b for a, b in ranges)]  # fmt: skip


def retreat_for(engine: PoseEngine, doc: dict[str, Any]) -> dict[str, Any] | None:
    """Retreat of the gallery item from its annotation (data/annotations/<id>.json); None when
    there is no annotation or the photo shows no terminus (`ice_front_px: null` + `note`)."""
    f = ANNOTATIONS / f"{doc['id']}.json"
    if not f.exists():
        return None
    ann = json.loads(f.read_text())
    if ann.get("ice_front_px") is None:
        return None
    if (ann["width"], ann["height"]) != (doc["width"], doc["height"]):
        raise SystemExit(f"{doc['id']}: annotation size differs from the photo size")
    p = doc["pose"]
    pose = Pose(
        p["pose"]["yaw"], p["pose"]["pitch"], p["pose"]["roll"], p["pose"]["fov_deg"]
    )
    st = doc["station"]
    out = engine.retreat(st["lat"], st["lon"], pose, doc["width"], doc["height"],
                         np.array(ann["ice_front_px"], float), np.array(p["skyline_px"], float),
                         status=p["status"], glacier=doc["glacier"],
                         station_source="official_station")  # surveyed USGS station: no jitter  # fmt: skip
    mc = out.pop("mc", None)
    if mc is not None:
        print(f"  mc {doc['id']}: {mc}", flush=True)
    return out


def add_retreat(engine: PoseEngine, doc: dict[str, Any]) -> None:
    t0 = time.time()
    doc["retreat"] = r = retreat_for(engine, doc)
    what = "none" if r is None else f"{r['status']} {r['retreat_m']} m ({r['reason']})"
    print(f"  retreat {doc['id']}: {what} ({time.time() - t0:.2f} s)", flush=True)


def add_render(engine: PoseEngine, doc: dict[str, Any]) -> None:
    """Synthetic "today" view from the item's pose (render/<id>.jpg) + 2015 outline PNG."""
    t0 = time.time()
    p = doc["pose"]
    pose = Pose(
        p["pose"]["yaw"], p["pose"]["pitch"], p["pose"]["roll"], p["pose"]["fov_deg"]
    )
    st = doc["station"]
    rel, rel_outline = f"render/{doc['id']}.jpg", f"render/{doc['id']}_outline.png"
    out = engine.render_now(st["lat"], st["lon"], pose, doc["width"], doc["height"],
                            np.array(p["skyline_px"], float), OUT / rel,
                            OUT / rel_outline)  # fmt: skip
    doc["render"] = {"file": rel, "outline_file": rel_outline, **out}
    print(f"  render {doc['id']}: {out['imagery']['source']} sky_iou="
          f"{out['alignment']['sky_iou']} ({time.time() - t0:.2f} s)", flush=True)  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", type=Path, help="spike repository directory")
    ap.add_argument("--retreat-only", action="store_true",
                    help="only (re)compute `retreat` in the existing gallery JSON files")  # fmt: skip
    ap.add_argument("--render-only", action="store_true",
                    help="only (re)compute `render` in the existing gallery JSON files")  # fmt: skip
    args = ap.parse_args()
    if args.retreat_only or args.render_only:
        engine = PoseEngine(DATA)
        for pair in PAIRS:
            f = OUT / f"{pair}.json"
            doc = json.loads(f.read_text())
            apply_skyline_invalid(doc)
            if args.retreat_only:
                add_retreat(engine, doc)
            if args.render_only:
                add_render(engine, doc)
            _write_json(f, doc)
        return
    if args.source is None:
        ap.error("--source is required unless --retreat-only is given")
    src: Path = args.source.resolve()
    with (src / "data" / "manifest.csv").open() as f:
        rows = {r["id"]: r for r in csv.DictReader(f)}

    (OUT / "img").mkdir(parents=True, exist_ok=True)
    engine = PoseEngine(DATA)
    t_all = time.time()
    for i, pair in enumerate(PAIRS, 1):
        then, now = _row(rows, f"{pair}_historic"), _row(rows, f"{pair}_modern")
        if not then["photographer"].strip() or not now["photographer"].strip():
            raise SystemExit(f"{pair}: photographer missing in the manifest")
        years = _years(pair)
        doc: dict[str, object] = {
            "id": pair,
            "glacier": then["glacier"],
            "year_then": years[0],
            "year_now": years[1],
            "then_file": f"img/{pair}_then.jpg",
            "now_file": f"img/{pair}_now.jpg",
            "credit": _credit(pair, then, now, years),
            "rights_url": then["source_url"],
            "source_url": then["source_url"],
            "rights_note": RIGHTS_NOTES.get(pair),
            "caption": then["caption"],
        }
        _require_attribution(doc)
        for era, r in (("then", then), ("now", now)):
            shutil.copyfile(src / r["file"], OUT / "img" / f"{pair}_{era}.jpg")
        img = np.asarray(Image.open(OUT / "img" / f"{pair}_then.jpg").convert("RGB"))
        lat, lon = float(then["station_lat"]), float(then["station_lon"])
        t0 = time.time()
        pose = engine.pose_auto(pair, img, lat, lon, OUT / "overlay" / f"{pair}.png")
        doc |= {
            "station": {"lat": lat, "lon": lon},
            "width": img.shape[1],
            "height": img.shape[0],
            "pose": pose,
            "overlay_file": f"overlay/{pair}.png",
        }
        apply_skyline_invalid(doc)
        add_retreat(engine, doc)
        add_render(engine, doc)
        _write_json(OUT / f"{pair}.json", doc)
        print(f"[{i}/{len(PAIRS)}] {pair}: {pose['status']} conf={pose['confidence']} "
              f"({time.time() - t0:.1f} s)", flush=True)  # fmt: skip
    print(f"done: {len(PAIRS)} pairs in {time.time() - t_all:.0f} s", file=sys.stderr)


if __name__ == "__main__":
    main()
