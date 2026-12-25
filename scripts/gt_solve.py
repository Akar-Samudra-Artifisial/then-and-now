"""Anotasi GT orientasi kamera (agent-visual) memakai tooling spike — tanpa menyentuh data spike.

Membungkus `label_panorama.py` / `gt_sanity.py` dari repo spike (path via env TN_SPIKE, default
../then-and-now-spike) dengan keluaran terpisah. Tidak pernah membaca keluaran matcher.

    uv run --project $TN_SPIKE python scripts/gt_solve.py show  <photo_id> [--az 75]
    uv run --project $TN_SPIKE python scripts/gt_solve.py add   <photo_id> "Nama:u,v[:conf]" ...
    uv run --project $TN_SPIKE python scripts/gt_solve.py check <photo_id>
    uv run --project $TN_SPIKE python scripts/gt_solve.py finalize   # sanity + data/gt/<id>.json

Kandidat mentah + gambar bantu: $TN_GT_WORK (default /tmp/tn-gt). Foto mentah dibaca dari spike.
`finalize` membaca `data/gt/decisions.json` ({id: {"status": "rejected", "reason": ...}}) untuk
foto yang dilewati/ditolak sebelum fit. Gerbang terima: residu ≤ 0,5°, lalu sky IoU render DEM pada
pose GT (dihitung `scripts/evaluate.py --gt-sky-iou` di environment pipeline): ≥ SKY_IOU_MIN →
diterima; di bawahnya wajib `visual_check` {"result": "pass"|"fail", "note": ...} di entri
decisions.json (inspeksi overlay) — hanya `pass` diterima, tanpa itu status needs_visual_check.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SPIKE = Path(os.environ.get("TN_SPIKE", REPO.parent / "then-and-now-spike")).resolve()
WORK = Path(os.environ.get("TN_GT_WORK", "/tmp/tn-gt"))
GT = REPO / "data" / "gt"
sys.path.insert(0, str(SPIKE / "src"))

import label_panorama as lp  # noqa: E402
import numpy as np  # noqa: E402
from dem import load_sampler  # noqa: E402
from gt_sanity import MIN_POINTS, sanity  # noqa: E402

WORK.mkdir(parents=True, exist_ok=True)
lp.GCP_PATH = WORK / "gcp_candidates.json"
lp.VIS = WORK / "vis"


SKY_IOU_MIN = 0.85  # = GT_SKY_IOU_MIN in scripts/evaluate.py
PIPELINE = REPO / "pipeline"


def gt_sky_iou(doc: dict) -> float | None:
    """Sky IoU of the DEM render at the GT pose vs the photo skyline. Computed by
    `scripts/evaluate.py --gt-sky-iou` in the pipeline environment (this script runs in the
    spike environment, which does not have `thennow`)."""
    with tempfile.NamedTemporaryFile("w", suffix=".json", dir=WORK, delete=False) as f:
        json.dump(doc, f, ensure_ascii=False)
    try:
        out = subprocess.run(
            ["uv", "run", "--project", str(PIPELINE), "python",
             str(REPO / "scripts" / "evaluate.py"), "--source", str(SPIKE),
             "--gt-sky-iou", f.name],
            cwd=PIPELINE, check=True, capture_output=True, text=True,
        )  # fmt: skip
    except subprocess.CalledProcessError as e:
        raise SystemExit(
            f"sky IoU of {doc['id']} failed: {e.stderr.strip()[-500:]}"
        ) from e
    finally:
        Path(f.name).unlink(missing_ok=True)
    res = json.loads(out.stdout.strip().splitlines()[-1])
    if "error" in res:
        print(f"{doc['id']}: sky IoU not computable ({res['error']})", file=sys.stderr)
    return res.get("sky_iou")


def _mark_rejected(pid: str, why: str, iou: float | None) -> None:
    """A previously written data/gt/<id>.json is kept for the record but marked rejected
    (scripts/evaluate.py skips it)."""
    p = GT / f"{pid}.json"
    if p.exists():
        doc = json.loads(p.read_text())
        doc |= {"status": "rejected", "rejected_reason": why}
        if iou is not None:
            doc["sky_iou_gt_pose"] = iou
        p.write_text(json.dumps(doc, indent=1, ensure_ascii=False))


VISUAL_RESULTS = ("pass", "fail")


def visual_gate(iou: float | None, check: object) -> tuple[str, str | None]:
    """Terima/tolak setelah fit lolos residu. sky IoU ≥ SKY_IOU_MIN → accepted. Di bawahnya (atau
    tidak terhitung) TIDAK ditolak otomatis — IoU juga turun bila skyline foto salah terdeteksi
    (awan, kabut, tepi salju) — tetapi wajib `visual_check` {"result": "pass"|"fail", "note": …}
    hasil inspeksi overlay GCP vs skyline DEM: pass → accepted, fail → rejected, tidak ada /
    tidak valid → needs_visual_check (belum masuk GT). Return (status, alasan)."""
    if iou is not None and iou >= SKY_IOU_MIN:
        return "accepted", None
    low = f"sky_iou pada pose GT {'n/a' if iou is None else round(iou, 3)} < {SKY_IOU_MIN}"
    ok = (isinstance(check, dict) and check.get("result") in VISUAL_RESULTS
          and isinstance(check.get("note"), str) and check["note"].strip())  # fmt: skip
    if not ok:
        return "needs_visual_check", (
            f'{low}: isi visual_check {{"result": "pass"|"fail", "note": ...}} '
            "di data/gt/decisions.json setelah memeriksa overlay"
        )
    assert isinstance(check, dict)
    if check["result"] == "fail":
        return "rejected", f"{low}; visual_check fail: {check['note']}"
    return "accepted", None


def finalize() -> None:
    cand = json.loads(lp.GCP_PATH.read_text()) if lp.GCP_PATH.exists() else {}
    decisions = json.loads((GT / "decisions.json").read_text())
    man = lp._manifest()
    s = load_sampler(SPIKE / "data" / "dem")
    summary = []
    for pid, dec in sorted(decisions.items()):
        row = man[pid]
        rec = {"photo_id": pid, "pair_id": row["pair"], "glacier": row["glacier"],
               "era": row["era"], "date": row["date"]}  # fmt: skip
        entry = cand.get(pid)
        if dec["status"] == "rejected" and not entry:
            _mark_rejected(pid, dec["reason"], None)
            rec |= {
                "status": "rejected",
                "reason": dec["reason"],
                "n_gcp_candidates": 0,
            }
            summary.append(rec)
            continue
        x, y, pano = lp._station(row, s)
        kept, notes = sanity(entry, x, y, pano.cam_z, s)
        pose, res = (None, [])
        if len(kept["peaks"]) >= MIN_POINTS:
            pose, res = lp.fit_gcp(kept, x, y, pano.cam_z, s)
        ok = (
            pose is not None
            and dec["status"] != "rejected"
            and max(res) <= lp.RESID_MAX_DEG
        )
        rec["n_gcp_candidates"] = len(entry["peaks"])
        if not ok:
            why = dec.get("reason") or "; ".join(notes) or "<3 GCP lolos"
            _mark_rejected(pid, why, None)
            rec |= {"status": "rejected", "reason": why + (" | " + "; ".join(notes) if notes else "")}  # fmt: skip
            summary.append(rec)
            continue
        gcps = [
            {**p, "sanity_resid_deg": round(float(r), 3)}
            for p, r in zip(kept["peaks"], res)
        ]
        doc = {
            "id": pid, "pair_id": row["pair"], "glacier": row["glacier"], "era": row["era"],
            "date": row["date"], "photographer": row["photographer"],
            "station_lat": float(row["station_lat"]), "station_lon": float(row["station_lon"]),
            "station_elev": round(float(pano.cam_z), 1),
            "station_source": row["coord_source"], "source_url": row["source_url"],
            "credit": f"{row['photographer']} / {row['source_archive']} (USGS, domain publik)",
            "license": row["license"], "rights_url": row["rights_url"],
            "image_file": row["file"], "width": kept["width"], "height": kept["height"],
            # kompatibel _load_gt (scripts/evaluate.py): kunci "peaks"; "gcps" = alias
            "peaks": gcps, "gcps": gcps,
            "pose_gcp": {"yaw": round(pose.yaw, 2), "pitch": round(pose.pitch, 2),
                         "roll": round(pose.roll, 2), "fov": round(pose.fov, 2)},
            "residual_deg": {"median": round(float(np.median(res)), 3),
                             "max": round(float(max(res)), 3)},
            "sanity_notes": notes, "annotator": "agent-visual", "note": dec.get("note", ""),
        }  # fmt: skip
        iou = gt_sky_iou(doc)
        doc["sky_iou_gt_pose"] = iou
        vc = dec.get("visual_check")
        status, why = visual_gate(iou, vc)
        if vc is not None:
            doc["visual_check"] = vc
        if status != "accepted":
            # the document is still written (for the visual check), but not used as GT
            doc |= {"status": status, "rejected_reason": why}
            (GT / f"{pid}.json").write_text(
                json.dumps(doc, indent=1, ensure_ascii=False)
            )
            rec |= {"status": status, "reason": why, "sky_iou_gt_pose": iou}
            print(f"{pid}: {status} — {why}", file=sys.stderr)
            summary.append(rec)
            continue
        (GT / f"{pid}.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False))
        rec |= {"status": "accepted", "n_gcp": len(gcps), "sky_iou_gt_pose": iou,
                "visual_check": (vc or {}).get("result") if isinstance(vc, dict) else None,
                "residual_median_deg": doc["residual_deg"]["median"],
                "residual_max_deg": doc["residual_deg"]["max"], "notes": notes}  # fmt: skip
        summary.append(rec)
    (GT / "manifest.json").write_text(json.dumps(
        {"set": "usgs-gnp-extra", "annotator": "agent-visual", "photos": summary},
        indent=1, ensure_ascii=False))  # fmt: skip
    acc = [r for r in summary if r["status"] == "accepted"]
    print(f"diterima {len(acc)}/{len(summary)}")
    if acc:
        meds = [r["residual_median_deg"] for r in acc]
        print(f"median residu {statistics.median(meds):.3f}°, maks {max(r['residual_max_deg'] for r in acc):.3f}°")  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("show")
    p.add_argument("id")
    p.add_argument("--az", type=float)
    p = sub.add_parser("add")
    p.add_argument("id")
    p.add_argument("spec", nargs="+")
    p.add_argument("--no-snap", action="store_true")
    p = sub.add_parser("check")
    p.add_argument("id")
    sub.add_parser("finalize")
    a = ap.parse_args()
    if a.cmd == "show":
        lp.cmd_show(a.id, a.az)
    elif a.cmd == "add":
        lp.cmd_add(a.id, a.spec, a.no_snap)
    elif a.cmd == "check":
        lp.cmd_check(a.id)
    else:
        GT.mkdir(parents=True, exist_ok=True)
        finalize()


if __name__ == "__main__":
    main()
