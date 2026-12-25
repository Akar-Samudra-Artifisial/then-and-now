"""Evaluate the VLM ice-front suggestion against the agent annotations (data/annotations/).

Per gallery item with an annotated `ice_front_px`: ask the VLM (≤ 2 calls), then compare
- Chamfer distance of the suggested vs annotated polyline, as a share of the image diagonal;
- retreat (median, nominal pose) measured from the suggestion vs from the annotation.
An item passes with Chamfer ≤ 2 % and |Δretreat| ≤ 100 m (both measured); auto-suggest is
enabled when ≥ 60 % of the items pass. The result goes to data/eval/ice_front_gate.json
(`auto_suggest_enabled`), read by the API (`auto_suggest` in POST /ice-front).

Without NEBIUS_API_KEY the script prints `{"status": "skipped", ...}` and exits 0 without
touching the gate file.

    cd pipeline && uv run python ../scripts/eval_ice_front.py
"""

from __future__ import annotations

import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ANNOTATIONS = DATA / "annotations"
GALLERY = DATA / "gallery"
GATE_FILE = DATA / "eval" / "ice_front_gate.json"


def _write_json(path: Path, doc: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(json.dumps(doc, indent=1, ensure_ascii=False))
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _evaluate() -> dict[str, Any]:
    import numpy as np

    from thennow import icefront, vlm
    from thennow.camera import Pose
    from thennow.pose import PoseEngine

    engine = PoseEngine(DATA)
    items: list[dict[str, Any]] = []
    for f in sorted(ANNOTATIONS.glob("*.json")):
        ann = json.loads(f.read_text())
        g = GALLERY / f"{ann['id']}.json"
        if ann.get("ice_front_px") is None or not g.exists():
            continue
        doc = json.loads(g.read_text())
        w, h = doc["width"], doc["height"]
        sug = icefront.suggest_ice_front(GALLERY / doc["then_file"])
        row: dict[str, Any] = {"id": ann["id"], "status": sug["status"],
                               "vlm_calls": sug["vlm_calls"], "chamfer_frac": None,
                               "retreat_annotation_m": None, "retreat_suggestion_m": None,
                               "d_retreat_m": None}  # fmt: skip
        if sug["status"] == "ok":
            ref = np.array(ann["ice_front_px"], float)
            got = np.array(sug["points_px"], float)
            row["chamfer_frac"] = round(
                icefront.chamfer_px(ref, got) / float(np.hypot(w, h)), 4
            )
            p, st = doc["pose"], doc["station"]
            pose = Pose(*(p["pose"][k] for k in ("yaw", "pitch", "roll", "fov_deg")))
            sky = np.array(p["skyline_px"], float)

            def retreat(front: np.ndarray) -> int | None:
                r = engine.retreat(st["lat"], st["lon"], pose, w, h, front, sky,
                                   status=p["status"], glacier=doc["glacier"])  # fmt: skip
                return r["retreat_m"]

            a, b = retreat(ref), retreat(got)
            row.update(retreat_annotation_m=a, retreat_suggestion_m=b,
                       d_retreat_m=None if a is None or b is None else b - a)  # fmt: skip
        row["pass"] = icefront.item_passes(row["chamfer_frac"], row["d_retreat_m"])
        print(f"  {row['id']}: {row['status']} chamfer={row['chamfer_frac']} "
              f"Δretreat={row['d_retreat_m']} pass={row['pass']}", flush=True)  # fmt: skip
        items.append(row)
    passes = [r["pass"] for r in items]
    return {
        "status": "evaluated",
        "auto_suggest_enabled": icefront.gate_enabled(passes),
        "passed": sum(passes),
        "total": len(passes),
        "criteria": {
            "chamfer_frac_max": icefront.GATE_CHAMFER_FRAC,
            "d_retreat_m_max": icefront.GATE_DRETREAT_M,
            "pass_share_min": icefront.GATE_PASS_SHARE,
        },  # fmt: skip
        "model": vlm.model_name(),
        "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "items": items,
    }


def main() -> int:
    # checked before importing the pipeline: a run without a key needs no dependencies
    if not os.environ.get("NEBIUS_API_KEY"):
        print(json.dumps({"status": "skipped", "reason": "NEBIUS_API_KEY not set",
                          "gate_file_written": False}))  # fmt: skip
        return 0
    result = _evaluate()
    _write_json(GATE_FILE, result)
    summary = {
        k: result[k] for k in ("status", "auto_suggest_enabled", "passed", "total")
    }
    print(json.dumps({**summary, "gate_file": str(GATE_FILE.relative_to(ROOT))}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
