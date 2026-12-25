"""scripts/evaluate.py helpers that need no DEM: --guard checkpoint resume and the calibration
summary (guard-less rows, `inf` threshold)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "evaluate.py"


@pytest.fixture(scope="module")
def ev() -> ModuleType:
    spec = importlib.util.spec_from_file_location("tn_evaluate_script", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


META = {"n_mc": 200, "seed": 1, "jitter_m": 100.0, "threshold": 0.4376}


def _lines(p: Path) -> list[Any]:
    return [json.loads(x) for x in p.read_text().splitlines()]


def test_resume_drops_torn_line_and_rewrites(ev: ModuleType, tmp_path: Path) -> None:
    p = tmp_path / "guard_partial.jsonl"
    good = [{"key": f"k{i}", "run": {"id": f"p{i}"}} for i in range(2)]
    torn = '{"key": "k2", "run": {"id"'  # killed mid-write: no trailing newline
    p.write_text("\n".join([json.dumps({"meta": META}), *map(json.dumps, good), torn]))
    done = ev.load_guard_partial(p, META)
    assert done == {"k0": {"id": "p0"}, "k1": {"id": "p1"}}
    assert p.read_text().endswith("\n")  # the next append starts on its own line
    assert _lines(p) == [{"meta": META}, *good]
    with p.open("a") as fp:
        fp.write(json.dumps({"key": "k2", "run": {"id": "p2"}}) + "\n")
    assert set(ev.load_guard_partial(p, META)) == {"k0", "k1", "k2"}


def test_resume_skips_malformed_records(ev: ModuleType, tmp_path: Path) -> None:
    p = tmp_path / "guard_partial.jsonl"
    rows = [{"meta": META}, {"key": "a", "run": {"id": "x"}}, {"run": {"id": "y"}},
            {"key": "b", "run": None}, ["not", "a", "dict"], {"key": "c", "run": {"id": "z"}}]  # fmt: skip
    p.write_text("\n".join(map(json.dumps, rows)) + "\n")
    assert ev.load_guard_partial(p, META) == {"a": {"id": "x"}, "c": {"id": "z"}}


@pytest.mark.parametrize(
    "head", [None, {"meta": META | {"n_mc": 50}}, {"meta": META | {"seed": 2}}]
)
def test_resume_ignores_checkpoint_of_other_settings(
    ev: ModuleType, tmp_path: Path, head: dict[str, Any] | None
) -> None:
    p = tmp_path / "guard_partial.jsonl"
    rows = ([head] if head else []) + [{"key": "a", "run": {"id": "x"}}]
    p.write_text("\n".join(map(json.dumps, rows)) + "\n")
    assert ev.load_guard_partial(p, META) == {}
    assert _lines(p) == [{"meta": META}]


def test_resume_without_checkpoint(ev: ModuleType, tmp_path: Path) -> None:
    p = tmp_path / "eval" / "guard_partial.jsonl"
    assert ev.load_guard_partial(p, META) == {}
    assert _lines(p) == [{"meta": META}]


def _res(photos: list[tuple[str, float, float]], guarded: set[str]) -> dict[str, Any]:
    pose = [{"id": i, "conf": c, "err_deg": e} for i, c, e in photos]
    pz = {"yaw": 10.0, "pitch": 0.0, "roll": 0.0, "fov": 40.0}
    runs = [{"id": i, "kind": "gt", "centre": {"status": "auto", "pose": pz},
             "jitters": [{"bearing": b, "status": "auto", "conf": 0.6, "pose": pz}
                         for b in (0.0, 90.0, 180.0, 270.0)],
             "parallax_deg": 0.5} for i in sorted(guarded)]  # fmt: skip
    return {"pose": {"photos": pose}, "guard": {"runs": runs},
            "meta": {"threshold": 0.4376}, "gallery": {"items": []}}  # fmt: skip


def test_calibration_leaves_out_unguarded_photos(ev: ModuleType) -> None:
    photos = [(f"p{i}", 0.3 + 0.05 * i, 0.3 if i % 3 else 5.0) for i in range(9)]
    res = _res(photos, {p[0] for p in photos[:-1]})
    c = ev.summarize_calibration(res, {})
    assert c["n"] == 8 and c["missing_guard"] == ["p8"]
    text = json.dumps(c, allow_nan=False)  # no inf/NaN anywhere (inf threshold → null)
    assert "Infinity" not in text
    assert "Left out (no guard run): p8" in ev._calibration_table(c)


def test_calibration_without_guard_runs_fails_clearly(ev: ModuleType) -> None:
    c = ev.summarize_calibration(_res([("p0", 0.5, 0.2)], set()), {})
    assert c["n"] == 0 and "no GT photo has a guard run" in c["error"]
    assert ev._calibration_table(c).startswith("Not computed")


def test_calibration_sensitivity_drops_uncertain_gt(ev: ModuleType) -> None:
    unc = sorted(ev.GT_UNCERTAIN)
    photos = [(f"p{i}", 0.3 + 0.05 * i, 0.3 if i % 3 else 5.0) for i in range(8)]
    photos += [(u, 0.9, 5.0) for u in unc]
    res = _res(photos, {p[0] for p in photos})
    s = ev.calibration_sensitivity(res, {})
    assert s["excluded"] == unc and s["without_uncertain"]["n"] == 8
    assert len(res["pose"]["photos"]) == 12  # the full result is not modified
    table = ev._sensitivity_table(ev.summarize_calibration(res, {}), s)
    assert "Precision n = 12" in table and "Precision n = 8" in table


def test_threshold_inf_becomes_null(ev: ModuleType) -> None:
    assert ev._thr(float("inf")) is None
    assert ev._thr(0.43761) == 0.4376
