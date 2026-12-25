"""Station snapping and the bounded (LRU) panorama disk cache."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from thennow.pose import STATION_GRID_M, PoseEngine, _snap, _trim_cache


def test_snap_to_station_grid() -> None:
    assert STATION_GRID_M == 50.0
    assert _snap(270_524.9) == 270_500.0 and _snap(270_525.1) == 270_550.0
    assert _snap(5_430_049.0) == 5_430_050.0


def test_trim_cache_keeps_most_recently_used(tmp_path: Path) -> None:
    for i in range(6):
        f = tmp_path / f"pano50_{i}_0.npz"
        f.write_bytes(b"x")
        os.utime(f, (1000.0 + i, 1000.0 + i))
    os.utime(tmp_path / "pano50_0_0.npz", (2000.0, 2000.0))  # oldest file, just used
    (tmp_path / "other.npz").write_bytes(b"x")  # not a panorama: untouched
    _trim_cache(tmp_path, keep=3)
    left = sorted(p.name for p in tmp_path.glob("*.npz"))
    assert left == ["other.npz", "pano50_0_0.npz", "pano50_4_0.npz", "pano50_5_0.npz"]


def test_engine_rejects_empty_cache_bound(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        PoseEngine(tmp_path, pano_cache_max=0)
