"""PoseEngine on real data (DEM + gallery photo); skipped when the DEM cache is missing."""

from pathlib import Path

import numpy as np
import pytest

from thennow.pose import ClickInput, PoseEngine, PoseError, load_threshold

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
PHOTO = DATA / "gallery" / "img" / "chaney_1911_2005_then.jpg"
STATION = (48.858589, -113.828848)  # chaney_1911_2005 (spike manifest)

pytestmark = pytest.mark.skipif(
    not (DATA / "dem" / "index.json").exists() or not PHOTO.exists(),
    reason="needs data/dem and the gallery (scripts/build_gallery.py)",
)


@pytest.fixture(scope="module")
def engine() -> PoseEngine:
    return PoseEngine(DATA)


@pytest.fixture(scope="module")
def img() -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(PHOTO).convert("RGB"))


def test_threshold_frozen() -> None:
    assert load_threshold() == pytest.approx(0.4376)


def test_auto_pose_confident(
    engine: PoseEngine, img: np.ndarray, tmp_path: Path
) -> None:
    ov = tmp_path / "ov.png"
    r = engine.pose_auto("chaney", img, *STATION, overlay_path=ov)
    assert r["status"] == "auto" and r["confidence"] >= r["threshold"]
    h, w = img.shape[:2]
    assert all(0 <= x < w and 0 <= y < h for x, y in r["skyline_px"])
    assert all(0 <= x <= w - 1 for x, _ in r["dem_skyline_px"])
    assert [c["id"] for c in r["candidates"]][0] == "c0"
    assert ov.stat().st_size > 0


def test_one_click_keeps_pose(engine: PoseEngine, img: np.ndarray) -> None:
    auto = engine.pose_auto("chaney", img, *STATION)
    pk = next(p for p in auto["peaks"] if p["px"] is not None)
    r = engine.pose_clicks("chaney", img, *STATION, [ClickInput(*pk["px"], pk["id"])])
    assert r["status"] == "clicked"
    assert abs(r["pose"]["yaw"] - auto["pose"]["yaw"]) < 1.0


def test_bad_inputs(engine: PoseEngine, img: np.ndarray) -> None:
    with pytest.raises(PoseError):
        engine.pose_auto("x", img, 40.0, -100.0)  # outside the DEM
    with pytest.raises(PoseError):
        engine.pose_clicks("chaney", img, *STATION, [ClickInput(10, 10, "nope")])
    with pytest.raises(PoseError):
        engine.pose_clicks("chaney", img, *STATION, [])
