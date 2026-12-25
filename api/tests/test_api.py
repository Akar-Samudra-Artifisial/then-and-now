"""API tests with TestClient. Uploads go to a temporary directory (not data/uploads)."""

from __future__ import annotations

import io
import json
import shutil
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from tnapi.config import Settings
from tnapi.main import create_app

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data"
HAS_DEM = (DATA / "dem" / "index.json").exists()
HAS_GALLERY = len(list((DATA / "gallery").glob("*.json"))) >= 6
# golden floor of the global masked sky IoU (see pipeline/tests/test_scene.py)
SKY_IOU_GOLDEN = 0.85
needs_data = pytest.mark.skipif(
    not (HAS_DEM and HAS_GALLERY), reason="needs data/dem + gallery"
)


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> Iterator[TestClient]:
    """Temporary data_dir: dem/peaks/gallery symlinked, separate cache and uploads."""
    d = tmp_path_factory.mktemp("data")
    for name in ("dem", "gallery", "peaks.csv", "margins", "ortho"):
        if (DATA / name).exists():
            (d / name).symlink_to(DATA / name)
    if (DATA / "cache").exists():
        shutil.copytree(DATA / "cache", d / "cache")
    s = replace(Settings(), data_dir=d, rate_upload_per_min=0, rate_pose_per_min=0,
                rate_locate_per_min=0)  # fmt: skip
    with TestClient(create_app(s)) as c:
        yield c


def _img_bytes(fmt: str, size: tuple[int, int] = (320, 200)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, (120, 140, 160)).save(buf, format=fmt)
    return buf.getvalue()


def test_health(client: TestClient) -> None:
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json() == {"ok": True}


def test_cors_localhost_3000(client: TestClient) -> None:
    r = client.get("/api/health", headers={"Origin": "http://localhost:3000"})
    assert r.headers["access-control-allow-origin"] == "http://localhost:3000"


@needs_data
def test_gallery_list_and_detail(client: TestClient) -> None:
    items = client.get("/api/gallery").json()
    assert len(items) >= 6
    keys = {"id", "glacier", "year_then", "year_now", "then_url", "now_url", "credit",
            "rights_url", "source_url", "station"}  # fmt: skip
    assert all(set(i) == keys for i in items)
    assert all(i["credit"] and i["rights_url"] and i["source_url"] for i in items)
    it = items[0]
    assert client.get(it["then_url"]).status_code == 200
    det = client.get(f"/api/gallery/{it['id']}").json()
    assert det["pose"]["status"] in ("auto", "needs_click")
    assert det["pose"]["threshold"] == pytest.approx(0.4376)
    assert client.get(det["pose"]["overlay_url"]).headers["content-type"] == "image/png"


def test_gallery_404_and_bad_id(client: TestClient) -> None:
    assert client.get("/api/gallery/does_not_exist").status_code == 404
    assert client.get("/api/gallery/..%2Fetc").status_code in (404, 422)


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "TIFF"])
def test_upload_ok(client: TestClient, fmt: str) -> None:
    r = client.post("/api/photos", files={"file": ("x.bin", _img_bytes(fmt))},
                    data={"caption": "Grinnell Glacier 1911"})  # fmt: skip
    assert r.status_code == 201, r.text
    j = r.json()
    assert (j["width"], j["height"]) == (320, 200) and len(j["photo_id"]) == 32
    img = client.get(j["image_url"])
    assert img.status_code == 200 and img.headers["content-type"] == "image/jpeg"


def test_upload_rejects(client: TestClient) -> None:
    assert (
        client.post(
            "/api/photos", files={"file": ("a.jpg", b"not an image")}
        ).status_code
        == 415
    )
    assert (
        client.post(
            "/api/photos", files={"file": ("a.gif", _img_bytes("GIF"))}
        ).status_code
        == 415
    )
    big = b"\xff\xd8" + b"0" * (20 * 1024 * 1024)
    assert client.post("/api/photos", files={"file": ("a.jpg", big)}).status_code == 413
    assert client.post("/api/photos").status_code == 422


def test_upload_pixel_cap(client: TestClient) -> None:
    from tnapi.storage import MAX_IMAGE_PIXELS

    # process-wide Pillow decoder cap (GHSA-rr9w-vmjp-9cg9 has no fix yet)
    assert Image.MAX_IMAGE_PIXELS == MAX_IMAGE_PIXELS <= 60_000_000
    buf = io.BytesIO()
    Image.new("1", (8000, 8000)).save(buf, format="PNG")  # 64 Mpx, tiny file
    r = client.post("/api/photos", files={"file": ("big.png", buf.getvalue())})
    assert r.status_code == 413  # rejected by the decoder cap before decoding


def test_photo_id_validation(client: TestClient) -> None:
    assert client.post("/api/photos/../../etc/locate").status_code == 404
    assert client.post("/api/photos/nothex/locate").status_code == 422
    assert client.post(f"/api/photos/{'a' * 32}/locate").status_code == 404


def test_locate_skipped_without_key(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("NEBIUS_API_KEY", raising=False)
    pid = client.post(
        "/api/photos", files={"file": ("x.png", _img_bytes("PNG"))}
    ).json()["photo_id"]
    r = client.post(f"/api/photos/{pid}/locate")
    assert r.status_code == 200
    assert r.json() == {"status": "skipped", "lat": None, "lon": None, "radius_km": None,
                        "place_names": [], "confidence": None}  # fmt: skip


@needs_data
def test_pose_gallery_photo_and_clicks(client: TestClient) -> None:
    det = client.get("/api/gallery/chaney_1911_2005").json()
    raw = client.get(det["then_url"]).content
    pid = client.post("/api/photos", files={"file": ("then.jpg", raw)}).json()[
        "photo_id"
    ]
    st = det["station"]
    r = client.post(f"/api/photos/{pid}/pose", json=st)
    assert r.status_code == 200, r.text
    pose = r.json()
    expect = "auto" if pose["confidence"] >= pose["threshold"] else "needs_click"
    assert pose["status"] == expect == "auto"
    assert client.get(pose["overlay_url"]).status_code == 200
    pk = next(p for p in pose["peaks"] if p["px"] is not None)
    body = {**st, "clicks": [{"px": pk["px"], "peak_id": pk["id"]}]}
    c = client.post(f"/api/photos/{pid}/pose/clicks", json=body)
    assert c.status_code == 200, c.text
    assert c.json()["status"] == "clicked"
    meta_f = client.app.state.settings.uploads_dir / pid / "meta.json"
    assert (
        len(json.loads(meta_f.read_text())["clicked_pins"]) == 1
    )  # trusted by /retreat
    bad = {**st, "clicks": [{"px": [1, 1], "peak_id": "unknown"}]}
    assert client.post(f"/api/photos/{pid}/pose/clicks", json=bad).status_code == 422


@needs_data
def test_gallery_retreat_field(client: TestClient) -> None:
    dets = [
        client.get(f"/api/gallery/{i['id']}").json()
        for i in client.get("/api/gallery").json()
    ]
    assert all("retreat" in d for d in dets)
    measured = [
        d["retreat"]
        for d in dets
        if d["retreat"] and d["retreat"]["status"] == "measured"
    ]
    assert measured
    for r in measured:
        assert (
            r["retreat_m"] > 0 and r["reference_year"] == 2015 and r["reason"] is None
        )
        assert r["front_then"] and r["minus_m"] >= 0 and r["plus_m"] >= 0


@needs_data
def test_retreat_uploaded_gallery_photo_matches_gallery(client: TestClient) -> None:
    det = client.get("/api/gallery/shepard_1913_2005").json()
    ann = json.loads((DATA / "annotations" / "shepard_1913_2005.json").read_text())
    raw = client.get(det["then_url"]).content
    pid = client.post("/api/photos", files={"file": ("then.jpg", raw)}).json()[
        "photo_id"
    ]
    p = det["pose"]["pose"]
    body = {**det["station"], "pose": p, "pose_status": det["pose"]["status"],
            "ice_front_px": ann["ice_front_px"]}  # fmt: skip
    r = client.post(f"/api/photos/{pid}/retreat", json=body)
    assert r.status_code == 200, r.text
    got, want = r.json(), det["retreat"]
    assert got["status"] == want["status"] == "measured"
    assert abs(got["retreat_m"] - want["retreat_m"]) <= 25  # photo re-encoded on upload
    assert set(got) == set(want)
    # uploads have no glacier name: the reference is inferred, and here it is the right one
    assert got["reference_glacier"] == want["reference_glacier"] == "Shepard Glacier"
    assert "reference_glacier_inferred" in got["warnings"]

    # a clicked pose whose skyline confidence is low is still confirmed (real engine):
    # roll off by 2° lowers the skyline fit but barely moves the front
    clicked = {**body, "pose": {**p, "roll": p["roll"] + 2.0}, "pose_status": "clicked"}
    r2 = client.post(f"/api/photos/{pid}/retreat", json=clicked).json()
    assert r2["reason"] != "pose_unconfirmed"
    r3 = client.post(
        f"/api/photos/{pid}/retreat", json={**clicked, "pose_status": "needs_click"}
    )
    assert r3.json()["reason"] == "pose_unconfirmed"
    assert r3.json()["direction"] == "unknown"


@needs_data
def test_gallery_render_field(client: TestClient) -> None:
    for it in client.get("/api/gallery").json():
        rd = client.get(f"/api/gallery/{it['id']}").json()["render"]
        assert rd is not None, it["id"]
        assert rd["imagery"]["source"] in ("NAIP", "hillshade")
        assert client.get(rd["render_url"]).headers["content-type"] == "image/jpeg"
        assert client.get(rd["outline_url"]).headers["content-type"] == "image/png"


@needs_data
def test_render_uploaded_gallery_photo(client: TestClient) -> None:
    det = client.get("/api/gallery/grinnell_1920_2008_2").json()
    raw = client.get(det["then_url"]).content
    pid = client.post("/api/photos", files={"file": ("then.jpg", raw)}).json()[
        "photo_id"
    ]
    body = {**det["station"], "pose": det["pose"]["pose"]}
    r = client.post(f"/api/photos/{pid}/render", json=body)
    assert r.status_code == 200, r.text
    j, want = r.json(), det["render"]
    assert (j["width"], j["height"]) == (want["width"], want["height"])
    al = j["alignment"]
    assert al["method"] == "global_masked" and 0.5 <= al["coverage"] <= 1
    assert al["sky_iou"] >= SKY_IOU_GOLDEN
    assert j["imagery"] == want["imagery"]
    img = client.get(j["render_url"])
    assert img.status_code == 200 and img.headers["content-type"] == "image/jpeg"
    with Image.open(io.BytesIO(img.content)) as im:
        assert im.size == (want["width"], want["height"])
    # TN_RENDER_MAX_SIDE: longest side capped, aspect kept, outline the same size
    s = client.app.state.settings
    client.app.state.settings = replace(s, render_max_side=300)
    try:
        r = client.post(f"/api/photos/{pid}/render", json=body)
    finally:
        client.app.state.settings = s
    assert r.status_code == 200, r.text
    j = r.json()
    assert max(j["width"], j["height"]) == 300
    assert abs(j["width"] / j["height"] - want["width"] / want["height"]) < 0.01
    assert al["sky_iou"] == j["alignment"]["sky_iou"]  # scored in photo coordinates
    for key in ("render_url", "outline_url"):
        with Image.open(io.BytesIO(client.get(j[key]).content)) as im:
            assert im.size == (j["width"], j["height"])


@needs_data
def test_pose_outside_dem(client: TestClient) -> None:
    pid = client.post(
        "/api/photos", files={"file": ("x.png", _img_bytes("PNG"))}
    ).json()["photo_id"]
    r = client.post(f"/api/photos/{pid}/pose", json={"lat": 40.0, "lon": -100.0})
    assert r.status_code == 422 and "DEM" in r.json()["detail"]
