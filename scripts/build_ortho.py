"""Build the orthoimage cache for the "today" render: USDA NAIP 2021 (Montana, 60 cm) at 5 m.

    cd pipeline && uv run python ../scripts/build_ortho.py

The Microsoft Planetary Computer STAC catalogue (collection `naip`) holds several NAIP years for
Montana (2011–2025), so the year is selected explicitly: only items with `naip:year` == 2021 and
`naip:state` == "mt" are used, and every grid records the items it was built from (id, year,
acquisition date) in data/ortho/index.json as provenance. The build fails if any other year
would be used.

For every near-field DEM grid (data/dem/index.json) the 60 cm COGs are read at their ~4.8 m
overview and resampled (bilinear) onto a 5 m grid in UTM 12N, pixel-aligned with the DEM grid;
items are composited in id order (first valid pixel wins). Output: data/ortho/naip2021_<key>.npy
— (h, w, 3) uint8, memory-mapped at run time (git-ignored); index.json (geometry, SHA-256,
items) is committed. Idempotent: grids whose file matches the hash in index.json are skipped.

Pixels without NAIP coverage (e.g. Canada) stay (0, 0, 0) = no data; the renderer then falls
back to neutral hillshade.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.parse
import uuid
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject, transform_bounds

from thennow.dem import GDAL_ENV
from thennow.geo import UTM_CRS

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = DATA / "ortho"
STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"
SAS = "https://planetarycomputer.microsoft.com/api/sas/v1/token/naip"
YEAR = 2021
STATE = "mt"
RES = 5.0
WORKERS = 6
RETRIES = 5
UA = {"User-Agent": "then-and-now-build/0.1"}
# the SAS token is only appended to asset URLs on this storage host suffix
ASSET_HOST_SUFFIX = ".blob.core.windows.net"


def _redact(text: str, token: str) -> str:
    """Error/log text with the SAS token masked."""
    return text.replace(token, "***") if token else text


def _check_href(href: str) -> None:
    """Refuse to send the SAS token anywhere but Azure Blob Storage over HTTPS."""
    u = urllib.parse.urlsplit(href)
    host = (u.hostname or "").lower()
    if u.scheme != "https" or not host.endswith(ASSET_HOST_SUFFIX):
        raise RuntimeError(f"unexpected NAIP asset host {host!r} (scheme {u.scheme!r})")


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(text)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _http_json(url: str, body: dict[str, Any] | None = None) -> Any:
    data = None if body is None else json.dumps(body).encode()
    headers = UA | ({"Content-Type": "application/json"} if data else {})
    last = ""
    for attempt in range(RETRIES):
        try:
            req = urllib.request.Request(url, data=data, headers=headers)
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r)
        except (OSError, ValueError) as e:  # URLError/HTTPError/timeouts/bad JSON
            last = str(e)
            time.sleep(min(60, 3 * 2**attempt))
    raise RuntimeError(
        f"request to {url.split('?')[0]} failed after {RETRIES} attempts: {last}"
    )


def _search(bbox_ll: tuple[float, float, float, float]) -> list[dict[str, Any]]:
    """All NAIP items intersecting the lon/lat bbox (every year; filtered by the caller)."""
    body: dict[str, Any] | None = {
        "collections": ["naip"],
        "bbox": list(bbox_ll),
        "limit": 500,
    }
    url, items = f"{STAC}/search", []
    while body is not None:
        page = _http_json(url, body)
        items += page["features"]
        nxt = next(
            (ln for ln in page.get("links", []) if ln.get("rel") == "next"), None
        )
        body = nxt.get("body") if nxt and nxt.get("method", "GET") == "POST" else None
        if nxt and body is None:
            raise RuntimeError("STAC pagination via GET is not supported here")
    return items


def _read_item(href: str, token: str, dst_shape: tuple[int, int], x0: float,
               y0: float) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:  # fmt: skip
    """RGB of one COG resampled onto the part of the 5 m grid it covers: (block, window)."""
    _check_href(href)
    url = f"/vsicurl/{href}?{token}"
    h, w = dst_shape
    for attempt in range(RETRIES):
        try:
            with rasterio.Env(**GDAL_ENV):
                with rasterio.open(url) as full:
                    l, b, r, t = transform_bounds(full.crs, UTM_CRS, *full.bounds)
                    factors = full.overviews(1)
                    src_res = full.res[0]
                c0, c1 = max(0, int((l - x0) // RES)), min(w, int((r - x0) // RES) + 1)
                r0, r1 = max(0, int((y0 - t) // RES)), min(h, int((y0 - b) // RES) + 1)
                if c0 >= c1 or r0 >= r1:
                    return None
                # coarsest overview that is still at least as fine as the target grid
                level = max((i for i, f in enumerate(factors) if src_res * f <= RES),
                            default=None)  # fmt: skip
                kw = {} if level is None else {"overview_level": level}
                block = np.zeros((3, r1 - r0, c1 - c0), np.uint8)
                with rasterio.open(url, **kw) as src:
                    reproject(
                        source=src.read((1, 2, 3)),
                        destination=block,
                        src_transform=src.transform,
                        src_crs=src.crs,
                        src_nodata=0,
                        dst_transform=from_origin(
                            x0 + c0 * RES, y0 - r0 * RES, RES, RES
                        ),
                        dst_crs=UTM_CRS,
                        dst_nodata=0,
                        resampling=Resampling.bilinear,
                    )
            return np.moveaxis(block, 0, -1), (r0, r1, c0, c1)
        except rasterio.errors.RasterioIOError as e:
            if attempt == RETRIES - 1:
                # GDAL messages may echo the signed URL: mask the token, drop the chain
                msg = _redact(str(e), token)
                raise RuntimeError(
                    f"reading {href.rsplit('/', 1)[-1]} failed: {msg}"
                ) from None
            time.sleep(min(60, 3 * 2**attempt))
    return None


def build_grid(n: dict[str, Any], index: dict[str, dict[str, Any]]) -> dict[str, Any]:
    key = f"{n['key'][0]}_{n['key'][1]}"
    fname = f"naip{YEAR}_{key}.npy"
    out = OUT / fname
    old = index.get(fname)
    if old is not None and out.exists() and _sha256(out) == old["sha256"]:
        print(f"[ortho] {fname}: up to date", flush=True)
        return old
    x0, y0 = float(n["x0"]), float(n["y0"])
    scale = float(n["res"]) / RES
    w, h = round(int(n["w"]) * scale), round(int(n["h"]) * scale)
    bbox = transform_bounds(UTM_CRS, "EPSG:4326", x0, y0 - h * RES, x0 + w * RES, y0)
    found = _search(bbox)
    years_found = sorted({str(f["properties"].get("naip:year")) for f in found})
    items = sorted(
        (f for f in found
         if str(f["properties"].get("naip:year")) == str(YEAR)
         and f["properties"].get("naip:state") == STATE),
        key=lambda f: f["id"],
    )  # fmt: skip
    if not items:
        raise RuntimeError(f"no NAIP {YEAR} items for grid {key}")
    print(f"[ortho] {fname}: {w}×{h} px at {RES:g} m, {len(items)} items "
          f"(catalogue years here: {', '.join(years_found)})", flush=True)  # fmt: skip
    token = _http_json(SAS)["token"]
    arr = np.zeros((h, w, 3), np.uint8)
    t0 = time.time()
    try:
        with ThreadPoolExecutor(WORKERS) as pool:
            blocks = list(pool.map(
                lambda f: _read_item(f["assets"]["image"]["href"], token, (h, w), x0, y0), items))  # fmt: skip
    except Exception as e:  # any GDAL/rasterio error text may contain the signed URL
        raise RuntimeError(f"grid {key}: {_redact(str(e), token)}") from None
    used = []
    for f, res in zip(items, blocks, strict=True):
        if res is None:
            continue
        block, (r0, r1, c0, c1) = res
        view = arr[r0:r1, c0:c1]
        fill = (view.sum(axis=2) == 0) & (block.sum(axis=2) > 0)
        view[fill] = block[fill]
        p = f["properties"]
        used.append({"id": f["id"], "year": int(p["naip:year"]), "state": p["naip:state"],
                     "acquired": p["datetime"][:10], "gsd_m": p.get("gsd")})  # fmt: skip
    if {u["year"] for u in used} != {YEAR}:
        raise RuntimeError(f"grid {key}: items of other years would be used: {used}")
    coverage = float((arr.sum(axis=2) > 0).mean())
    print(f"  {len(used)} items composited, coverage {coverage:.1%} ({time.time() - t0:.0f} s)",
          flush=True)  # fmt: skip
    tmp = out.with_name(f"{out.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with tmp.open("wb") as fh:
            np.save(fh, arr)
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)
    dates = sorted(u["acquired"] for u in used)
    return {"file": fname, "key": n["key"], "x0": x0, "y0": y0, "res": RES, "h": h, "w": w,
            "bytes": out.stat().st_size, "sha256": _sha256(out), "coverage": round(coverage, 4),
            "catalogue_years": years_found, "acquired": [dates[0], dates[-1]],
            "items": used}  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.parse_args()
    dem = json.loads((DATA / "dem" / "index.json").read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    index_f = OUT / "index.json"
    prev = json.loads(index_f.read_text()) if index_f.exists() else {"grids": []}
    have = {g["file"]: g for g in prev["grids"]}
    grids = [build_grid(n, have) for n in dem["near"]]
    years = sorted({u["year"] for g in grids for u in g["items"]})
    if years != [YEAR]:
        raise RuntimeError(f"expected only NAIP {YEAR}, got {years}")
    doc = {
        "source": "NAIP",
        "year": YEAR,
        "title": f"USDA National Agriculture Imagery Program (NAIP) {YEAR}, Montana, 60 cm",
        "license": "U.S. public domain",
        "catalogue": f"{STAC}/collections/naip",
        "selection": f"naip:year == {YEAR} and naip:state == '{STATE}'",
        "resampled_m": RES,
        "built": datetime.now(UTC).strftime("%Y-%m-%d"),
        "grids": grids,
    }
    if [g["sha256"] for g in grids] == [g.get("sha256") for g in prev["grids"]]:
        doc["built"] = prev.get("built", doc["built"])
    _atomic_write_text(index_f, json.dumps(doc, indent=1) + "\n")
    total = sum(int(g["bytes"]) for g in grids)
    print(f"[ortho] done: {len(grids)} grids, {total / 1e6:.0f} MB", file=sys.stderr)


if __name__ == "__main__":
    main()
