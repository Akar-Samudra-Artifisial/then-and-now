"""Download the USGS Glacier National Park glacier margins and write WGS84 GeoJSON.

    cd pipeline && uv run python ../scripts/build_margins.py

Source: Fagre, D.B., McKeon, L.A., Dick, K.A., and Fountain, A.G., 2017, Glacier margin time
series (1966, 1998, 2005, 2015) of the named glaciers of Glacier National Park, MT, USA:
U.S. Geological Survey data release, https://doi.org/10.5066/F7P26WB1 (public domain / CC0).

Output: data/margins/gnp_<year>.geojson (2015 = modern reference, 1966 = sanity check).
The shapefiles (NAD83 / UTM 12N, EPSG:26912) are read with a minimal pure-Python reader so
no GIS dependency is needed; vertices closer than MIN_SPACING_M are dropped to keep the files
small (well below the DEM resolution).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
from pyproj import Transformer

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "margins"
DOI = "https://doi.org/10.5066/F7P26WB1"
SRC_CRS = "EPSG:26912"
MIN_SPACING_M = 2.0

SB = "https://www.sciencebase.gov/catalog/file/get/"
MAX_DOWNLOAD_BYTES = 10 * 1024 * 1024  # largest file (2015 .shp) is ~2.7 MB
FILES = {
    2015: {
        "item": "58af7988e4b01ccd54f9f608",
        "shp": "__disk__56/3c/91/563c917c4ba143fee3da5b929fd6625eccac18ae",
        "dbf": "__disk__8d/5d/fa/8d5dfa79ff3eae66d091630d83192e04c3ca737c",
        "prj": "__disk__c1/38/fa/c138fa4eaefbf9611b48cefcb871dc4c7f98b401",
    },
    1966: {
        "item": "58af7532e4b01ccd54f9f5d3",
        "shp": "__disk__22/f9/cb/22f9cbd1692cdf43dc1785b232913b4c6e1dabaa",
        "dbf": "__disk__86/48/0e/86480e3581107e0d59b8b90500a7f0e61865cf3e",
        "prj": "__disk__42/62/86/4262868528cf48a5bf5e718992b63b3e6fda7eb7",
    },
}
# SHA-256 of the published files; a mismatch aborts the build (changed or tampered source)
SHA256 = {
    (2015, "shp"): "e5f4999b03546091aa56dfc74174227ba8ccb4bcf4ffe3cfdf64605031d39c3c",
    (2015, "dbf"): "31d18a15f24e67839a631589bad108123f003fd481ca486e948edc5366fe6a7b",
    (2015, "prj"): "d8d0a7a0e0b796b5468d4c9827b2ff864b5be38b96df55efdb14b73c3ec0bc12",
    (1966, "shp"): "845a2d98fc7d8123b5f1b452af003d8b76fdb5a8c02dcabb4ee404e8de99470f",
    (1966, "dbf"): "f35efa34f569909ef16c9ed58cb3ff3850bd0afc192504c838438814cec8ecb9",
    (1966, "prj"): "d8d0a7a0e0b796b5468d4c9827b2ff864b5be38b96df55efdb14b73c3ec0bc12",
}


def _download(url: str, dst: Path, sha256: str) -> None:
    """Download at most MAX_DOWNLOAD_BYTES and check the pinned SHA-256 before writing."""
    req = urllib.request.Request(url, headers={"User-Agent": "then-and-now-build/0.1"})
    with urllib.request.urlopen(req, timeout=120) as r:
        data = r.read(MAX_DOWNLOAD_BYTES + 1)
    if len(data) > MAX_DOWNLOAD_BYTES:
        raise SystemExit(f"{dst.name}: download exceeds {MAX_DOWNLOAD_BYTES} bytes")
    got = hashlib.sha256(data).hexdigest()
    if got != sha256:
        raise SystemExit(f"{dst.name}: SHA-256 mismatch (expected {sha256}, got {got})")
    dst.write_bytes(data)


def read_shp_polygons(path: Path) -> list[list[np.ndarray]]:
    """Polygon records (shape type 5/15/25) → list of rings (N×2 arrays) per record."""
    b = path.read_bytes()
    if struct.unpack(">i", b[0:4])[0] != 9994:
        raise ValueError(f"{path.name}: not a shapefile")
    stype = struct.unpack("<i", b[32:36])[0]
    if stype not in (5, 15, 25):
        raise ValueError(f"{path.name}: shape type {stype} is not a polygon")
    out: list[list[np.ndarray]] = []
    pos = 100
    while pos + 8 <= len(b):
        _, clen = struct.unpack(">ii", b[pos : pos + 8])
        rec = b[pos + 8 : pos + 8 + clen * 2]
        pos += 8 + clen * 2
        if struct.unpack("<i", rec[0:4])[0] == 0:  # null shape
            out.append([])
            continue
        nparts, npts = struct.unpack("<ii", rec[36:44])
        parts = list(struct.unpack(f"<{nparts}i", rec[44 : 44 + 4 * nparts]))
        o = 44 + 4 * nparts
        pts = np.frombuffer(rec[o : o + 16 * npts], dtype="<f8").reshape(npts, 2)
        bounds = parts + [npts]
        out.append([pts[bounds[i] : bounds[i + 1]].copy() for i in range(nparts)])
    return out


def read_dbf(path: Path) -> list[dict[str, str]]:
    b = path.read_bytes()
    n, hlen, rlen = struct.unpack("<IHH", b[4:12])
    fields = []
    o = 32
    while b[o] != 0x0D:
        name = b[o : o + 11].split(b"\0")[0].decode("ascii")
        fields.append((name, b[o + 16]))
        o += 32
    rows = []
    for i in range(n):
        rec = b[hlen + i * rlen : hlen + (i + 1) * rlen]
        if rec[:1] == b"*":
            continue
        p, row = 1, {}
        for name, flen in fields:
            row[name] = rec[p : p + flen].decode("latin-1").strip()
            p += flen
        rows.append(row)
    return rows


def _signed_area(r: np.ndarray) -> float:
    x, y = r[:, 0], r[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _thin(r: np.ndarray) -> np.ndarray:
    keep = [0]
    for i in range(1, len(r) - 1):
        if np.hypot(*(r[i] - r[keep[-1]])) >= MIN_SPACING_M:
            keep.append(i)
    keep.append(len(r) - 1)
    return r[keep]


def _inside(pt: np.ndarray, ring: np.ndarray) -> bool:
    x, y = pt
    xs, ys = ring[:, 0], ring[:, 1]
    x2, y2 = np.roll(xs, -1), np.roll(ys, -1)
    cross = (ys > y) != (y2 > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        xi = xs + (y - ys) * (x2 - xs) / (y2 - ys)
    return bool(np.sum(cross & (x < xi)) % 2)


def rings_to_polygons(rings: list[np.ndarray]) -> list[list[np.ndarray]]:
    """Shapefile convention: clockwise = outer ring, counter-clockwise = hole."""
    outers = [r for r in rings if _signed_area(r) < 0]
    holes = [r for r in rings if _signed_area(r) >= 0]
    polys = [[o] for o in outers]
    for h in holes:
        host = next((p for p in polys if _inside(h[0], p[0])), None)
        if host is not None:
            host.append(h)
    return polys


def build(year: int, work: Path) -> dict[str, object]:
    spec = FILES[year]
    paths = {}
    for ext in ("shp", "dbf", "prj"):
        p = work / f"GNPglaciers_{year}.{ext}"
        _download(f"{SB}{spec['item']}?f={spec[ext]}", p, SHA256[(year, ext)])
        paths[ext] = p
    if "UTM_Zone_12N" not in paths["prj"].read_text():
        raise SystemExit(
            f"{year}: unexpected projection {paths['prj'].read_text()[:80]!r}"
        )
    shapes = read_shp_polygons(paths["shp"])
    rows = read_dbf(paths["dbf"])
    if len(shapes) != len(rows):
        raise SystemExit(f"{year}: {len(shapes)} shapes but {len(rows)} attribute rows")
    tr = Transformer.from_crs(SRC_CRS, "EPSG:4326", always_xy=True)
    feats = []
    for rings, row in zip(shapes, rows, strict=True):
        if not rings:
            continue
        polys = []
        for poly in rings_to_polygons(rings):
            out_rings = []
            for r in poly:
                t = _thin(r)
                lon, lat = tr.transform(t[:, 0], t[:, 1])
                out_rings.append([[round(a, 6), round(b, 6)] for a, b in zip(lon, lat)])
            polys.append(out_rings)
        name = row.get("GLACNAME") or row.get("Glacier") or row.get("NAME") or ""
        feats.append({
            "type": "Feature",
            "properties": {"name": name, "year": year,
                           "area_m2": round(sum(abs(_signed_area(r)) for r in rings
                                                if _signed_area(r) < 0), 1)},
            "geometry": {"type": "MultiPolygon", "coordinates": polys},
        })  # fmt: skip
    return {
        "type": "FeatureCollection",
        "name": f"gnp_glacier_margins_{year}",
        "source": f"USGS glacier margins {year}, {DOI} (public domain / CC0)",
        "features": feats,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--years", type=int, nargs="+", default=sorted(FILES))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="tn_margins_") as tmp:
        for year in args.years:
            fc = build(year, Path(tmp))
            dst = OUT / f"gnp_{year}.geojson"
            dst.write_text(json.dumps(fc, separators=(",", ":")))
            print(f"{year}: {len(fc['features'])} glaciers → {dst} "
                  f"({dst.stat().st_size / 1e6:.2f} MB)", file=sys.stderr)  # fmt: skip


if __name__ == "__main__":
    main()
