"""DEM download + cache and a bilinear height sampler.

Near field: USGS 3DEP 1/3" (≈10 m) per station cluster, radius NEAR_RADIUS_M.
Far field: Copernicus GLO-30 (30 m) up to FAR_RADIUS_M (fallback allowed by the design;
3DEP 1/3" over ~0.6 MB/s bandwidth is too slow for 50 km).
All grids are reprojected to UTM 12N so ray-marching needs only planar arithmetic.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from .geo import UTM_CRS, ll_to_utm

NEAR_RES = 10.0
FAR_RES = 30.0
NEAR_RADIUS_M = 10_000.0
FAR_RADIUS_M = 50_000.0

TDEP_URL = "https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/13/TIFF/current/{t}/USGS_13_{t}.tif"
COP_URL = (
    "https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_{n}_00_{w}_00_DEM/"
    "Copernicus_DSM_COG_10_{n}_00_{w}_00_DEM.tif"
)

GDAL_ENV = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
    "GDAL_HTTP_MULTIRANGE": "YES",
    "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
    "GDAL_CACHEMAX": 1024,
    "GDAL_HTTP_MAX_RETRY": "5",
    "GDAL_HTTP_RETRY_DELAY": "2",
}


@dataclass
class Grid:
    """UTM height grid; (x0, y0) = top-left corner, rows increase southwards."""

    z: np.ndarray
    x0: float
    y0: float
    res: float

    def sample(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        col = (x - self.x0) / self.res - 0.5
        row = (self.y0 - y) / self.res - 0.5
        h, w = self.z.shape
        inside = (col >= 0) & (col <= w - 1) & (row >= 0) & (row <= h - 1)
        vals = map_coordinates(
            self.z, [row.ravel(), col.ravel()], order=1, mode="nearest"
        ).reshape(x.shape)
        ok = inside & np.isfinite(vals)
        return vals, ok


class DemSampler:
    """Layered sampler: the first valid grid wins (order = priority)."""

    def __init__(self, grids: list[Grid]):
        self.grids = grids

    def height(self, x: np.ndarray | float, y: np.ndarray | float) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        out = np.full(x.size, np.nan)
        xf, yf = x.ravel(), y.ravel()
        todo = np.arange(
            x.size
        )  # only points no earlier grid covered are sampled again
        for g in self.grids:
            if todo.size == 0:
                break
            vals, ok = g.sample(xf[todo], yf[todo])
            out[todo[ok]] = vals[ok]
            todo = todo[~ok]
        return out.reshape(x.shape)


def _warp_into(
    urls: list[str], dst: np.ndarray, x0: float, y0: float, res: float
) -> None:
    import rasterio
    from rasterio.transform import from_origin
    from rasterio.warp import Resampling, reproject

    transform = from_origin(x0, y0, res, res)
    with rasterio.Env(**GDAL_ENV):
        for url in urls:
            with rasterio.open("/vsicurl/" + url) as src:
                reproject(
                    source=rasterio.band(src, 1),
                    destination=dst,
                    dst_transform=transform,
                    dst_crs=UTM_CRS,
                    dst_nodata=np.nan,
                    src_nodata=src.nodata,
                    init_dest_nodata=False,
                    resampling=Resampling.bilinear,
                    num_threads=4,
                )


def _tiles_for_bbox(
    lat0: float, lat1: float, lon0: float, lon1: float
) -> list[tuple[int, int]]:
    """Integer (lat, lon) floor pair for every 1° tile touching the bbox."""
    out = []
    for la in range(math.floor(lat0), math.floor(lat1) + 1):
        for lo in range(math.floor(lon0), math.floor(lon1) + 1):
            out.append((la, lo))
    return out


def _bbox_ll(
    xs: np.ndarray, ys: np.ndarray, pad: float
) -> tuple[float, float, float, float]:
    from .geo import utm_to_ll

    cx = [xs.min() - pad, xs.max() + pad]
    cy = [ys.min() - pad, ys.max() + pad]
    lats, lons = utm_to_ll(
        np.array([cx[0], cx[0], cx[1], cx[1]]), np.array([cy[0], cy[1], cy[0], cy[1]])
    )
    return float(lats.min()), float(lats.max()), float(lons.min()), float(lons.max())


def _empty_grid(
    xs: np.ndarray, ys: np.ndarray, pad: float, res: float
) -> tuple[np.ndarray, float, float]:
    x0 = math.floor((xs.min() - pad) / res) * res
    y1 = math.ceil((ys.max() + pad) / res) * res
    x1 = math.ceil((xs.max() + pad) / res) * res
    y0 = math.floor((ys.min() - pad) / res) * res
    w = int(round((x1 - x0) / res))
    h = int(round((y1 - y0) / res))
    return np.full((h, w), np.nan, dtype=np.float32), x0, y1


def cluster_stations(xy: np.ndarray, link_m: float = 12_000.0) -> list[np.ndarray]:
    """Greedy single-link clustering so nearby stations share one near-field grid."""
    n = len(xy)
    label = -np.ones(n, dtype=int)
    k = 0
    for i in range(n):
        if label[i] >= 0:
            continue
        stack = [i]
        label[i] = k
        while stack:
            j = stack.pop()
            d = np.hypot(*(xy - xy[j]).T)
            for m in np.where((d < link_m) & (label < 0))[0]:
                label[m] = k
                stack.append(m)
        k += 1
    return [np.where(label == c)[0] for c in range(k)]


def build_dem_cache(station_ll: list[tuple[float, float]], cache_dir: Path) -> None:
    """Download the DEM needed by all stations; safe to re-run (idempotent)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    lat = np.array([s[0] for s in station_ll])
    lon = np.array([s[1] for s in station_ll])
    xs, ys = ll_to_utm(lat, lon)
    xy = np.stack([xs, ys], axis=1)
    index_path = cache_dir / "index.json"
    index = (
        json.loads(index_path.read_text())
        if index_path.exists()
        else {"near": [], "far": None}
    )

    far_path = cache_dir / "far_cop30.npy"
    if not far_path.exists():
        z, x0, y0 = _empty_grid(xs, ys, FAR_RADIUS_M, FAR_RES)
        la0, la1, lo0, lo1 = _bbox_ll(xs, ys, FAR_RADIUS_M)
        urls = []
        for la, lo in _tiles_for_bbox(la0, la1, lo0, lo1):
            n = f"N{la:02d}"
            w = f"W{-lo:03d}"
            urls.append(COP_URL.format(n=n, w=w))
        print(
            f"[dem] far field: {len(urls)} Copernicus tiles → grid {z.shape}",
            flush=True,
        )
        _warp_into(urls, z, x0, y0, FAR_RES)
        np.save(far_path, z)
        index["far"] = {
            "file": far_path.name,
            "x0": x0,
            "y0": y0,
            "res": FAR_RES,
            "source": "Copernicus GLO-30",
        }
        index_path.write_text(json.dumps(index, indent=1))

    have = {tuple(n["key"]) for n in index["near"]}
    for members in cluster_stations(xy):
        sx, sy = xs[members], ys[members]
        key = (round(float(sx.mean())), round(float(sy.mean())), len(members))
        covered = any(
            n["x0"] <= sx.min() - NEAR_RADIUS_M + 1
            and n["x0"] + n["w"] * NEAR_RES >= sx.max() + NEAR_RADIUS_M - 1
            and n["y0"] >= sy.max() + NEAR_RADIUS_M - 1
            and n["y0"] - n["h"] * NEAR_RES <= sy.min() - NEAR_RADIUS_M + 1
            for n in index["near"]
        )
        if key in have or covered:
            continue
        z, x0, y0 = _empty_grid(sx, sy, NEAR_RADIUS_M, NEAR_RES)
        la0, la1, lo0, lo1 = _bbox_ll(sx, sy, NEAR_RADIUS_M)
        urls = []
        for la, lo in _tiles_for_bbox(la0, la1, lo0, lo1):
            t = f"n{la + 1:02d}w{-lo:03d}"  # 3DEP tile name = top-left corner
            urls.append(TDEP_URL.format(t=t))
        print(
            f"[dem] near field cluster {key}: {len(urls)} 3DEP tiles → grid {z.shape}",
            flush=True,
        )
        _warp_into(urls, z, x0, y0, NEAR_RES)
        fname = f"near_3dep_{key[0]}_{key[1]}.npy"
        np.save(cache_dir / fname, z)
        index["near"].append(
            {
                "key": list(key),
                "file": fname,
                "x0": x0,
                "y0": y0,
                "res": NEAR_RES,
                "h": z.shape[0],
                "w": z.shape[1],
            }
        )
        index_path.write_text(json.dumps(index, indent=1))


def load_sampler(cache_dir: Path) -> DemSampler:
    index = json.loads((cache_dir / "index.json").read_text())
    grids = [
        Grid(np.load(cache_dir / n["file"], mmap_mode="r"), n["x0"], n["y0"], n["res"])
        for n in index["near"]
    ]
    f = index["far"]
    grids.append(
        Grid(np.load(cache_dir / f["file"], mmap_mode="r"), f["x0"], f["y0"], f["res"])
    )
    return DemSampler(grids)


def main() -> None:
    """Extend the DEM cache for new stations: `python -m thennow.dem --dem-dir data/dem LAT,LON ...`.

    Note: the far field (Copernicus) is built only once; new stations outside the existing far-field
    coverage need a fresh cache (delete far_cop30.npy manually if needed).
    """
    import argparse
    import sys

    ap = argparse.ArgumentParser(description=main.__doc__.splitlines()[0])
    ap.add_argument("--dem-dir", type=Path, required=True)
    ap.add_argument("stations", nargs="+", help="decimal WGS84 lat,lon")
    args = ap.parse_args()
    st = [tuple(float(t) for t in s.split(",")) for s in args.stations]
    os.environ.setdefault("GDAL_CACHEMAX", "1024")
    build_dem_cache(st, args.dem_dir)  # type: ignore[arg-type]
    print("[dem] done", file=sys.stderr)


if __name__ == "__main__":
    main()
