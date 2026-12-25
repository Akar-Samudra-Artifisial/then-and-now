# Then & Now

Puts historic glacier photographs back into the terrain they were taken in. From a photo and a
camera-location pin, the system estimates the camera pose (heading, tilt, field of view) by
matching the photo's skyline against a skyline rendered from a digital elevation model (DEM).
When it is not confident, the user only has to click 1–3 peaks to correct it.
MVP for the Nebius AI Builder Hackathon.

## Layout

```
pipeline/   Python package `thennow`: DEM, panorama rendering, skyline detection, top-k pose,
            pose from clicks, visible peaks, locate (Nebius VLM), product pose engine (`thennow.pose`),
            raycast + glacier retreat (`thennow.raycast`, `thennow.retreat`, `thennow.margins`)
api/        FastAPI app `tnapi`: gallery, upload, locate, pose, retreat (contract: docs/api.md)
web/        Next.js + MapLibre frontend
scripts/    build_gallery.py: precomputes the sample gallery; build_margins.py: USGS glacier outlines
data/       peaks.csv (GNIS), gallery/, margins/, annotations/ (committed);
            dem/, cache/, uploads/ (local, git-ignored)
docs/       api.md + examples/*.json (real responses), evaluation.md (accuracy report)
```

## Architecture in brief

1. **Upload**: the photo is validated (JPEG/PNG/TIFF ≤ 20 MB) and stored locally under a random id.
2. **Location**: the user drops a pin. Optionally, `locate` asks a VLM on Nebius Token Factory for a
   suggestion (needs `NEBIUS_API_KEY`; without a key it returns `status: "skipped"`).
3. **Automatic pose**: the photo skyline is detected (dynamic programming on gradients), a 360°
   skyline panorama is rendered from the DEM at the station (3DEP 10 m near field + Copernicus 30 m
   far field, 50 km ray-march), and the top-5 poses are searched (FoV/roll grid + Nelder-Mead
   refinement, yaw NMS). Confidence = fraction of inlier skyline columns. The result is `auto` only
   when it is ≥ the frozen threshold 0.4376 (90 % precision proxy from the spike); otherwise
   `needs_click`.
4. **Pose from clicks**: the user clicks peaks from the `peaks` list. One click selects and refines a
   candidate; 2–3 clicks fit a pinhole camera and then refine it.

5. **Retreat in metres**: the foot of the ice front drawn on the historic photo (`ice_front_px`) is
   raycast from the camera pose onto the DEM (first terrain crossing, Earth curvature included;
   rays with no hit, grazing < 3° or > 15 km are dropped). Retreat = median distance from those
   then-front points to the USGS **2015** glacier outline. Uncertainty: 200 Monte Carlo samples of
   pose (yaw 0.5°, pitch 0.3°, roll 0.5°, FoV 3 %), station position (30 m) and a 0–30 m raised
   surface (the old ice stood above today's DEM), weighted by the skyline fit; reported as
   median −p16/+p84, each side at least the unweighted yaw/pitch spread and at least 10 m (one
   DEM cell). Uploads are measured against the nearest named 2015 outline (`reference_glacier`,
   warning `reference_glacier_inferred`). When the half-interval exceeds 100 m, fewer than 60 % of
   the rays are measurable, the pose is unconfirmed (`pose_status: "needs_click"`) or the
   reference outline is > 3 km away, the answer is qualitative (`retreated`/`unknown`).
   ~1–4 s per measurement on CPU.

Measured accuracy (agent-visual ground truth, 27 photos, station known; details, caveats and
the repeatable script in [docs/evaluation.md](docs/evaluation.md)): automatic pose correct (≤ 1°)
37 %, 44 % of the photos auto-accepted with 75 % precision (9/12), 89 % (8/9) with the
pin-stability guard, hybrid flow with simulated clicks 76 % at 1.2 clicks per photo; a pin 100 m
off already causes most poses to fail. The auto-accept precision is below the 90 % target the
threshold was chosen for: in leave-one-pair-out cross-validation no rule reaches a 95 % lower
bound of 80 % (best: 52 %), so precision is only quoted with its interval. The VLM locate step and the VLM ice-front step are not evaluated yet (pending Nebius
API key; see [Not evaluated yet](docs/evaluation.md#5-not-evaluated-yet-pending-api-key)).

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12/3.13.

```bash
# 1) pipeline + DEM data
cd pipeline && uv sync --python 3.13
#    Local DEM (~220 MB, git-ignored): copy it from the spike repo (data/dem) or rebuild it
#    (downloads 3DEP/Copernicus, needs network access):
uv run python -m thennow.dem --dem-dir ../data/dem LAT,LON [LAT,LON ...]   # station coordinates
uv run pytest -q

# 2) sample gallery (already committed in data/gallery; re-run if needed)
uv run python ../scripts/build_margins.py        # USGS glacier outlines → data/margins (committed)
uv run python ../scripts/build_gallery.py --source ../../then-and-now-spike
uv run python ../scripts/build_gallery.py --retreat-only   # only recompute `retreat`
#    NAIP 2021 ortho for the "today" render (~360 MB, git-ignored; data/ortho/index.json with
#    hashes + source item ids is committed). Reads the NAIP COGs of the Microsoft Planetary
#    Computer, explicitly year 2021 (the catalogue also has 2011–2025); idempotent. Without it
#    renders use neutral hillshade.
uv run python ../scripts/build_ortho.py
uv run python ../scripts/build_gallery.py --render-only    # only recompute `render`

# 3) API
cd ../api && uv sync --python 3.13
uv run pytest -q
uv run uvicorn tnapi.main:app --port 8000      # or: uv run fastapi dev
curl localhost:8000/api/gallery
```

## Configuration (env)

| Env | Default | Description |
|---|---|---|
| `TN_CORS_ORIGINS` | `http://localhost:3000` | frontend origins, comma-separated. **Must be set on deploy** to the production frontend URL |
| `NEBIUS_API_KEY` | – | Nebius Token Factory key for `locate` and `ice-front`; without it → `status: "skipped"` (all other paths still work). Store it as a secret, never commit it |
| `NEBIUS_MODEL` | `nvidia/Nemotron-3.5-Super-VL` | VLM model |
| `TN_DATA_DIR` | `data/` | contains `dem/`, `ortho/`, `margins/`, `cache/`, `gallery/`, `peaks.csv`, `uploads/` |
| `TN_POSE_TIMEOUT_S` | `60` | compute time limit per pose (queue time not counted) → `504` |
| `TN_POSE_CONCURRENCY` / `TN_POSE_MAX_QUEUE` | `2` / `4` | parallel poses / max queued; beyond that → `429` |
| `TN_LOCATE_CONCURRENCY` | `2` | parallel VLM calls; when full → `429` |
| `TN_RATE_UPLOAD_PER_MIN` | `20` | uploads per IP per minute (`0` = off) |
| `TN_RATE_POSE_PER_MIN` | `12` | `pose` + `pose/clicks` calls per IP per minute |
| `TN_RATE_LOCATE_PER_MIN` | `6` | `locate` calls per IP per minute |
| `TN_VLM_DAILY_BUDGET` | `300` | VLM calls (`locate` + `ice-front`) per UTC day for the whole server process (`0` = no cap); when used up `locate` → `429`, `ice-front` → `skipped` (`vlm_budget_exhausted`) |
| `TN_RATE_ICE_FRONT_PER_MIN` | `6` | `ice-front` (VLM ice-front suggestion) calls per IP per minute; shares `TN_LOCATE_CONCURRENCY` |
| `TN_RATE_RETREAT_PER_MIN` | `4` | `retreat` calls per IP per minute |
| `TN_RETREAT_TIMEOUT_S` | `15` | compute time limit per retreat measurement (queue time not counted) → `504`. Retreat shares the pose queue but uses at most `TN_POSE_CONCURRENCY − 1` running slots |
| `TN_RETREAT_GUARD_TIMEOUT_S` | `45` | same limit for retreat requests that run the pin-sensitivity check (4 extra nominal retreats), only when the server recorded that state for the pin: a `clicked` pose from `pose/clicks`, or `auto` with a cached stability result (a client merely sending `clicked` gets `TN_RETREAT_TIMEOUT_S`) |
| `TN_RATE_STABILITY_PER_MIN` | `2` | `pose/stability` calls per IP per minute (cached answers count too) |
| `TN_STABILITY_MAX_QUEUE` | `1` | waiting `pose/stability` computations behind the single running one (own gate, no pose slot) → beyond `429` |
| `TN_STABILITY_MAX_PER_PHOTO` | `3` | computed (not cached) stability checks per uploaded photo → then `429` |
| `TN_STABILITY_DAILY_BUDGET` | `200` | computed stability checks per UTC day for the whole server process (`0` = no cap) → then `429` |
| `TN_STABILITY_TIMEOUT_S` | `90` | compute time limit per stability check → `504` (the result is still cached when it finishes) |
| `TN_STABILITY_WORKERS` | `2` | threads for the 4 jittered pins of one check |
| `TN_RATE_RENDER_PER_MIN` | `3` | `render` calls per IP per minute |
| `TN_RENDER_TIMEOUT_S` | `30` | compute time limit per render (queue time not counted) → `504` |
| `TN_RENDER_MAX_SIDE` | `4000` | longest side of a render in px (min 64); larger photos are rendered scaled down |
| `TN_RENDER_CONCURRENCY` / `TN_RENDER_MAX_QUEUE` | `1` / `2` | parallel renders / max queued (own queue, separate from pose); beyond that → `429` |
| `TN_PANO_CACHE_MAX` | `500` | station panoramas kept in `data/cache/` (≈ 60 KB each; least recently used removed beyond). Station pins are snapped to a 50 m UTM grid |
| `TN_RATE_MAX_KEYS` | `10000` | max (endpoint, client IP) entries kept by the rate limiter; expired entries are dropped on every request, least recently used ones beyond this cap |
| `TN_TRUST_PROXY` | `false` | take the client IP from `X-Forwarded-For` (rightmost address that is not a trusted proxy), only when the TCP peer is in `TN_TRUSTED_PROXIES` |
| `TN_TRUSTED_PROXIES` | `127.0.0.1` | trusted reverse-proxy IPs/CIDRs, comma-separated |
| `TN_UPLOAD_TTL_HOURS` | `24` | older uploads are deleted (at startup + periodically; `0` = off) |
| `TN_CLEANUP_INTERVAL_S` | `3600` | upload cleanup interval |

## Deploy

- Put the API behind a reverse proxy (Caddy/nginx) that terminates TLS, and bind uvicorn to
  loopback only — **never expose the uvicorn port publicly**:

  ```bash
  TN_TRUST_PROXY=true TN_TRUSTED_PROXIES=127.0.0.1 \
    uv run uvicorn tnapi.main:app --host 127.0.0.1 --port 8000 \
    --proxy-headers --forwarded-allow-ips=127.0.0.1
  ```

  `--proxy-headers` makes generated image URLs use the proxy's `https` scheme; `TN_TRUST_PROXY`
  makes rate limiting use the real client IP.
- The proxy **must overwrite** `X-Forwarded-For` with the connecting client address instead of
  passing a client-supplied value through (Caddy: `header_up X-Forwarded-For {remote_host}`;
  nginx: `proxy_set_header X-Forwarded-For $remote_addr;`). Otherwise clients can pick their own
  rate-limit identity.
- Run a **single** API process: rate limits, the pose queue and the in-flight `locate` set live
  in process memory. For multiple workers/instances, replace them with a shared limiter (e.g.
  Redis) — not implemented yet.
- **Must** set `TN_CORS_ORIGINS` to the production frontend origin.
- Provide `NEBIUS_API_KEY` from the platform's secret manager. `locate` calls the VLM at most twice
  per photo (a successful answer is cached; a failure may be retried once, after which the user is
  told to place the pin manually).
- Put `data/dem/` (~220 MB), `data/ortho/` (~360 MB, memory-mapped) and `data/cache/` on a
  persistent volume; `data/uploads/` may be
  ephemeral (cleaned according to `TN_UPLOAD_TTL_HOURS`).

## Security notes

- Abuse limits (per-IP rate limits, pose/locate queues, `locate` call cache) are in-memory and
  apply to **one process only**; they reset on restart and are not shared across workers.
- Uploads are checked by content (JPEG/PNG/TIFF via Pillow), capped at 20 MB / 60 MP, re-encoded
  as JPEG, stored under random ids and deleted after `TN_UPLOAD_TTL_HOURS`.
- Pillow advisory GHSA-rr9w-vmjp-9cg9 affects `PIL.ImageMath`, which this project does not use;
  no fixed release was available at the time of writing (installed: Pillow 13.0.0). Upgrade when
  a fix ships.
- `NEBIUS_API_KEY` is read from the environment only; never commit it.

## Data & attribution

Full details are in [NOTICE](NOTICE).

- **Photos**: McKeon, L.A., Fagre, D.B., Peitzsch, E.H. (2021), *Glaciers of Glacier National Park
  Repeat Photography Collection*, USGS data release, [doi:10.5066/P9CQDA7S](https://doi.org/10.5066/P9CQDA7S).
  Per-photo photographer/archive credit is in the `credit` field; `rights_url`/`source_url` link to
  the ScienceBase item page. Some historic photos in this collection come from other archives.
- **Library of Congress photo**: the `jackson_1941_2019` historic photo is by Marion Post Wolcott
  (August 1941), [LoC item 2017807470](https://www.loc.gov/item/2017807470/) (fsa 8c15403);
  rights advisory "No known restrictions" (FSA/OWI negatives are public domain). Credit line:
  Library of Congress, Prints & Photographs Division, Farm Security Administration/Office of War
  Information Black-and-White Negatives.
- **Photo rights still to be verified**:
  - `chaney_1911_2005` (and the other items) — `rights_url` used to point only to the general USGS
    policy page; it now points to the item page, but the per-photo rights statements on those pages
    have not been checked one by one.
- **DEM**: USGS 3D Elevation Program (3DEP) 1/3 arc-second, U.S. public domain.
  Copernicus GLO-30 © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018, provided
  under COPERNICUS by the European Union and ESA (used for the far field).
- **Peak names**: USGS Geographic Names Information System (GNIS), U.S. public domain.
- **Glacier outlines** (retreat reference 2015, sanity check 1966): Fagre, D.B., McKeon, L.A.,
  Dick, K.A., Fountain, A.G. (2017), *Glacier margin time series (1966, 1998, 2005, 2015) of the
  named glaciers of Glacier National Park*, USGS data release,
  [doi:10.5066/F7P26WB1](https://doi.org/10.5066/F7P26WB1), CC0.
- **Imagery** ("today" render): USDA NAIP 2021 (public domain), Cloud-Optimized GeoTIFFs from
  the Microsoft Planetary Computer NAIP collection (item ids in `data/ortho/index.json`).

## License

Code: [Apache-2.0](LICENSE). Data remains under the terms of each source (see above).
