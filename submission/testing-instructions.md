# Testing instructions (for judges)

**Hosted demo:** `[TODO URL hosted]` (if not set, run locally below — free, no usage limits).

Requirements: [uv](https://docs.astral.sh/uv/), Python 3.12/3.13, Node + pnpm (`pnpm@11.7.0`), network access for the one-time DEM download.

## 1. Pipeline and data
```bash
cd pipeline && uv sync --python 3.13
# Local DEM (~220 MB, git-ignored). Either copy it from the spike repo (data/dem) or rebuild it:
uv run python -m thennow.dem --dem-dir ../data/dem LAT,LON [LAT,LON ...]   # station coordinates (downloads 3DEP/Copernicus)
uv run pytest -q
```
The sample gallery (`data/gallery`, `data/margins`, `data/peaks.csv`) is committed, so the six gallery pages work without rebuilding. The NAIP ortho (~360 MB) is optional (`uv run python ../scripts/build_ortho.py`); without it renders use neutral hillshade.

## 2. API
```bash
cd api && uv sync --python 3.13 && uv run pytest -q
uv run uvicorn tnapi.main:app --port 8000
curl localhost:8000/api/gallery
```

## 3. Web app
```bash
cd web && pnpm install
pnpm dev            # http://localhost:3000, calls http://localhost:8000
```
Leave `NEXT_PUBLIC_USE_MOCK` unset (the mock mode uses demo data and shows a banner).

## 4. Nebius Token Factory (optional, enables the VLM steps)
```bash
export NEBIUS_API_KEY=...        # your own key; never commit it
export NEBIUS_MODEL=nvidia/Nemotron-3.5-Super-VL   # default; [TODO confirm model ID]
```
Without a key, `locate` and `ice-front` return `status: "skipped"`; upload, pose, clicks, render and retreat still work.

## What to try
1. `/` → open a gallery glacier (e.g. Chaney): slider, skyline overlay, retreat 408 m.
2. `/try` → upload one of the gallery "then" photos (`data/gallery/img/`), drop the pin near the station on the map.
3. If the pose is `needs_click`, pick a peak from the list and click its summit.
4. Check the "today" render, trace the ice front (or accept the VLM suggestion with a key), press **Measure retreat**.

Notes: uploads JPEG/PNG/TIFF ≤ 20 MB, Glacier National Park only (DEM coverage); per-IP rate limits are configurable (`TN_RATE_*` in README) — raise them for local testing. Evaluation: `docs/evaluation.md`.
