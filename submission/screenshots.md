# Screenshots (7)

Run (from `README.md` and `web/README.md`; DEM data in `data/dem` is local and git-ignored):

```bash
cd api && uv sync --python 3.13 && uv run uvicorn tnapi.main:app --port 8000
cd web && pnpm install && pnpm dev           # http://localhost:3000, calls http://localhost:8000
# NEXT_PUBLIC_USE_MOCK must stay unset (mock = copyrighted demo photos, shows a "Demo data" banner)
# For Nebius screenshots only: NEBIUS_API_KEY=... [TODO after key]
```

| # | Page / state | Photo | Must be visible | How |
|---|---|---|---|---|
| 1 | `/` hero | Chaney 1911/2005 (hero compare) | Title "A century of ice, seen from one spot", compare slider mid-way, "Glacier National Park · USGS repeat photography" | Open `/` |
| 2 | `/` gallery grid | all 6 | Six cards incl. measured retreat (408/424/319/286 m) and qualitative ones; photo credits | Scroll to "gallery" section |
| 3 | `/g/chaney_1911_2005` detail | Chaney 1911 vs 2005 | Slider with synthetic "today" render, skyline overlay on, retreat panel "408 m (−18/+12)", map with dashed 1911 ice front, credit line (MR Campbell / K Milone, USGS) | Click Chaney card |
| 4 | `/g/jackson_1941_2019` | Jackson 1941 (Marion Post Wolcott / LoC) | Qualitative result ("retreated", no number) + LoC credit; shows honest degradation | Click Jackson card |
| 5 | `/try` upload + pin | A USGS gallery photo (e.g. Shepard 1913, from `data/gallery/img/`) | Uploaded photo, map with pin, caption field | `/try` → upload → pin |
| 6 | `/try` needs_click | A photo with `needs_click` (try Swiftcurrent 1900 modern or a USGS photo with an off pin) | Peak list + photo with one clicked summit | Continue pose step; click one peak |
| 7 | `/try` retreat step | Shepard 1913 | Ice-front polyline, "Measure retreat" button, RetreatPanel with metres + interval | After render: edit trace → "Measure retreat" |

Extra (only after key) — `[TODO after key]`:
- 5b: Locate step showing "Location suggested from the caption" with places + confidence (`LocateStep.tsx`).
- 7b: Ice-front suggestion with "model confidence" text (`RetreatStep.tsx`) + Nebius Token Factory dashboard showing the calls.

Use only the gallery photos credited in `NOTICE` (the mock API now uses the same USGS pairs). Remove personal data (local paths, API keys) from the browser window.
