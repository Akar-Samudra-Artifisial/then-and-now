# Then & Now — Devpost submission draft

> Draft. Items marked `[TODO ...]` must be filled in after the Nebius Token Factory key is available. Every technical claim is traced to a source in `claims.md` (not shown here on purpose).

## Title

**Then & Now — put a century-old glacier photo back into today's terrain**

## Tagline (≤200 chars)

Upload an old glacier photo; we recover the camera pose from the skyline and a terrain model, render today's view from the same spot, and measure the ice retreat in metres.

(176 characters)

## Inspiration

Repeat photography is one of the most persuasive records of climate change: the same mountain, the same angle, a hundred years apart. But making a *good* pair takes a photographer a day in the field, and most historic photos come with a vague caption at best ("Glacier seen from Logan Pass"). We wanted to do the hard part in software: take an old photograph, work out exactly where the camera stood and where it was pointing, show what that view looks like today, and put a number on how far the ice has retreated.

## What it does

1. **Upload** a historic glacier photo (Glacier National Park, Montana) and drop a pin where it was taken. Optionally, give a caption and let a vision-language model suggest the location. *(Nebius Token Factory — see note below.)*
2. **Automatic camera pose.** We detect the skyline in the photo and match it against a 360° skyline rendered from a digital elevation model at the pin. If the match is confident, the pose is accepted automatically. If it is not, the app asks for **one click on a peak** and refines the pose from that.
3. **"Today" view.** We render the terrain from the recovered camera pose (3DEP + Copernicus DEM, draped with 2021 NAIP imagery and 2015 USGS glacier outlines) and let you compare it with the old photo using a slider.
4. **Retreat in metres.** The ice front is suggested by a VLM *(Nebius)*, then you edit it. We raycast the traced front onto the terrain and measure its distance to the 2015 glacier outline, with a Monte-Carlo uncertainty interval. When the pose or geometry is not trustworthy, the app says so and gives a qualitative answer instead of a made-up number.

The sample gallery has six pairs of public-domain photos (USGS and Library of Congress). Four have a measured retreat: **Chaney 408 m, Grinnell 424 m (measured at the lateral margin), Shepard 319 m, Swiftcurrent 286 m**. Gem/Salamander and Jackson are reported qualitatively ("retreated") because the geometry did not support a number.

## How we built it

- **Pose from the skyline.** The photo skyline is found by dynamic programming on image gradients. A 360° skyline panorama is ray-marched (50 km) from the pinned station over a DEM (USGS 3DEP 10 m near field, Copernicus 30 m far field). We search the top-5 poses (FoV/roll grid + Nelder–Mead refinement). Confidence is the fraction of inlier skyline columns; auto-accept needs ≥ 0.4376.
- **Safety net: pin-stability guard.** The pin is the weak point (a pin 100 m off already breaks most poses). So we re-run the match from four jittered pins (100 m); if fewer than two agree, an "automatic" pose is downgraded to "click one peak".
- **Hybrid with clicks.** One click on a listed peak selects and refines a candidate; 2–3 clicks fit a pinhole camera.
- **Retreat measurement.** Ice-front pixels → rays → first DEM crossing (Earth curvature included) → median distance to the USGS 2015 outline. 200 Monte-Carlo samples over pose, station position and 0–30 m of ice surface height give the interval.
- **Nebius Token Factory.** All VLM calls (location from caption, ice-front suggestion) go through one client against the Nebius Token Factory OpenAI-compatible API, default model `nvidia/Nemotron-3.5-Super-VL` (configurable via `NEBIUS_MODEL`). Outputs are parsed strictly, validated, snapped to image gradients, rate-limited and budgeted. `[TODO after key: confirm the exact model id that was actually used in the demo and in the evaluation runs]`
- **Stack.** Python pipeline (`thennow`), FastAPI service (`tnapi`), Next.js + MapLibre frontend.

### Where Nebius Token Factory is used (for judges)

| Feature | Where in code | Status |
|---|---|---|
| Caption → camera location (`locate`) | `pipeline/src/thennow/locate.py`, `vlm.py` | Implemented; `[TODO after key: run once with a real key and record the result]` |
| Ice-front suggestion (`ice-front`) | `pipeline/src/thennow/icefront.py`, `vlm.py` | Implemented; `[TODO after key: run once with a real key and record the result]` |

**Honest status:** the integration is written and unit-tested against the API contract, but it has **not yet been run against a live Nebius key** (waiting for the promo code). Without a key the app returns `skipped` and every other path (pose, clicks, render, retreat) still works. `[TODO after key: replace this paragraph with "Run on <date> with model <id>", add a screenshot of the Nebius-powered step and the call count from the Token Factory dashboard.]`

## Challenges we ran into

- **Matching a skyline across 100 years.** Glaciers change, snow cover differs, scanned prints are low contrast. We kept the matcher to the skyline (which barely changes) and treat the ice itself as the thing to measure.
- **The pin matters more than anything.** With the pin 100 m off, only 32 % of poses stay within parallax + 1° and 56 % are grossly wrong (n = 108). We responded with the stability guard instead of hiding the problem.
- **Honest confidence.** The auto-accept rule was chosen for 90 % precision but measured 75 % (9/12). With the pin guard it is 8/9, but the 95 % interval is still 52–100 %. We report it with the interval, not as a bare percentage.
- **Ground truth.** We had no surveyed ground truth; we built 27 photos (20 independent pairs) with agent-visual control points and audited them with sky-IoU, which caught and removed one wrong label.

## Accomplishments that we're proud of

- A pose pipeline that **knows when to ask for help**: leave-one-pair-out cross-validation over 27 ground-truth photos gives **8/9 automatic poses correct with the guard** (without it 9/12), at ~33 % coverage (9/27). The confidence score separates right from wrong poses with an **AUROC of 0.86**. With simulated clicks the hybrid flow is correct on **76 % of photos at 1.24 clicks per photo**.
- Four gallery glaciers measured in metres (**286–424 m**) with ±10–38 m intervals, consistent with the USGS 1966 and 2015 outlines. Render-vs-photo sky IoU on the gallery: **0.916–0.995**.
- **Retreat answers degrade gracefully**: unstable pose, unmeasurable rays or a far-away reference outline turn the number into a qualitative statement.
- A public evaluation report (`docs/evaluation.md`) with a reproducible script, intervals and a limitations list.

## What we learned

- Photogrammetry is an *estimation + trust* problem, not only an estimation problem: the guard and the calibration work mattered as much as the matcher.
- With n = 9 accepted poses, even a perfect score cannot prove 80 % precision at the 95 % level (a lower bound of 66 % at 9/9). More ground truth, not a cleverer threshold, is the way forward.
- Small, well-validated VLM outputs (a location guess, a polyline the user can edit) fit better than asking a VLM for the measurement itself.

## Limitations (stated up front)

- **The ≥ 80 % lower-bound precision target was NOT achieved.** Best out-of-fold rule: 89 % (8/9), 95 % CI 52–100 %.
- 27 photos / 20 pairs; ground truth is agent-visual, not surveyed; simulated clicks are perfect, real users will do worse; the gallery is hand-picked; no external ground truth for retreat; coverage is Glacier National Park only.
- **Nebius-powered steps are not evaluated yet.** `[TODO after key: location error in km on the 27 GT photos; ice-front Chamfer distance and Δretreat vs annotations (scripts/eval_ice_front.py); fraction of suggestions that pass validation]`

## What's next

- Run and report the VLM locate and ice-front evaluations `[TODO after key]`; decide whether the ice-front suggestion is good enough to be pre-drawn automatically.
- More ground truth (human-annotated, more pairs) to tighten the confidence intervals and re-calibrate the threshold (a proposal of 0.3984 is documented, not applied).
- Real-user click study; other mountain ranges (needs DEM coverage per region).

## Built with

Python 3.13 · NumPy · SciPy · OpenCV · Rasterio · PyProj · Pillow · FastAPI · uvicorn · Next.js 16 · React 19 · TypeScript · Tailwind CSS 4 · MapLibre GL · **Nebius Token Factory** (OpenAI-compatible API; model `nvidia/Nemotron-3.5-Super-VL`, `[TODO after key: confirm]`) · USGS 3DEP · Copernicus DEM GLO-30 · USDA NAIP 2021 · USGS glacier margin time series · USGS GNIS.

## Credits

Historic and repeat photographs: USGS Repeat Photography Project (McKeon, Fagre, Peitzsch 2021, https://doi.org/10.5066/P9CQDA7S) and, for Jackson Glacier 1941, Marion Post Wolcott / Library of Congress, Prints & Photographs Division (FSA/OWI collection, no known restrictions). Full attributions in `NOTICE`.

## Built during the hackathon

The hackathon requires work that is new or significantly updated after 18 Dec 2026. The Then & Now spike (go/no-go on skyline matching) and this repository were created in December 2026; all files in the repo carry a 2026-12-25 timestamp, the repo has no git history and the changelog lists everything under "Unreleased". The pose engine, API, web app, Nebius integration, retreat measurement and the evaluation report were built for this submission. `[TODO: before submitting, check dates of the public repo's first commits and state them here]`

## Nebius & NVIDIA

- **Direct Token Factory use:** the backend calls the Nebius Token Factory inference API directly (`https://api.tokenfactory.nebius.com/v1/`, OpenAI-compatible client, no router or third-party provider). `[TODO after key: confirm with a real call + dashboard screenshot]`
- **NVIDIA bonus:** the default model is `nvidia/Nemotron-3.5-Super-VL` (configurable with `NEBIUS_MODEL`). `[TODO confirm model ID — the ID is not officially confirmed; check the Token Factory model list and update `NEBIUS_MODEL`/default in `vlm.py` if it differs]`. It is used for both VLM steps (locate and ice-front suggestion), `[TODO after key: show it is meaningful, e.g. fraction of suggestions accepted / Δretreat]`.

## Open source, testing and feedback

- **Repository:** https://github.com/Akar-Samudra-Artifisial/then-and-now. Licence at repo root: **Apache License 2.0** (`LICENSE`); data keeps the licences listed in `NOTICE`.
- **Try it:** `[TODO URL hosted]` — otherwise follow `submission/testing-instructions.md` (free, local, no usage limits).
- **Partner tools used:** Nebius Token Factory `[TODO tick the matching option in the Devpost form; NVIDIA Nemotron if confirmed]`.
- **Feedback on Nebius Token Factory:** `[TODO setelah memakai Token Factory: onboarding, latency, VLM image input, rate limits, docs, what was missing]`
- Submission locks at the deadline, 11 Mar 2027 12:00 PT.
