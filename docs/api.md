# Then & Now API

Dev base URL: `http://localhost:8000`. CORS: `http://localhost:3000` (change via env `TN_CORS_ORIGINS`, comma-separated).
Interactive OpenAPI: `/docs`. Real response examples: [`docs/examples/`](examples/).

Conventions:

- **Pixels** `[x, y]` are always in the photo's **original** size (`width`×`height` from the upload/gallery), origin top-left. The frontend must scale them to the display size itself.
- **Angles** are in degrees. `yaw` = viewing azimuth, clockwise from UTM zone 12N grid north (EPSG:32612, < 1° from true north in Glacier NP); `pitch` positive up; `roll` positive = clockwise; `fov_deg` = horizontal field of view. Pinhole camera, principal point at the image center.
- **Errors**: `{"detail": "..."}` with standard FastAPI HTTP status codes (body/path validation → 422 with `detail` as a list). `detail` messages are in English and contain no internal details (paths, exception names); unexpected errors → `500 {"detail": "Internal server error"}`.
- **Usage limits** (per client IP — taken from `X-Forwarded-For` only behind a trusted proxy, `TN_TRUST_PROXY` — 60 s sliding window, values via env — see README): upload, `pose` + `pose/clicks` (one shared quota), `retreat` (own quota; shares the pose queue but never takes its last running slot), `pose/stability` (own quota; same slot rule as `retreat`), `render` (own quota and own queue), and `locate`. Exceeding a quota, or a full pose/render/locate queue → `429` with a `Retry-After` header (seconds).
- Image URLs (`then_url`, `image_url`, `overlay_url`, …) are absolute, built from the request host.

## Endpoints

### `GET /api/health`
→ `200 {"ok": true}`

### `GET /api/gallery`
Precomputed sample gallery (≥ 6 Glacier NP glacier photo pairs from the USGS Repeat Photography collection; rights per item via `credit`/`rights_url`).

```json
[{"id": "chaney_1911_2005", "glacier": "Chaney Glacier", "year_then": 1911, "year_now": 2005,
  "then_url": "http://localhost:8000/files/gallery/img/chaney_1911_2005_then.jpg",
  "now_url": "http://localhost:8000/files/gallery/img/chaney_1911_2005_now.jpg",
  "credit": "Then: MR Campbell (1911, USGS Photographic Library); Now: …",
  "rights_url": "https://www.sciencebase.gov/catalog/item/5d3f4174e4b01d82ce8d92c2",
  "source_url": "https://www.sciencebase.gov/catalog/item/5d3f4174e4b01d82ce8d92c2",
  "station": {"lat": 48.858589, "lon": -113.828848}}]
```
`credit` and `rights_url` are always present (items without attribution are not listed). `rights_url` = archive item page that states the rights; `source_url` (`string | null`) = link to the original archive item. Both are always `http(s)://` URLs: an item with an invalid `rights_url` is not listed, an invalid `source_url` is returned as `null`.
Example: [`gallery.json`](examples/gallery.json).

### `GET /api/gallery/{id}`
Gallery item + `pose` (PoseResult for the "then" photo) + `retreat` (RetreatResult, or `null` when the item has no ice-front annotation) + `render` (RenderResult of the precomputed "today" view, or `null`; URLs under `/files/gallery/render/`). `404` if the id does not exist. Example: [`gallery_detail.json`](examples/gallery_detail.json).

### `POST /api/photos`
`multipart/form-data`: `file` (required; JPEG/PNG/TIFF, ≤ 20 MB, ≤ 60 MP), `caption` (optional, ≤ 2000 characters; used by `locate`).
The format is checked from the file contents, not the extension. Stored as an upright RGB JPEG (EXIF orientation applied).

→ `201 {"photo_id": "<32 hex>", "width": 1260, "height": 894, "image_url": "…/api/photos/<id>/image"}`
Errors: `413` (> 20 MB / resolution too large), `415` (not JPEG/PNG/TIFF, or corrupt), `422` (empty/too small file, missing field), `429` (upload quota).
Uploads are deleted automatically after the TTL (default 24 h) — an old `photo_id` then returns `404`.
Example: [`photo_upload.json`](examples/photo_upload.json).

### `GET /api/photos/{photo_id}/image` · `GET /api/photos/{photo_id}/overlay.png`
Stored image / overlay of the latest pose (green = photo skyline, red = DEM skyline, yellow = peaks). `404` if not available yet.

### `POST /api/photos/{photo_id}/locate`
Guesses the camera location with a VLM (Nebius Token Factory; model from env `NEBIUS_MODEL`, default `nvidia/Nemotron-3.5-Super-VL`). No body.

```json
{"status": "ok", "lat": 48.76, "lon": -113.73, "radius_km": 5.0, "place_names": ["Grinnell Glacier"], "confidence": 0.6}
```
Without env `NEBIUS_API_KEY` → `{"status": "skipped", "lat": null, "lon": null, "radius_km": null, "place_names": [], "confidence": null}` ([`locate_skipped.json`](examples/locate_skipped.json)); `skipped` is not cached.
The VLM is called **at most twice per photo**: a successful answer is cached permanently and returned on later calls without calling the VLM again; a failed call may be retried once.
Errors: `404` photo not found; `502` VLM call failed / invalid answer — after the first failure the message suggests retrying once or placing the pin manually, after the second failure it is final for that photo and suggests placing the camera pin on the map manually; `429` (quota, all VLM slots busy, a lookup for the same photo is already running, or the server's daily VLM budget `TN_VLM_DAILY_BUDGET` is used up — `Retry-After` = seconds until the next UTC midnight).

### `POST /api/photos/{photo_id}/ice-front`
Suggests the **foot of the ice front** (terminus) in the photo with the VLM (Nebius Token Factory, same model/key as `/locate`). No body. The suggestion is only a starting point: the user edits it and sends their own polyline as `ice_front_px` to `/retreat`. Web flow: pose → render → suggestion → edit → "Measure retreat".

How it works: the model sees the photo (longest side ≤ 1568 px) on a 0–1000 grid (x left→right, y top→bottom) and answers `{visible, points (4–12, left→right), confidence, note}`. The answer is validated strictly (JSON object, 4–12 `[x, y]` number pairs in 0–1000, x strictly increasing, finite, confidence 0–1; `note` stripped of control characters and `<>`, ≤ 200 chars); each point is then moved vertically to the strongest image edge within ±3 % of the photo height. An invalid answer is retried once within the same request; a failed call (network/API error or timeout, 30 s per call, no SDK retries, 45 s per request in total) ends the request with `failed`.

→ `200` IceFrontOut (every status is `200`; anything other than `ok` → let the user draw the front by hand):

| Field | Type | Description |
|---|---|---|
| `status` | `"ok" \| "not_visible" \| "invalid" \| "failed" \| "skipped"` | `ok` suggestion available; `not_visible` the model sees no ice front; `invalid` the answer(s) failed validation; `failed` the VLM call failed (network/API/timeout) — see `retry_allowed`; `skipped` no suggestion attempted: no `NEBIUS_API_KEY` on the server or the daily VLM budget is used up (see `reason`; manual drawing only, no heuristic fallback) |
| `points_px` | `[[x, y]]` | 4–12 original-size pixels (floats, inside the photo), left to right, snapped; empty unless `ok`. Usable as-is (or edited) for `/retreat` `ice_front_px` |
| `points_norm` | `[[x, y]]` | the model's points on the 0–1000 grid (before snapping); empty unless `ok` |
| `width`, `height` | integer | photo size the pixels refer to |
| `confidence` | number 0–1 \| null | model's own confidence (`ok`/`not_visible`) |
| `note` | string \| null | short model remark, sanitised plain text (≤ 200 chars) — render as text, never as HTML |
| `model` | string \| null | VLM model id (`null` when `skipped`) |
| `vlm_calls` | integer | VLM calls spent on this photo so far (0–2, across all requests) |
| `reason` | `"no_api_key" \| "vlm_budget_exhausted" \| "photo_limit_reached" \| null` | why there is no suggestion: `skipped` → `no_api_key` / `vlm_budget_exhausted`; `failed` after both calls of the photo are spent → `photo_limit_reached`; otherwise `null` |
| `retry_allowed` | boolean | `true` when calling again may give a new answer ("Ask again"): `failed` with a call left for this photo, or `skipped` because of the daily budget (next UTC day) |
| `auto_suggest` | boolean | `true` when the offline evaluation gate passed (`data/eval/ice_front_gate.json`, written by `scripts/eval_ice_front.py`): the web may show the suggestion right away; `false` → show it only on request ("Suggest ice front") |

Caching/limits: at most **2 VLM calls per photo** in total — every call is counted in the upload's `meta.json` (`ice_front_calls`, updated under a per-photo file lock, so parallel requests cannot exceed it) before it is made. `ok`, `not_visible` and `invalid` are cached and returned on later calls without calling the VLM; `failed` and `skipped` are not cached, so "Ask again" makes a new call while the photo still has one left (after that → `failed` + `photo_limit_reached`). Global cap: `TN_VLM_DAILY_BUDGET` VLM calls per UTC day for `/locate` and `/ice-front` together (default 300, `0` = no cap; counted per server process); when used up → `skipped` + `vlm_budget_exhausted`. Shares the VLM concurrency with `/locate` (`TN_LOCATE_CONCURRENCY`, no queue) but has its own quota `TN_RATE_ICE_FRONT_PER_MIN` (default 6/min/IP).
Errors: `404` photo not found, `422` malformed photo id, `429` (quota, all VLM slots busy, or a suggestion for the same photo is already running; `Retry-After`).
Examples: [`ice_front_ok.json`](examples/ice_front_ok.json) (illustrative values), [`ice_front_skipped.json`](examples/ice_front_skipped.json).

Evaluation gate: `cd pipeline && uv run python ../scripts/eval_ice_front.py` compares the suggestions for the six annotated gallery photos with the agent annotations (`data/annotations/`): an item passes with Chamfer distance ≤ 2 % of the image diagonal and |Δretreat| ≤ 100 m; `auto_suggest_enabled` when ≥ 60 % pass. Without a key it prints `{"status": "skipped", …}`, exits 0 and leaves the gate file untouched.

### `POST /api/photos/{photo_id}/pose`
Body `{"lat": number, "lon": number}` = camera position (user pin). Synchronous (~5–10 s; 60 s compute timeout → `504`; queue time is not counted). At most 2 poses run concurrently + 4 queued; beyond that → `429` + `Retry-After`.

→ PoseResult with `status` `"auto"` (confidence ≥ threshold) or `"needs_click"`.
Errors: `404` photo, `422` location outside DEM coverage / no skyline detected, `429` quota/queue full, `503` pose service unavailable (e.g. DEM data not installed), `504` timeout.
Examples: [`pose_auto.json`](examples/pose_auto.json), [`pose_needs_click.json`](examples/pose_needs_click.json).

### `POST /api/photos/{photo_id}/pose/clicks`
Body:
```json
{"lat": 48.612144, "lon": -113.637325,
 "clicks": [{"px": [95.0, 6.3], "peak_id": "768995"}, {"px": [1003.0, 48.0], "peak_id": "772780"}]}
```
`clicks` has 1–3 items with distinct `peak_id`s taken from `peaks[].id` of a previous pose response; `px` = original-size pixel where that peak appears in the photo (finite, ≥ 0, inside the photo). `lat`/`lon` must be finite and within −90..90 / −180..180; `NaN`/`Infinity` → `422`.
- 1 click: every top-k candidate is aligned to the click and refined (skyline + click); the lowest joint cost wins.
- 2–3 clicks: a pinhole camera (yaw/pitch/roll/FoV) is fitted to the clicks, then refined on skyline + clicks.

→ PoseResult `status: "clicked"`. Errors `422`: click outside the photo, unknown/duplicate `peak_id`, wrong number of clicks. Queue/quota/timeout limits are the same as `/pose`.
Example: [`pose_clicks_request.json`](examples/pose_clicks_request.json) → [`pose_clicked.json`](examples/pose_clicked.json).

### `POST /api/photos/{photo_id}/pose/stability`
**Pin-stability guard.** A map pin is rarely better than ~100 m, and with a wrong pin the skyline search can still return a confident but wrong `auto` pose (evaluation: Chaney with the pin 250 m off reported 686 m retreat instead of ~408 m). This call re-runs the automatic pose at the pin and **100 m N/E/S/W** of it. Body = same as `/pose`: `{"lat": number, "lon": number}`.

Rule (`pin_unstable`): fewer than 2 of the 4 jittered pins give a pose (top-1, whatever its status) whose yaw lies within `yaw_tol_deg` of the pin pose, where `yaw_tol_deg` = expected parallax of a 100 m move (`parallax_deg`, from the median distance of the DEM skyline in the frame) + 1° → an `auto` pose is downgraded to `needs_click`. A `needs_click` pose gets no flag (it already asks for clicks). Evaluation (in-sample, `docs/evaluation.md` § 3b): wrong GT auto poses caught 2/2, correct ones downgraded 1/9.

Web flow: after a `/pose` answer with `status: "auto"` call this endpoint (show "checking the pin…", ~10–30 s); when `status` comes back `needs_click` (`guard_reason: "pin_unstable"`) switch to the click UI exactly as for a `needs_click` pose. The result is **cached per photo and snapped pin** (50 m grid, `meta.json`, at most 4 pins per photo, deleted with the upload); afterwards `/pose` for the same pin returns `needs_click` + `guard_flags: ["pin_unstable"]` directly and `/retreat` uses it. Moving the pin to another 50 m cell needs a new call. Gallery items are never checked (surveyed USGS stations).

Limits: own gate, separate from the pose queue and from `/retreat` (1 check running + `TN_STABILITY_MAX_QUEUE` waiting, default 1; beyond → `429 "Pose service is busy; retry shortly"`), own quota (`TN_RATE_STABILITY_PER_MIN`, default 2/min/IP; cached answers count too), timeout `TN_STABILITY_TIMEOUT_S` (default 90 s → `504 "Pin stability check exceeded … s"`; the check keeps running and its result is still cached, so a repeated call is answered from the cache), `TN_STABILITY_WORKERS` threads for the 4 jittered pins (default 2). Compute quotas (cached answers are free): at most `TN_STABILITY_MAX_PER_PHOTO` computed checks per photo (default 3, `meta.json` counter) → `429 "Pin stability check limit for this photo reached (3 checks); …"` (`Retry-After` = upload lifetime), and `TN_STABILITY_DAILY_BUDGET` per UTC day for the server process (default 200, `0` = off) → `429 "Daily pin stability check budget is used up; …"`. Concurrent calls for the same photo and snapped pin run one computation: the others wait for it and get its result with `cached: true`.

→ `200` StabilityResult:

| Field | Type | Description |
|---|---|---|
| `jitter_m` | number | `100` |
| `nominal` | `{status: "auto" \| "needs_click", confidence, pose}` | the automatic pose at the pin (same as `/pose`) |
| `jitters` | `[{bearing, lat, lon, status, confidence, pose, error}]` | 4 items, `bearing` 0/90/180/270 (N/E/S/W); `status`/`confidence`/`pose` `null` with `error` when that pin gave no pose (e.g. outside the DEM) |
| `n_agree` | integer | jittered pins whose pose yaw is within `yaw_tol_deg` of the pin pose |
| `n_auto`, `n_jitters` | integer | jittered pins whose pose is `auto` (informational) / total (4) |
| `yaw_spread_deg` | number \| null | largest yaw difference between a jittered pose and the pin pose (informational; one outlier pin is tolerated) |
| `parallax_deg`, `yaw_tol_deg` | number | expected yaw change of a 100 m move; tolerance = `parallax_deg` + 1 |
| `stable` | boolean | `n_agree ≥ 2` |
| `status` | `"auto" \| "needs_click"` | status of the pin pose **after** the guard: `auto` only when `nominal.status` is `auto` and `stable` |
| `guard_flags`, `guard_reason` | `["pin_unstable"]` / `"pin_unstable"`, or `[]` / `null` | |
| `cached` | boolean | served from the per-photo cache |

Errors: as `/pose` (`404`, `422` outside DEM / no skyline, `429`, `503`, `504`).
Example: [`pose_stability.json`](examples/pose_stability.json) (Swiftcurrent 1911 with the pin 250 m off, body `{"lat": 48.77844, "lon": -113.756096}`: confident `auto` pose, only 1 of 4 jittered poses agrees → `needs_click`; without the guard this pin reported 661 m instead of 286 m). Measured ≈ 20 s with 2 workers on an idle CPU.

### `POST /api/photos/{photo_id}/retreat`
Glacier retreat since the photo, in metres, against the USGS **2015** glacier outline. Body:
```json
{"lat": 48.870185, "lon": -113.835122,
 "pose": {"yaw": 257.702, "pitch": -0.445, "roll": 4.042, "fov_deg": 33.996},
 "pose_status": "auto",
 "ice_front_px": [[399, 588], [473, 651], [546, 688], [620, 693], [714, 672], [819, 641]]}
```
- `lat`/`lon`: the same station as the pose call. `pose`: `pose` from a previous `/pose` or `/pose/clicks` answer (finite; pitch/roll within ±45°, `fov_deg` 1–120).
- `pose_status` (required): the `status` of that same answer — `"auto"`, `"clicked"` or `"needs_click"`. Only `needs_click` counts as unconfirmed → qualitative answer (`pose_unconfirmed`, direction `unknown`).
- `ice_front_px`: 2–50 original-size pixels tracing the **foot of the ice front** (terminus) in the photo, left to right; finite, inside the photo (`0 ≤ x < width`, `0 ≤ y < height`; floats allowed). Drawn by the user, optionally starting from the `/ice-front` suggestion (`points_px`).
- Station pins are snapped to a 50 m UTM grid (same as `/pose`), so pins a few metres apart give the same answer.

How it is computed: the front is resampled to 40 points and each is raycast from the camera onto the DEM (rays with no hit, < 3° incidence or > 15 km are invalid; hits inside the 2015 outline are not measurable). The reference is the 2015 outline of the glacier nearest to most then-front points; it is reported in `reference_glacier` together with the warning `reference_glacier_inferred` (an upload carries no glacier name). When that outline is more than 3 km from the then-front the answer is qualitative (`reference_ambiguous`). Retreat = median distance of the then-front points to that outline. Uncertainty from 200 Monte Carlo samples (fixed seed, so repeated calls give the same answer) of pose (σ yaw 0.5°, pitch 0.3°, roll 0.5°, FoV 3 %), station position (σ 30 m) and a 0–30 m raised surface (old ice above today's DEM), weighted by the skyline fit; each side of the interval is at least the unweighted spread from yaw ± 0.5° and pitch ± 0.3° and at least 10 m (one DEM cell).

Margin geometry (additive fields, nominal pose): down-glacier = mean downhill direction of the DEM inside the reference outline. Per ray the retreat direction runs from the nearest outline point to the then-front point. `margin_geometry` is `terminus` when ≥ 50 % of the rays retreat within 45° of down-glacier **and** the traced edge runs across the flow (`front_flow_angle_deg` > 45°); otherwise `lateral`. Example: Grinnell 1920 (gallery) traces the north-east side of the former tongue (angle 19°) → `lateral`, so its 424 m is not comparable with literature terminus retreat.

Limits: same queue as `/pose` (2 running + 4 queued → `429`), but retreat may occupy at most one of the running slots so a pose request is never blocked by retreats alone; its own quota (`TN_RATE_RETREAT_PER_MIN`, default 4/min/IP) and timeout (`TN_RETREAT_TIMEOUT_S`, default 15 s → `504 "Retreat measurement exceeded … s"`); typically 1–4 s. Requests that run the pin-sensitivity check (4 extra nominal retreats at the jittered pins, possibly uncached DEM panoramas) use `TN_RETREAT_GUARD_TIMEOUT_S` (default 45 s) instead, but only when the server itself recorded that state for the snapped pin: `pose_status: "clicked"` after a `/pose/clicks` answer with `status: "clicked"` for this photo and pin, or `"auto"` with a cached `/pose/stability` result. A client sending `"clicked"` without such a `/pose/clicks` call is still measured with the click logic but within `TN_RETREAT_TIMEOUT_S`; same `504` message.

→ `200` RetreatResult:

| Field | Type | Description |
|---|---|---|
| `status` | `"measured" \| "qualitative"` | `qualitative` when the half-interval > 100 m, < 60 % of the rays are measurable, the pose is unconfirmed, or the reference outline is ambiguous |
| `direction` | `"retreated" \| "unknown"` | `retreated` when most rays that hit the ground land outside the 2015 outline; always `unknown` for `pose_unconfirmed` and `reference_ambiguous` |
| `retreat_m` | integer \| null | median retreat (m); `null` when qualitative |
| `minus_m`, `plus_m` | integer \| null | median − p16 and p84 − median (m); `null` when qualitative |
| `reference_year` | integer | `2015` (year of the modern outline) |
| `reference_glacier` | string \| null | name of the 2015 outline measured against (gallery: the item's glacier; uploads: inferred) |
| `front_then` | `[{lat, lon}]` | then-front on the ground for the given pose (valid rays only; may be empty) |
| `valid_fraction` | number 0–1 | share of the front rays that could be measured |
| `terminus_point_m` | integer \| null | distance (m, nominal pose, no interval) of the most down-glacier then-front point to the outline; `null` when qualitative or no flow direction |
| `p90_m` | integer \| null | 90th percentile of the per-ray distances (m, nominal pose); `null` when qualitative |
| `margin_geometry` | `"terminus" \| "lateral" \| null` | `lateral` when the traced edge is the side of the glacier (runs along the flow, or lies beside/up the glacier) — the retreat then measures lateral shrinkage, not terminus retreat; `null` without measurable rays or a usable surface slope |
| `flow_alignment` | number 0–1 \| null | share of measurable rays whose retreat direction lies within 45° of down-glacier |
| `front_flow_angle_deg` | integer \| null | angle between the traced edge (principal axis of the then-front points) and the flow: 90 = across (terminus), 0 = along (lateral); `null` when the front spans < 50 m |
| `reason` | `"uncertainty_too_large" \| "too_few_valid_rays" \| "pose_unconfirmed" \| "reference_ambiguous" \| "pin_sensitive" \| "front_inside_1966" \| null` | why the answer is qualitative (`pin_sensitive`, `front_inside_1966`: pin-stability guard, below) |
| `warnings` | `[string]` | `reference_glacier_inferred` (uploads), or sanity notes: then-front inside the **1966** outline, or the named 2015 outline > 3 km away |
| `guard_flags` | `[GuardFlag]` | raised guard rules (additive, may be empty): `pin_unstable`, `front_inside_1966`, `retreat_pin_sensitive` |
| `guard_reason` | GuardFlag \| null | first flag in that order (the one that decided) |
| `guard_checked` | boolean | `false` only for an `auto` pose from a user pin without a prior `/pose/stability` call for this pin: the number is measured but **not pin-checked** — the web should run `/pose/stability` first (or label the number "pin not checked") |

**Pin-stability guard in `/retreat`.** The retreat call never runs the ~30 s stability check itself (it would exceed the retreat timeout); it uses the cached `/pose/stability` result of the same snapped pin:
- `pin_unstable` (cached, pose `auto`) → the pose counts as unconfirmed → `qualitative`, `reason: "pose_unconfirmed"`, `direction: "unknown"`.
- `retreat_pin_sensitive`: the **median** relative difference between the nominal retreat (no Monte Carlo) from the 4 jittered pins and the nominal retreat at the pin exceeds 15 % (a jittered pin where it cannot be measured counts as infinitely different) → `qualitative`, `reason: "pin_sensitive"` (`direction` kept). Example: Chaney with the pin 250 m off (686 m and 655 m instead of 408 m) passes the pose rule but is caught here. Jittered poses: `auto` → the jittered poses of the stability check; `clicked` → the request pose held fixed (the clicks were made for this pin; adds ≈ 4 DEM panoramas, a few seconds, on the first call); `needs_click` → not checked.
- `front_inside_1966` (any station): more than 50 % of the then-front points lie inside the **1966** outline (an older front should lie outside it) → `qualitative`, `reason: "front_inside_1966"`, `direction: "unknown"`.
Gallery items use the surveyed USGS station (`official_station`): no jitter, only `front_inside_1966` applies (no gallery item reaches it, max 18 %), so their numbers are unchanged.

Errors: `404` photo, `422` invalid body / point outside the photo / station outside the DEM / no skyline detected, `429` quota/queue full, `503` service unavailable (DEM or glacier outlines not installed), `504` timeout.
Examples: [`retreat_request.json`](examples/retreat_request.json) → [`retreat_measured.json`](examples/retreat_measured.json), [`retreat_qualitative.json`](examples/retreat_qualitative.json).

### `POST /api/photos/{photo_id}/render`
Synthetic **"today"** view from the camera pose of the photo: the modern DEM seen through the same pinhole camera, draped with **USDA NAIP 2021** orthoimagery (5 m) and hillshade, with distance haze and a sky gradient. The **USGS 2015 glacier outline** is returned as a separate transparent PNG (hidden where terrain occludes it), so the frontend can toggle it. Body:
```json
{"lat": 48.749657, "lon": -113.709916,
 "pose": {"yaw": 306.579, "pitch": -2.682, "roll": -2.017, "fov_deg": 39.091}}
```
- `lat`/`lon`: the same station as the pose call (snapped to the 50 m grid). `pose`: `pose` from a previous `/pose` or `/pose/clicks` answer (same validation as `/retreat`).
- Rendering: one ray per pixel at 640 px width (terrain up to 30 km; farther ground uses the panorama skyline distance for haze), upscaled to the output size = photo size, scaled down proportionally when its longest side exceeds `TN_RENDER_MAX_SIDE` (default 4000 px); render and outline always have the same size and stay aligned with the photo when stretched to it. Deterministic. Typically 2–3 s on CPU.
- One render per photo: a new call overwrites `render.jpg`/`render_outline.png`; both are deleted with the upload (TTL).

Limits: own queue (`TN_RENDER_CONCURRENCY` running + `TN_RENDER_MAX_QUEUE` waiting, default 1 + 2 → `429`; it does not take pose slots), own quota (`TN_RATE_RENDER_PER_MIN`, default 3/min/IP) and timeout (`TN_RENDER_TIMEOUT_S`, default 30 s → `504 "Render exceeded … s"`).

→ `200` RenderResult:

| Field | Type | Description |
|---|---|---|
| `render_url` | string | JPEG, `width`×`height` (uploads: `?v=` for cache-busting) |
| `outline_url` | string | transparent PNG, `width`×`height`: visible parts of the 2015 USGS glacier outlines (cyan with a dark halo; hidden behind nearer terrain) |
| `width`, `height` | integer | output size: the photo size, or scaled down to `TN_RENDER_MAX_SIDE` on the longest side |
| `imagery` | `{source: "NAIP" \| "hillshade", year: 2021 \| null, coverage: number}` | `coverage` = fraction (0..1) of the rendered terrain pixels draped with NAIP; the rest is neutral shaded relief (beyond the ≈ 10 km near-field DEM areas, in Canada, or everywhere when the NAIP cache is not installed). `source` is `NAIP` (with `year` 2021) when `coverage` > 0, otherwise `hillshade` with `year: null` and `coverage: 0` |
| `alignment` | `{sky_iou: number \| null, coverage: number, method: "global_masked", sky_iou_median: number \| null}` | agreement of the render sky with the photo sky. `sky_iou` = global IoU (Σ intersection / Σ union) over the photo columns with a detected skyline that pass the outlier mask (short runs bounded by sudden skyline jumps, e.g. caption boxes, are dropped; the mask uses only the photo). `coverage` = fraction (0..1) of the photo columns that entered `sky_iou`. `sky_iou_median` = median per-column IoU, informational only. `sky_iou` is `null` when too little skyline was detected |

Errors: `404` photo, `422` invalid body / station outside the DEM, `429` quota/queue full, `503` render service unavailable (DEM or glacier outlines not installed), `504` timeout.
Example: [`render.json`](examples/render.json).

### `GET /api/photos/{photo_id}/render.jpg` · `GET /api/photos/{photo_id}/render_outline.png`
Latest render / outline of the photo (`image/jpeg` / `image/png`, `X-Content-Type-Options: nosniff`, `Cache-Control: no-store`). `404` if not rendered yet.

## PoseResult

| Field | Type | Description |
|---|---|---|
| `status` | `"auto" \| "needs_click" \| "clicked"` | `auto` only when `confidence ≥ threshold` |
| `confidence` | number 0–1 | fraction of photo skyline columns that match the DEM skyline (residual ≤ 0.25 px @ 60° FoV) |
| `threshold` | number | frozen threshold `0.4376` (90 % precision proxy, frozen 2026-12-25) |
| `pose` | `{yaw, pitch, roll, fov_deg}` | selected pose (top-1 or click result) |
| `candidates` | `[{id, yaw, pitch, roll, fov_deg, cost}]` | ≤ 5 automatic top-k candidates (`c0` = best), yaws ≥ 5° apart |
| `skyline_px` | `[[x, y]]` | skyline detected in the photo (valid columns, ≤ 400 points) |
| `dem_skyline_px` | `[[x, y]]` | DEM skyline projected with `pose` (sorted by x, ≤ 600 points; y may fall outside the photo) |
| `peaks` | `[{id, name, lat, lon, elev_m, px}]` | GNIS peaks visible from the station (≤ 25 km, not occluded by terrain) + unnamed skyline summits (`id` `sky-<bin>`, name `Skyline summit <az>°`) inside the pose/candidate frames; `px` = projection with `pose`, `null` when outside the frame. Sorted by azimuth |
| `overlay_url` | string | overlay PNG (uploads: `?v=` for cache-busting) |
| `guard_flags` | `["pin_unstable"]` \| `[]` | additive: `["pin_unstable"]` when a cached `/pose/stability` result for this pin downgraded the `auto` pose (`status` is then `needs_click`) |
| `guard_reason` | `"pin_unstable"` \| null | |

Note: `confidence` measures skyline agreement, not pose correctness. After clicks it can stay low even when the pose is right, e.g. when the detected photo skyline is jagged (see `pose_clicked.json`).
