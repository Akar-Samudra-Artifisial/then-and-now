/** Wire types for the Then & Now API. Pixel coordinates are in ORIGINAL photo pixels. */

export type LatLon = { lat: number; lon: number };

/** [x, y] in original photo pixels. */
export type PixelPoint = [number, number];

export type GalleryItem = {
  id: string;
  glacier: string;
  year_then: number;
  year_now: number;
  then_url: string;
  now_url: string;
  credit: string;
  rights_url: string;
  /** Link to the original archive record; absent on older API builds. */
  source_url?: string | null;
  station: LatLon;
};

export type PoseStatus = "auto" | "needs_click" | "clicked";

export type CameraPose = {
  yaw: number;
  pitch: number;
  roll: number;
  fov_deg: number;
};

export type PoseCandidate = CameraPose & { id: string; cost: number };

export type Peak = {
  id: string;
  /** GNIS name, or "Skyline summit <az>°" for unnamed skyline peaks (`sky-<bin>`); may be empty/null. */
  name: string | null;
  lat: number;
  lon: number;
  elev_m: number;
  /** Projected position under the current pose; null when not in view. */
  px: PixelPoint | null;
};

/** Pin-stability guard rules (see docs/api.md, `/pose/stability`). */
export type GuardFlag = "pin_unstable" | "retreat_pin_sensitive" | "front_inside_1966";

export type PoseResult = {
  /** Additive: ["pin_unstable"] when a cached stability check downgraded an auto pose; absent on older builds. */
  guard_flags?: GuardFlag[];
  guard_reason?: GuardFlag | null;
  status: PoseStatus;
  confidence: number;
  threshold: number;
  pose: CameraPose;
  candidates: PoseCandidate[];
  skyline_px: PixelPoint[];
  dem_skyline_px: PixelPoint[];
  peaks: Peak[];
  overlay_url: string;
};

export type RetreatDirection = "retreated" | "unknown";

export type RetreatReason =
  | "uncertainty_too_large"
  | "too_few_valid_rays"
  | "pose_unconfirmed"
  | "reference_ambiguous"
  | "pin_sensitive"
  | "front_inside_1966";

export type StabilityJitter = {
  /** Degrees from grid north: 0 N, 90 E, 180 S, 270 W. */
  bearing: number;
  lat: number;
  lon: number;
  status: "auto" | "needs_click" | null;
  confidence: number | null;
  pose: CameraPose | null;
  error?: string | null;
};

/** `POST /api/photos/{photo_id}/pose/stability`: auto pose at the pin and 100 m N/E/S/W of it. */
export type StabilityResult = {
  jitter_m: number;
  nominal: { status: "auto" | "needs_click"; confidence: number; pose: CameraPose };
  jitters: StabilityJitter[];
  n_auto: number;
  n_agree: number;
  n_jitters: number;
  yaw_spread_deg: number | null;
  parallax_deg: number;
  yaw_tol_deg: number;
  stable: boolean;
  /** Pin pose status after the guard: `auto` only when the nominal pose is auto and stable. */
  status: "auto" | "needs_click";
  guard_flags: GuardFlag[];
  guard_reason: GuardFlag | null;
  cached?: boolean;
};

/** Machine-readable warning codes; other warnings are plain-English sanity notes. */
export type RetreatWarningCode = "reference_glacier_inferred";

type RetreatBase = {
  /** Always "unknown" for `pose_unconfirmed` and `reference_ambiguous`. */
  direction: RetreatDirection;
  /** Year of the modern glacier outline the front is measured against (2015). */
  reference_year: number;
  /** Name of the 2015 outline measured against (gallery: the item's glacier; uploads: inferred). */
  reference_glacier: string | null;
  /** Then-front on the ground (valid rays only; may be empty). */
  front_then: LatLon[];
  /** Share of front rays that could be measured, 0–1. */
  valid_fraction: number;
  /** Distance (m) of the most down-glacier then-front point to the outline; measured only. */
  terminus_point_m?: number | null;
  /** 90th percentile of the per-ray distances (m); measured only. */
  p90_m?: number | null;
  /** "lateral" when the traced edge is the side of the glacier, not its terminus. */
  margin_geometry?: "terminus" | "lateral" | null;
  /** Share of rays retreating down-glacier, 0–1. */
  flow_alignment?: number | null;
  /** Angle between the traced edge and the glacier flow (90 = across, 0 = along). */
  front_flow_angle_deg?: number | null;
  /** Additive pin-stability guard: raised rules; the first one is `guard_reason`. */
  guard_flags?: GuardFlag[];
  guard_reason?: GuardFlag | null;
  /** false → auto pose from a user pin without a prior stability check ("pin not checked"). */
  guard_checked?: boolean;
  warnings: string[];
};

export type RetreatMeasured = RetreatBase & {
  status: "measured";
  retreat_m: number;
  /** median − p16, metres. */
  minus_m: number;
  /** p84 − median, metres. */
  plus_m: number;
  reason: RetreatReason | null;
};

export type RetreatQualitative = RetreatBase & {
  status: "qualitative";
  retreat_m: null;
  minus_m: null;
  plus_m: null;
  reason: RetreatReason | null;
};

export type Retreat = RetreatMeasured | RetreatQualitative;

export type IceFrontStatus = "ok" | "not_visible" | "invalid" | "failed" | "skipped";

/** `POST /api/photos/{photo_id}/ice-front`: VLM suggestion for the foot of the ice front (always 200). */
export type IceFrontResult = {
  status: IceFrontStatus;
  /** 4–12 original-size pixels, left to right; empty unless `ok`. */
  points_px: PixelPoint[];
  /** Model points on the 0–1000 grid (before snapping); empty unless `ok`. */
  points_norm: PixelPoint[];
  width: number;
  height: number;
  confidence: number | null;
  /** Sanitised plain text — render as text, never as HTML. */
  note: string | null;
  model: string | null;
  vlm_calls: number;
  /** true → show the suggestion right away; false → only on request. */
  auto_suggest: boolean;
  /** Why there is no suggestion; absent on older API builds. */
  reason?: "no_api_key" | "vlm_budget_exhausted" | "photo_limit_reached" | null;
  /** true → calling again may give a new answer ("Ask again"); absent on older API builds. */
  retry_allowed?: boolean;
};

/** Body of `POST /api/photos/{photo_id}/retreat`. */
export type RetreatRequest = LatLon & {
  pose: CameraPose;
  /** `status` of the same pose answer; `needs_click` → qualitative `pose_unconfirmed`. */
  pose_status: PoseStatus;
  /** 2–50 original-size pixels along the foot of the ice front, left to right. */
  ice_front_px: PixelPoint[];
};

/** `hillshade` (year null) when the server has no NAIP cache: neutral shaded terrain. */
export type RenderImagery = {
  source: "NAIP" | "hillshade";
  year: number | null;
  /** Fraction (0..1) of terrain pixels draped with NAIP; absent on older renders. */
  coverage?: number;
};

export type RenderAlignment = {
  /** Global masked IoU of render sky vs photo sky; null when too little skyline was detected. */
  sky_iou: number | null;
  /** Fraction (0..1) of photo columns used for the score; absent on older renders. */
  coverage?: number;
  method?: "global_masked";
  sky_iou_median?: number | null;
};

/** Synthetic "today" view from the photo's camera pose + transparent 2015 glacier outline. */
export type RenderResult = {
  render_url: string;
  outline_url: string;
  width: number;
  height: number;
  imagery: RenderImagery;
  alignment: RenderAlignment;
};

/** Body of `POST /api/photos/{photo_id}/render`. */
export type RenderRequest = LatLon & { pose: CameraPose };

export type GalleryDetail = GalleryItem & {
  pose: PoseResult;
  /** Null/absent when the item has no ice-front annotation (or on older API builds). */
  retreat?: Retreat | null;
  /** Precomputed "today" render; null/absent when none exists (or on older API builds). */
  render?: RenderResult | null;
};

export type UploadedPhoto = {
  photo_id: string;
  width: number;
  height: number;
  image_url: string;
};

export type LocateResult = {
  status: "ok" | "skipped";
  lat: number | null;
  lon: number | null;
  radius_km: number | null;
  place_names: string[];
  confidence: number | null;
};

export type PeakClick = { px: PixelPoint; peak_id: string };

export type PoseRequest = LatLon;

export type PoseClicksRequest = LatLon & { clicks: PeakClick[] };

/** FastAPI errors: `detail` is a string, or a list of validation issues for 422. */
export type ApiErrorBody = { detail: string | { msg?: string; loc?: (string | number)[] }[] };
