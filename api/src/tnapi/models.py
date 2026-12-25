"""Public API schemas (see docs/api.md). Pixel coordinates use the original photo size."""

from __future__ import annotations

import re
from typing import Annotated, Literal

from pydantic import BaseModel, Field

HTTP_URL_RE = re.compile(r"^https?://\S+$")
HttpUrlStr = Annotated[str, Field(pattern=HTTP_URL_RE.pattern)]

Lat = Annotated[float, Field(ge=-90, le=90, allow_inf_nan=False)]
Lon = Annotated[float, Field(ge=-180, le=180, allow_inf_nan=False)]
# Output pixels may fall outside the photo (e.g. projected DEM skyline), so no range here.
Px = Annotated[list[float], Field(min_length=2, max_length=2)]
# Input pixels: finite and non-negative; the upper bound (photo size) is checked by the engine.
PxIn = Annotated[
    list[Annotated[float, Field(ge=0, allow_inf_nan=False)]],
    Field(min_length=2, max_length=2),
]
MAX_CLICKS = 3
MIN_FRONT_POINTS = 2
MAX_FRONT_POINTS = 50


class Health(BaseModel):
    ok: bool


class LatLon(BaseModel):
    lat: Lat
    lon: Lon


class GalleryItem(BaseModel):
    id: str
    glacier: str
    year_then: int
    year_now: int
    then_url: str
    now_url: str
    credit: Annotated[str, Field(min_length=1)]
    rights_url: HttpUrlStr
    source_url: HttpUrlStr | None = None  # page of the original archive item
    station: LatLon


class PoseAngles(BaseModel):
    yaw: float
    pitch: float
    roll: float
    fov_deg: float


class Candidate(PoseAngles):
    id: str
    cost: float


class PeakOut(BaseModel):
    id: str
    name: str
    lat: float
    lon: float
    elev_m: float
    px: Px | None


GuardFlag = Literal["pin_unstable", "retreat_pin_sensitive", "front_inside_1966"]


class PoseResult(BaseModel):
    status: Literal["auto", "needs_click", "clicked"]
    confidence: float
    threshold: float
    pose: PoseAngles
    candidates: list[Candidate]
    skyline_px: list[Px]
    dem_skyline_px: list[Px]
    peaks: list[PeakOut]
    overlay_url: str
    # pin-stability guard (additive): ["pin_unstable"] when a cached /pose/stability result for
    # this pin downgraded the auto pose to `needs_click`; empty otherwise
    guard_flags: list[GuardFlag] = Field(default_factory=list)
    guard_reason: GuardFlag | None = None


class StabilityJitter(BaseModel):
    bearing: float  # ° from grid north: 0 N, 90 E, 180 S, 270 W
    lat: float
    lon: float
    status: (
        Literal["auto", "needs_click"] | None
    )  # None: no pose at this pin (see error)
    confidence: float | None
    pose: PoseAngles | None
    error: str | None = None


class StabilityNominal(BaseModel):
    status: Literal["auto", "needs_click"]
    confidence: float
    pose: PoseAngles


class StabilityResult(BaseModel):
    """Pin-stability check: automatic pose at the pin and `jitter_m` N/E/S/W of it."""

    jitter_m: float
    nominal: StabilityNominal  # same as the /pose answer for this pin
    jitters: list[StabilityJitter]
    n_auto: int  # jittered pins whose pose is `auto` (informational)
    n_agree: int  # jittered pins whose pose yaw is within yaw_tol_deg of the pin pose
    n_jitters: int
    yaw_spread_deg: float | None  # largest yaw difference jittered pose ↔ pin pose
    parallax_deg: float  # expected yaw change of a jitter_m move (skyline distance)
    yaw_tol_deg: float  # parallax_deg + 1°
    stable: bool  # n_agree ≥ 2
    # nominal status after the guard: `auto` only when the nominal pose is auto AND stable
    status: Literal["auto", "needs_click"]
    guard_flags: list[GuardFlag]
    guard_reason: GuardFlag | None
    cached: bool = False  # served from the per-photo cache (meta.json)


class RetreatResult(BaseModel):
    """Glacier retreat since the photo, against the USGS 2015 glacier outline."""

    status: Literal["measured", "qualitative"]
    direction: Literal["retreated", "unknown"]
    retreat_m: int | None  # median distance then-front → 2015 outline (measured only)
    minus_m: int | None  # median − p16
    plus_m: int | None  # p84 − median
    reference_year: int
    # name of the 2015 outline measured against; inferred (nearest outline) for uploads
    reference_glacier: str | None
    front_then: list[LatLon]  # then-front on the ground (nominal pose)
    valid_fraction: float  # share of the front rays that could be measured
    # nominal-pose extras (additive, see thennow.retreat §6): distance of the most down-glacier
    # then-front point and p90 of the per-ray distances (measured only); geometry of the visible
    # ice edge relative to the glacier flow
    terminus_point_m: int | None = None
    p90_m: int | None = None
    margin_geometry: Literal["terminus", "lateral"] | None = None
    flow_alignment: float | None = None  # share of rays retreating down-glacier (0..1)
    front_flow_angle_deg: int | None = None  # 90 = edge across the flow, 0 = along it
    reason: (
        Literal[
            "uncertainty_too_large",
            "too_few_valid_rays",
            "pose_unconfirmed",
            "reference_ambiguous",
            "pin_sensitive",  # guard: retreat changes > 15 % when the pin moves 100 m
            "front_inside_1966",  # guard: > 50 % of the then-front inside the 1966 outline
        ]
        | None
    )
    warnings: list[str]
    # pin-stability guard (additive, see docs/api.md): flags raised, the first one is the
    # reason; guard_checked = false for an `auto` pose without a prior /pose/stability call
    guard_flags: list[GuardFlag] = Field(default_factory=list)
    guard_reason: GuardFlag | None = None
    guard_checked: bool = True


Fraction = Annotated[float, Field(ge=0, le=1)]


class Imagery(BaseModel):
    # "NAIP" when any terrain pixel is draped with NAIP, otherwise "hillshade" (neutral shading)
    source: Literal["NAIP", "hillshade"]
    year: int | None
    # share of the rendered terrain pixels draped with NAIP; the rest is shaded relief
    coverage: Fraction


class Alignment(BaseModel):
    # global IoU (Σ intersection / Σ union) of the render sky and the detected photo sky over
    # the masked photo columns (None: too little skyline detected)
    sky_iou: Fraction | None
    coverage: Fraction  # share of the photo columns that entered sky_iou
    method: Literal["global_masked"]
    # informational: median of the per-column IoU over all detected columns
    sky_iou_median: Fraction | None = None


class RenderResult(BaseModel):
    """Synthetic "today" view from the photo's camera pose + the 2015 glacier outline."""

    render_url: str
    outline_url: str
    width: int
    height: int
    imagery: Imagery
    alignment: Alignment


class GalleryDetail(GalleryItem):
    pose: PoseResult
    retreat: RetreatResult | None = None
    render: RenderResult | None = None


class PhotoOut(BaseModel):
    photo_id: str
    width: int
    height: int
    image_url: str


class LocateOut(BaseModel):
    status: Literal["ok", "skipped"]
    lat: float | None = None
    lon: float | None = None
    radius_km: float | None = None
    place_names: list[str] = Field(default_factory=list)
    confidence: float | None = None


class IceFrontOut(BaseModel):
    """VLM suggestion for the ice front; any status other than `ok` → the user draws it."""

    status: Literal["ok", "not_visible", "invalid", "failed", "skipped"]
    # original-size pixels, left to right, snapped to the image edge (empty unless `ok`);
    # can be sent (edited) as `ice_front_px` to /retreat
    points_px: list[Px] = Field(default_factory=list)
    points_norm: list[Px] = Field(default_factory=list)  # model answer, 0–1000 grid
    width: int
    height: int
    confidence: float | None = None
    note: str | None = None
    model: str | None = None
    vlm_calls: int  # VLM calls spent on this photo (≤ 2)
    # why there is no suggestion: `skipped` → no_api_key / vlm_budget_exhausted;
    # `failed` after both calls → photo_limit_reached; otherwise null
    reason: (
        Literal["no_api_key", "vlm_budget_exhausted", "photo_limit_reached"] | None
    ) = None
    # true when calling again may give a new answer ("Ask again"): `failed` with calls left,
    # or `skipped` because today's VLM budget is used up
    retry_allowed: bool = False
    # eval gate (scripts/eval_ice_front.py): show the suggestion without a click when true
    auto_suggest: bool


class PoseRequest(BaseModel):
    lat: Lat
    lon: Lon


class ClickIn(BaseModel):
    px: PxIn
    peak_id: Annotated[
        str, Field(min_length=1, max_length=32, pattern=r"^[A-Za-z0-9_-]+$")
    ]


class ClicksRequest(PoseRequest):
    clicks: Annotated[list[ClickIn], Field(min_length=1, max_length=MAX_CLICKS)]


class PoseIn(BaseModel):
    """Camera pose from a previous /pose or /pose/clicks answer."""

    yaw: Annotated[float, Field(ge=-360, le=720, allow_inf_nan=False)]
    pitch: Annotated[float, Field(ge=-45, le=45, allow_inf_nan=False)]
    roll: Annotated[float, Field(ge=-45, le=45, allow_inf_nan=False)]
    fov_deg: Annotated[float, Field(gt=1, lt=120, allow_inf_nan=False)]


class RenderRequest(PoseRequest):
    pose: PoseIn


class RetreatRequest(PoseRequest):
    pose: PoseIn
    # `status` of the /pose or /pose/clicks answer that produced `pose`; only `needs_click`
    # counts as unconfirmed (→ qualitative result)
    pose_status: Literal["auto", "clicked", "needs_click"]
    # foot of the ice front in the photo, original pixels, left to right
    ice_front_px: Annotated[
        list[PxIn], Field(min_length=MIN_FRONT_POINTS, max_length=MAX_FRONT_POINTS)
    ]
