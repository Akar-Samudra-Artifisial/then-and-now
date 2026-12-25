/**
 * Mock implementation of the Then & Now API.
 *
 * Pose, skyline and peak data come from the go/no-go spike run on USGS Repeat Photography
 * pairs of Glacier National Park (skyline detection + DEM panorama matching). Gallery photos are
 * the public-domain USGS pairs from data/gallery, copied (max 1260 px wide) to /public/mock.
 */
import { ApiError } from "../errors";
import type {
  GalleryDetail,
  GalleryItem,
  IceFrontResult,
  LocateResult,
  Peak,
  PixelPoint,
  PoseClicksRequest,
  PoseRequest,
  PoseResult,
  RenderRequest,
  RenderResult,
  Retreat,
  RetreatRequest,
  StabilityResult,
  UploadedPhoto,
} from "../types";
import blackfootClicked from "./fixtures/blackfoot_and_jackson_1914_2009_modern_clicked.json";
import blackfootNeedsClick from "./fixtures/blackfoot_and_jackson_1914_2009_modern.json";
import chaney from "./fixtures/chaney_1911_2005_historic.json";
import grinnell from "./fixtures/grinnell_gem_salamander_1911_2008_historic.json";
import shepard from "./fixtures/shepard_1913_2005_historic.json";
import shepardRetreat from "./fixtures/shepard_1913_2005_retreat.json";
import swiftcurrent from "./fixtures/swiftcurrent_1911_2013_historic.json";

type Fixture = {
  id: string;
  pair: string;
  width: number;
  height: number;
  station: { lat: number; lon: number };
  glacier: string;
  source_url?: string | null;
  pose: Omit<PoseResult, "overlay_url">;
};

const RIGHTS_URL = "https://www.usgs.gov/information-policies-and-instructions/copyrights-and-credits";

type GallerySeed = {
  fixture: Fixture;
  year_then: number;
  year_now: number;
  credit: string;
  retreat?: Retreat | null;
  render?: RenderResult | null;
};

/** Precomputed render copied from data/gallery/render (hillshade fallback, no NAIP cache yet). */
const SHEPARD_RENDER: RenderResult = {
  render_url: "/mock/shepard_1913_2005_render.jpg",
  outline_url: "/mock/shepard_1913_2005_render_outline.png",
  width: 1260,
  height: 865,
  imagery: { source: "hillshade", year: null, coverage: 0 },
  alignment: { sky_iou: 0.978, coverage: 0.94, method: "global_masked" },
};

/** Qualitative example: the ice front is visible but the uncertainty band is too wide to report metres. */
const QUALITATIVE_EXAMPLE: Retreat = {
  status: "qualitative",
  direction: "retreated",
  retreat_m: null,
  minus_m: null,
  plus_m: null,
  reference_year: 2015,
  reference_glacier: "Grinnell Glacier",
  front_then: [],
  valid_fraction: 1,
  reason: "uncertainty_too_large",
  warnings: [],
};

const SEEDS: GallerySeed[] = [
  {
    fixture: chaney as unknown as Fixture,
    year_then: 1911,
    year_now: 2005,
    credit: chaney.credit,
  },
  {
    fixture: grinnell as unknown as Fixture,
    year_then: 1911,
    year_now: 2008,
    credit: grinnell.credit,
    retreat: QUALITATIVE_EXAMPLE,
  },
  {
    fixture: shepard as unknown as Fixture,
    year_then: 1913,
    year_now: 2005,
    credit:
      "1913 photo by W. C. Alden, USGS Photographic Library; 2005 photo by B. Reardon, USGS Glacier Field Station. USGS Repeat Photography Project.",
    retreat: shepardRetreat as Retreat,
    render: SHEPARD_RENDER,
  },
  {
    fixture: swiftcurrent as unknown as Fixture,
    year_then: 1911,
    year_now: 2013,
    credit: swiftcurrent.credit,
  },
];

function toItem(seed: GallerySeed): GalleryItem {
  const { fixture } = seed;
  return {
    id: fixture.pair,
    glacier: fixture.glacier,
    year_then: seed.year_then,
    year_now: seed.year_now,
    then_url: `/mock/${fixture.pair}_historic.jpg`,
    now_url: `/mock/${fixture.pair}_modern.jpg`,
    credit: seed.credit,
    rights_url: RIGHTS_URL,
    source_url: fixture.source_url ?? null,
    station: fixture.station,
  };
}

function wait(ms: number) {
  return new Promise<void>((resolve) => setTimeout(resolve, ms));
}

export async function getGallery(): Promise<GalleryItem[]> {
  await wait(250);
  return SEEDS.map(toItem);
}

export async function getGalleryItem(id: string): Promise<GalleryDetail> {
  await wait(250);
  const seed = SEEDS.find((s) => s.fixture.pair === id);
  if (!seed) throw new ApiError(`Gallery item "${id}" was not found.`, 404);
  return {
    ...toItem(seed),
    pose: { ...seed.fixture.pose, overlay_url: `/mock/${seed.fixture.id}_overlay.jpg` },
    retreat: seed.retreat ?? null,
    render: seed.render ?? null,
  };
}

/* ---------- Upload flow ---------- */

type StoredPhoto = UploadedPhoto & { caption: string };
const photos = new Map<string, StoredPhoto>();

async function imageSize(file: File): Promise<{ width: number; height: number }> {
  const bitmap = await createImageBitmap(file);
  const size = { width: bitmap.width, height: bitmap.height };
  bitmap.close();
  return size;
}

export async function uploadPhoto(file: File, caption?: string): Promise<UploadedPhoto> {
  if (!file.type.startsWith("image/")) {
    throw new ApiError("That file is not an image. Upload a JPEG or PNG photo.", 415);
  }
  let size: { width: number; height: number };
  try {
    size = await imageSize(file);
  } catch {
    throw new ApiError("The image could not be decoded. Try a JPEG or PNG export.", 422);
  }
  await wait(600);
  const photo: StoredPhoto = {
    photo_id: `mock-${Date.now().toString(36)}`,
    ...size,
    image_url: URL.createObjectURL(file),
    caption: caption?.trim() ?? "",
  };
  photos.set(photo.photo_id, photo);
  return { photo_id: photo.photo_id, width: photo.width, height: photo.height, image_url: photo.image_url };
}

function getPhoto(photoId: string): StoredPhoto {
  const photo = photos.get(photoId);
  if (!photo) throw new ApiError("Photo not found. Upload it again.", 404);
  return photo;
}

const KNOWN_PLACES = [
  "Blackfoot Mountain",
  "Mount Jackson",
  "Blackfoot Glacier",
  "Gunsight Pass",
  "Glacier National Park",
];

export async function locatePhoto(photoId: string): Promise<LocateResult> {
  const photo = getPhoto(photoId);
  await wait(1400);
  if (!photo.caption) {
    return { status: "skipped", lat: null, lon: null, radius_km: null, place_names: [], confidence: null };
  }
  const text = photo.caption.toLowerCase();
  const found = KNOWN_PLACES.filter((p) => text.includes(p.toLowerCase()));
  const station = (blackfootNeedsClick as unknown as Fixture).station;
  return {
    status: "ok",
    // VLM estimates are approximate: offset ~1 km from the true photo station.
    lat: Number((station.lat + 0.008).toFixed(5)),
    lon: Number((station.lon - 0.006).toFixed(5)),
    radius_km: found.length > 1 ? 3 : 8,
    place_names: found.length ? found : ["Glacier National Park"],
    confidence: found.length > 1 ? 0.74 : 0.41,
  };
}

function scalePoints(points: PixelPoint[], sx: number, sy: number): PixelPoint[] {
  return points.map(([x, y]) => [Number((x * sx).toFixed(1)), Number((y * sy).toFixed(1))]);
}

function scaleFixture(fixture: Fixture, photo: StoredPhoto, peaks: Peak[]): PoseResult {
  const sx = photo.width / fixture.width;
  const sy = photo.height / fixture.height;
  return {
    ...fixture.pose,
    skyline_px: scalePoints(fixture.pose.skyline_px, sx, sy),
    dem_skyline_px: scalePoints(fixture.pose.dem_skyline_px, sx, sy),
    peaks: peaks.map((p) => ({ ...p, px: p.px ? scalePoints([p.px], sx, sy)[0] : null })),
    overlay_url: photo.image_url,
  };
}

/** Named peaks near the station: what the wrong pose projects, plus peaks it misses (px null). */
function candidatePeaks(): Peak[] {
  const wrong = (blackfootNeedsClick as unknown as Fixture).pose.peaks;
  const right = (blackfootClicked as unknown as Fixture).pose.peaks;
  const byId = new Map<string, Peak>();
  for (const p of right) byId.set(p.id, { ...p, px: null });
  for (const p of wrong) byId.set(p.id, p);
  return [...byId.values()];
}

export async function estimatePose(photoId: string, body: PoseRequest): Promise<PoseResult> {
  const photo = getPhoto(photoId);
  if (!Number.isFinite(body.lat) || !Number.isFinite(body.lon)) {
    throw new ApiError("A camera location is required to estimate the pose.", 422);
  }
  await wait(3200);
  return scaleFixture(blackfootNeedsClick as unknown as Fixture, photo, candidatePeaks());
}

export async function poseFromClicks(photoId: string, body: PoseClicksRequest): Promise<PoseResult> {
  const photo = getPhoto(photoId);
  if (!body.clicks.length) throw new ApiError("Mark at least one named peak in the photo.", 422);
  const known = new Set(candidatePeaks().map((p) => p.id));
  const unknown = body.clicks.find((c) => !known.has(c.peak_id));
  if (unknown) throw new ApiError(`Unknown peak id "${unknown.peak_id}".`, 422);
  await wait(1800);
  const fixture = blackfootClicked as unknown as Fixture;
  return scaleFixture(fixture, photo, fixture.pose.peaks);
}

/** Demo pin check: always stable, no flags (the nominal pose is the confirmed bundled one). */
export async function checkPoseStability(photoId: string, body: PoseRequest): Promise<StabilityResult> {
  getPhoto(photoId);
  if (!Number.isFinite(body.lat) || !Number.isFinite(body.lon)) {
    throw new ApiError("A camera location is required to check the pin.", 422);
  }
  await wait(4000);
  const pose = (blackfootClicked as unknown as Fixture).pose.pose;
  const dLat = 100 / 111_320;
  const dLon = 100 / (111_320 * Math.cos((body.lat * Math.PI) / 180));
  const offsets: [number, number, number][] = [[0, dLat, 0], [90, 0, dLon], [180, -dLat, 0], [270, 0, -dLon]];
  return {
    jitter_m: 100,
    nominal: { status: "auto", confidence: 0.82, pose },
    jitters: offsets.map(([bearing, la, lo]) => ({
      bearing,
      lat: body.lat + la,
      lon: body.lon + lo,
      status: "auto",
      confidence: 0.8,
      pose,
      error: null,
    })),
    n_auto: 4,
    n_agree: 4,
    n_jitters: 4,
    yaw_spread_deg: 0.4,
    parallax_deg: 0.9,
    yaw_tol_deg: 1.9,
    stable: true,
    status: "auto",
    guard_flags: [],
    guard_reason: null,
    cached: false,
  };
}

/** Demo has no VLM key: behaves like a server without NEBIUS_API_KEY (manual drawing only). */
export async function suggestIceFront(photoId: string): Promise<IceFrontResult> {
  const photo = getPhoto(photoId);
  await wait(500);
  return {
    status: "skipped",
    points_px: [],
    points_norm: [],
    width: photo.width,
    height: photo.height,
    confidence: null,
    note: null,
    model: null,
    vlm_calls: 0,
    auto_suggest: false,
    reason: "no_api_key",
    retry_allowed: false,
  };
}

/** Demo stand-in: the bundled Shepard retreat result, after the same basic checks as the server. */
export async function measureRetreat(photoId: string, body: RetreatRequest): Promise<Retreat> {
  const photo = getPhoto(photoId);
  const pts = body.ice_front_px;
  if (pts.length < 2 || pts.length > 50) throw new ApiError("ice_front_px needs 2–50 [x, y] points", 422);
  if (pts.some(([x, y]) => !(x >= 0 && x < photo.width && y >= 0 && y < photo.height))) {
    throw new ApiError(`ice_front_px points must lie inside the ${photo.width}×${photo.height} photo`, 422);
  }
  await wait(1200);
  return {
    ...(shepardRetreat as Retreat),
    reference_glacier: "Shepard Glacier",
    warnings: ["reference_glacier_inferred"],
    guard_flags: [],
    guard_reason: null,
    guard_checked: true,
  };
}

/** Demo stand-in: the bundled Shepard render, reported at the uploaded photo's size. */
export async function renderPhoto(photoId: string, body: RenderRequest): Promise<RenderResult> {
  const photo = getPhoto(photoId);
  if (!Number.isFinite(body.lat) || !Number.isFinite(body.lon)) {
    throw new ApiError("A camera location is required to render the view.", 422);
  }
  await wait(1500);
  return { ...SHEPARD_RENDER, width: photo.width, height: photo.height, alignment: { sky_iou: 0.87, coverage: 0.82, method: "global_masked" },
  };
}
