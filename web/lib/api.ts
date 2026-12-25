import type {
  ApiErrorBody,
  GalleryDetail,
  GalleryItem,
  IceFrontResult,
  LocateResult,
  PoseClicksRequest,
  PoseRequest,
  PoseResult,
  RenderRequest,
  RenderResult,
  Retreat,
  RetreatRequest,
  StabilityResult,
  UploadedPhoto,
} from "./types";
import { ApiError } from "./errors";

export const API_URL = (
  process.env.NEXT_PUBLIC_API_URL ??
  process.env.NEXT_PUBLIC_API_BASE ??
  "http://localhost:8000"
).replace(/\/$/, "");

/** The real API is the default; bundled demo data is used only when NEXT_PUBLIC_USE_MOCK is "1" or "true". */
export const USE_MOCK = ["1", "true"].includes((process.env.NEXT_PUBLIC_USE_MOCK ?? "").trim().toLowerCase());

export { ApiError };

/** Resolve an asset URL returned by the API (relative paths are served by the API host). */
export function assetUrl(url: string): string {
  if (!url || /^(https?:|blob:|data:)/.test(url)) return url;
  if (USE_MOCK) return url;
  return `${API_URL}${url.startsWith("/") ? "" : "/"}${url}`;
}

/** Retry-After is either delay-seconds or an HTTP date; returns whole seconds, or undefined. */
function parseRetryAfter(value: string | null): number | undefined {
  if (!value) return undefined;
  const secs = Number(value);
  if (Number.isFinite(secs)) return Math.max(0, Math.ceil(secs));
  const at = Date.parse(value);
  return Number.isNaN(at) ? undefined : Math.max(0, Math.ceil((at - Date.now()) / 1000));
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_URL}${path}`, init);
  } catch {
    throw new ApiError(`Could not reach the API at ${API_URL}. Check that it is running.`, 0);
  }
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = (await res.json()) as Partial<ApiErrorBody>;
      if (typeof body.detail === "string") detail = body.detail;
      else if (Array.isArray(body.detail)) {
        const msgs = body.detail.map((d) => d.msg).filter(Boolean);
        if (msgs.length) detail = msgs.join("; ");
      }
    } catch {
      /* body was not JSON; keep the status line */
    }
    throw new ApiError(detail, res.status, parseRetryAfter(res.headers.get("Retry-After")));
  }
  return (await res.json()) as T;
}

function json(body: unknown, signal?: AbortSignal): RequestInit {
  return {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  };
}

async function mock() {
  return import("./mock");
}

export async function getGallery(signal?: AbortSignal): Promise<GalleryItem[]> {
  if (USE_MOCK) return (await mock()).getGallery();
  return request<GalleryItem[]>("/api/gallery", { signal });
}

export async function getGalleryItem(id: string, signal?: AbortSignal): Promise<GalleryDetail> {
  if (USE_MOCK) return (await mock()).getGalleryItem(id);
  return request<GalleryDetail>(`/api/gallery/${encodeURIComponent(id)}`, { signal });
}

export async function uploadPhoto(file: File, caption?: string): Promise<UploadedPhoto> {
  if (USE_MOCK) return (await mock()).uploadPhoto(file, caption);
  const form = new FormData();
  form.append("file", file);
  if (caption?.trim()) form.append("caption", caption.trim());
  return request<UploadedPhoto>("/api/photos", { method: "POST", body: form });
}

export async function locatePhoto(photoId: string): Promise<LocateResult> {
  if (USE_MOCK) return (await mock()).locatePhoto(photoId);
  return request<LocateResult>(`/api/photos/${encodeURIComponent(photoId)}/locate`, { method: "POST" });
}

export async function estimatePose(photoId: string, body: PoseRequest): Promise<PoseResult> {
  if (USE_MOCK) return (await mock()).estimatePose(photoId, body);
  return request<PoseResult>(`/api/photos/${encodeURIComponent(photoId)}/pose`, json(body));
}

export async function poseFromClicks(photoId: string, body: PoseClicksRequest): Promise<PoseResult> {
  if (USE_MOCK) return (await mock()).poseFromClicks(photoId, body);
  return request<PoseResult>(`/api/photos/${encodeURIComponent(photoId)}/pose/clicks`, json(body));
}

/** Pin-stability guard: re-runs the auto pose 100 m around the pin (~20–30 s; cached per snapped pin). */
export async function checkPoseStability(photoId: string, body: PoseRequest, signal?: AbortSignal): Promise<StabilityResult> {
  if (USE_MOCK) return (await mock()).checkPoseStability(photoId, body);
  return request<StabilityResult>(`/api/photos/${encodeURIComponent(photoId)}/pose/stability`, json(body, signal));
}

/** VLM suggestion for the ice front (always 200; non-`ok` statuses mean "draw it by hand"). */
export async function suggestIceFront(photoId: string, signal?: AbortSignal): Promise<IceFrontResult> {
  if (USE_MOCK) return (await mock()).suggestIceFront(photoId);
  return request<IceFrontResult>(`/api/photos/${encodeURIComponent(photoId)}/ice-front`, { method: "POST", signal });
}

/** Retreat since the photo from a user-traced ice front (typically 1–4 s; 429 quota/queue, 504 timeout). */
export async function measureRetreat(photoId: string, body: RetreatRequest, signal?: AbortSignal): Promise<Retreat> {
  if (USE_MOCK) return (await mock()).measureRetreat(photoId, body);
  return request<Retreat>(`/api/photos/${encodeURIComponent(photoId)}/retreat`, json(body, signal));
}

/** Synthetic "today" view from a solved pose (typically 2–3 s; 429 quota/queue, 504 timeout). */
export async function renderPhoto(photoId: string, body: RenderRequest, signal?: AbortSignal): Promise<RenderResult> {
  if (USE_MOCK) return (await mock()).renderPhoto(photoId, body);
  return request<RenderResult>(`/api/photos/${encodeURIComponent(photoId)}/render`, json(body, signal));
}
