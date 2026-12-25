export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
    /** Seconds from the Retry-After header, when the server sent one. */
    readonly retryAfter?: number,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

/** Plain-language hint per HTTP status; the server's detail is appended when it adds information. */
const STATUS_HINT: Record<number, string> = {
  404: "The photo or gallery item was not found. It may have expired; try uploading again.",
  413: "The photo is too large (max 20 MB, 60 megapixels). Resize it and try again.",
  415: "That file is not a readable JPEG, PNG or TIFF image.",
  502: "The location service did not answer. Place the pin on the map yourself.",
  503: "Terrain data is not installed on the server, so the pose cannot be computed.",
  504: "The skyline search took longer than 60 seconds and was stopped. Try a sharper photo or move the pin.",
};

/** Retry-After seconds as plain English ("45 seconds", "3 minutes", "about 7 hours"). */
export function formatWait(seconds: number): string {
  const plural = (n: number, unit: string) => `${n} ${unit}${n === 1 ? "" : "s"}`;
  if (seconds < 90) return plural(Math.max(1, Math.round(seconds)), "second");
  if (seconds < 90 * 60) return plural(Math.round(seconds / 60), "minute");
  return `about ${plural(Math.round(seconds / 3600), "hour")}`;
}

export function errorMessage(err: unknown): string {
  if (err instanceof ApiError) {
    if (err.status === 429) {
      const wait = err.retryAfter;
      return wait
        ? `Too many requests — please wait ${formatWait(wait)} and try again.`
        : "Too many requests — please wait a moment and try again.";
    }
    const hint = STATUS_HINT[err.status];
    if (!hint) return err.message;
    return err.message && !/^\d{3}\b/.test(err.message) ? `${hint} (${err.message})` : hint;
  }
  if (err instanceof Error) return err.message;
  return "Something went wrong. Try again.";
}
