"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { checkPoseStability } from "@/lib/api";
import { ApiError, errorMessage, formatWait } from "@/lib/errors";
import type { LatLon, StabilityResult } from "@/lib/types";

/** Settled outcome of a pin-stability check; never rejects. */
export type StabilityOutcome = { ok: true; result: StabilityResult } | { ok: false; message: string };

export type PinCheck = {
  /** True while the background check for the current photo + pin is still running. */
  running: boolean;
  outcome: StabilityOutcome | null;
  /** Resolves when the check settles (or after the client-side cap). */
  wait: () => Promise<StabilityOutcome>;
};

/** Server timeout is 90 s by default; queue time comes on top, so the client gives up a bit later. */
const CLIENT_CAP_MS = 120_000;

function stabilityError(err: unknown): string {
  if (err instanceof ApiError) {
    if (err.status === 429) {
      return err.retryAfter
        ? `the pose service is busy (try again in ${formatWait(err.retryAfter)})`
        : "the pose service is busy";
    }
    if (err.status === 504) return "the check took too long and was stopped";
    if (err.status === 0) return "the API could not be reached";
  }
  return errorMessage(err);
}

const keyOf = (photoId: string, pin: LatLon) => `${photoId}|${pin.lat}|${pin.lon}`;

/**
 * Runs `/pose/stability` once per photo + pin in the background (the user can trace the ice front meanwhile).
 * Requests live in a ref keyed by photo + pin, so StrictMode's double effect and re-renders never POST twice.
 */
export function usePinStability(photoId: string | null, pin: LatLon | null, enabled: boolean): PinCheck | null {
  const requests = useRef(new Map<string, Promise<StabilityOutcome>>());
  const [settled, setSettled] = useState<{ key: string; outcome: StabilityOutcome } | null>(null);
  const key = enabled && photoId && pin ? keyOf(photoId, pin) : null;

  const start = useCallback((k: string, id: string, at: LatLon) => {
    let p = requests.current.get(k);
    if (!p) {
      p = checkPoseStability(id, { lat: at.lat, lon: at.lon }).then(
        (result): StabilityOutcome => ({ ok: true, result }),
        (err): StabilityOutcome => ({ ok: false, message: stabilityError(err) }),
      );
      requests.current.set(k, p);
    }
    return p;
  }, []);

  useEffect(() => {
    if (!key || !photoId || !pin) return;
    let active = true;
    start(key, photoId, pin).then((outcome) => {
      if (active) setSettled({ key, outcome });
    });
    return () => {
      active = false;
    };
  }, [key, photoId, pin, start]);

  const wait = useCallback((): Promise<StabilityOutcome> => {
    if (!key || !photoId || !pin) return Promise.resolve({ ok: false, message: "no pin to check" });
    let timer: ReturnType<typeof setTimeout> | undefined;
    const cap = new Promise<StabilityOutcome>((resolve) => {
      timer = setTimeout(() => resolve({ ok: false, message: "the check is taking too long" }), CLIENT_CAP_MS);
    });
    return Promise.race([start(key, photoId, pin), cap]).finally(() => clearTimeout(timer));
  }, [key, photoId, pin, start]);

  if (!key) return null;
  const outcome = settled?.key === key ? settled.outcome : null;
  return { running: outcome === null, outcome, wait };
}
