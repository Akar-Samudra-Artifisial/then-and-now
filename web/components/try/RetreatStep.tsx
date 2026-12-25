"use client";

import { useEffect, useReducer, useRef, useState } from "react";
import { IceFrontEditor } from "./IceFrontEditor";
import type { PinCheck } from "./usePinStability";
import { RetreatPanel } from "../PosePanel";
import { ErrorNote, Spinner, buttonPrimary, buttonSecondary } from "../Status";
import { measureRetreat, suggestIceFront } from "@/lib/api";
import { ApiError, errorMessage, formatWait } from "@/lib/errors";
import { MIN_FRONT_POINTS, createFront, frontReducer, toIceFrontPx } from "@/lib/iceFront";
import type { IceFrontResult, IceFrontStatus, LatLon, PoseResult, Retreat, UploadedPhoto } from "@/lib/types";

type Props = {
  photo: UploadedPhoto;
  imageSrc: string;
  pose: PoseResult;
  station: LatLon;
  /** Background pin-stability check for an automatic pose; null when none is needed. */
  pinCheck: PinCheck | null;
};

type SuggestState =
  | { status: "loading" }
  | { status: "error"; message: string }
  | { status: "ready"; result: IceFrontResult };

type MeasureState =
  | { status: "idle" }
  | { status: "checking" }
  | { status: "loading" }
  | { status: "error"; message: string }
  | { status: "ready"; retreat: Retreat; front: string };

/** What to tell the user when there is no suggestion to start from. */
const NO_SUGGESTION: Record<Exclude<IceFrontStatus, "ok">, string> = {
  skipped: "AI suggestions are temporarily unavailable. Draw the ice front manually.",
  not_visible: "The AI could not see an ice front in this photo. If you can, draw it by hand.",
  invalid: "The AI suggestion did not pass the quality checks. Draw the ice front by hand.",
  failed: "The suggestion service did not answer. Draw the ice front by hand.",
};

/** 429 and network errors get specific wording; everything else falls back to the shared messages. */
function requestError(err: unknown, what: "suggest" | "measure"): string {
  if (err instanceof ApiError) {
    if (err.status === 429) {
      const busy = what === "suggest" ? "The suggestion service is busy." : "The retreat service is busy.";
      const wait = err.retryAfter;
      return wait
        ? `${busy} Please wait ${formatWait(wait)} and try again.`
        : `${busy} Please wait a moment and try again.`;
    }
    if (err.status === 0) return `${err.message} Your traced points are kept.`;
    if (what === "measure") {
      if (err.status === 504) return "The retreat measurement took too long and was stopped. Try again in a moment.";
      if (err.status === 503) return "Glacier outlines or terrain data are not installed on this server.";
      if (err.status === 422) return `The server could not use this trace: ${err.message}`;
    }
  }
  return errorMessage(err);
}

const frontKey = (points: [number, number][]) => points.map(([x, y]) => `${x},${y}`).join(";");

/** pose → render → ice-front suggestion → user edits/draws → "Measure retreat" → RetreatPanel. */
export function RetreatStep({ photo, imageSrc, pose, station, pinCheck }: Props) {
  const [front, dispatch] = useReducer(frontReducer, undefined, () => createFront(photo.width, photo.height));
  const [suggest, setSuggest] = useState<SuggestState>({ status: "loading" });
  const [suggestAttempt, setSuggestAttempt] = useState(0);
  const [measure, setMeasure] = useState<MeasureState>({ status: "idle" });

  // One POST per photo and attempt: the request is shared across effect re-runs (React StrictMode runs effects
  // twice in dev), because the server answers a second concurrent call for the same photo with 429.
  // Not aborted on cleanup — a stale answer is simply ignored.
  const inflight = useRef<{ key: string; promise: Promise<IceFrontResult> } | null>(null);

  useEffect(() => {
    const key = `${photo.photo_id}#${suggestAttempt}`;
    if (inflight.current?.key !== key) inflight.current = { key, promise: suggestIceFront(photo.photo_id) };
    let active = true;
    inflight.current.promise
      .then((result) => {
        if (!active) return;
        setSuggest({ status: "ready", result });
        // Pre-fill only when the offline gate allows it; never overwrite points the user already placed.
        if (result.status === "ok" && result.auto_suggest && result.points_px.length) {
          dispatch({ type: "prefill", points: result.points_px });
        }
      })
      .catch((err) => active && setSuggest({ status: "error", message: requestError(err, "suggest") }));
    return () => {
      active = false;
    };
  }, [photo.photo_id, suggestAttempt]);

  const askAgain = () => {
    setSuggest({ status: "loading" });
    setSuggestAttempt((a) => a + 1);
  };

  const icePx = toIceFrontPx(front.points);
  const currentKey = frontKey(icePx);
  const tooFew = icePx.length < MIN_FRONT_POINTS;
  const measuring = measure.status === "loading" || measure.status === "checking";

  const runMeasure = async () => {
    if (tooFew || measuring) return;
    if (pinCheck?.running) {
      // /retreat uses the cached stability result, so wait for it; a failed check still allows measuring.
      setMeasure({ status: "checking" });
      await pinCheck.wait();
    }
    setMeasure({ status: "loading" });
    try {
      const retreat = await measureRetreat(photo.photo_id, {
        lat: station.lat,
        lon: station.lon,
        pose: pose.pose,
        pose_status: pose.status,
        ice_front_px: icePx,
      });
      setMeasure({ status: "ready", retreat, front: currentKey });
    } catch (err) {
      setMeasure({ status: "error", message: requestError(err, "measure") });
    }
  };

  const suggestion = suggest.status === "ready" ? suggest.result : null;
  const canUseSuggestion = suggestion?.status === "ok" && suggestion.points_px.length > 0;

  return (
    <section aria-labelledby="ice-front-heading" className="mt-12 grid gap-8 lg:grid-cols-[minmax(0,1fr)_400px]">
      <div className="min-w-0 space-y-4">
        <div>
          <h3 id="ice-front-heading" className="font-serif text-3xl">
            Trace the ice front
          </h3>
          <p className="mt-2 max-w-[70ch] text-lg">
            Mark the foot of the glacier front as it appears in your photo, from left to right. The trace is projected
            onto today’s terrain and compared with the 2015 USGS glacier outline.
          </p>
        </div>

        <div aria-live="polite">
          {suggest.status === "loading" ? (
            <p className="flex items-center gap-3 bg-surface p-4 text-[15px]" role="status">
              <Spinner className="text-accent" /> Looking for the ice front in your photo… you can start drawing now.
            </p>
          ) : null}
          {suggest.status === "error" ? (
            <ErrorNote
              title="No automatic suggestion"
              message={`${suggest.message} You can still draw the ice front by hand.`}
              action={
                <button type="button" className={buttonSecondary} onClick={askAgain}>
                  Ask again
                </button>
              }
            />
          ) : null}
          {suggestion && suggestion.status !== "ok" ? (
            <div className="space-y-3 bg-surface p-4 text-[15px]">
              <p>{NO_SUGGESTION[suggestion.status]}</p>
              {/* `failed` is not cached by the server, so asking again makes a fresh call (at most 2 per photo). */}
              {suggestion.status === "failed" && (suggestion.retry_allowed ?? suggestion.vlm_calls < 2) ? (
                <button type="button" className={buttonSecondary} onClick={askAgain}>
                  Ask again
                </button>
              ) : null}
            </div>
          ) : null}
          {suggestion && canUseSuggestion ? (
            <div className="space-y-3 bg-surface p-4 text-[15px]">
              <p>
                {suggestion.auto_suggest
                  ? "The AI suggestion is drawn below. Check it against the photo and fix any point that is off."
                  : "An AI suggestion for the ice front is available. It is a starting point; check every point."}
                {suggestion.confidence !== null ? (
                  <span className="tabular text-ink-2"> (model confidence {Math.round(suggestion.confidence * 100)}%)</span>
                ) : null}
              </p>
              {suggestion.note ? (
                <p className="text-ink-2">
                  <span className="font-medium text-ink">Model note:</span> {suggestion.note}
                </p>
              ) : null}
              <button
                type="button"
                className={buttonSecondary}
                disabled={measuring}
                onClick={() => dispatch({ type: "set", points: suggestion.points_px })}
              >
                {suggestion.auto_suggest ? "Reset to AI suggestion" : "Use AI suggestion"}
              </button>
            </div>
          ) : null}
        </div>

        <IceFrontEditor
          imageSrc={imageSrc}
          width={photo.width}
          height={photo.height}
          state={front}
          dispatch={dispatch}
          disabled={measuring}
        />
      </div>

      <div className="space-y-4">
        <div className="space-y-2">
          <button type="button" className={`${buttonPrimary} w-full`} disabled={tooFew || measuring} onClick={runMeasure}>
            {measuring ? <Spinner /> : null}
            {measure.status === "checking"
              ? "Checking pose stability…"
              : measure.status === "loading"
                ? "Measuring retreat…"
                : "Measure retreat"}
          </button>
          {/* One persistent live region, so screen readers hear the check start and finish. */}
          <div role="status" className="text-[15px]">
            {pinCheck?.running ? (
              <p className="flex items-center gap-2 text-ink-2">
                <Spinner className="text-accent" />
                {measure.status === "checking"
                  ? "Checking pose stability… the measurement starts as soon as it finishes."
                  : "Checking pose stability in the background (usually 20–30 s). You can keep tracing."}
              </p>
            ) : pinCheck?.outcome && !pinCheck.outcome.ok ? (
              <p className="border-l-2 border-warn pl-3">
                Pose stability not checked ({pinCheck.outcome.message}). You can still measure; the result will be
                marked as not pin-checked.
              </p>
            ) : null}
          </div>
          {tooFew ? (
            <p className="text-[15px] text-ink-2">
              Add at least {MIN_FRONT_POINTS} points along the ice front to measure.
            </p>
          ) : null}
        </div>
        {measure.status === "error" ? (
          <ErrorNote title="Could not measure the retreat" message={measure.message} />
        ) : null}
        {measure.status === "ready" && measure.front !== currentKey ? (
          <p className="border-l-2 border-warn pl-3 text-[15px]" role="status">
            The trace changed since this measurement. Press “Measure retreat” again to update it.
          </p>
        ) : null}
        <RetreatPanel retreat={measure.status === "ready" ? measure.retreat : null} pending={measure.status !== "ready"} />
      </div>
    </section>
  );
}
