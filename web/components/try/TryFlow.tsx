"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { LocateStep } from "./LocateStep";
import { PeakClickStep } from "./PeakClickStep";
import { RetreatStep } from "./RetreatStep";
import { UploadStep } from "./UploadStep";
import { CompareSlider } from "../CompareSlider";
import { OverlayControls } from "../OverlayControls";
import { PhotoWithOverlay } from "../PhotoWithOverlay";
import { GUARD_FLAG_TEXT, PosePanel } from "../PosePanel";
import { RenderMeta } from "../RenderMeta";
import { StationMap } from "../StationMap";
import { ErrorNote, Spinner, buttonPrimary, buttonSecondary } from "../Status";
import { type PinCheck, usePinStability } from "./usePinStability";
import { assetUrl, estimatePose, locatePhoto, poseFromClicks, renderPhoto, uploadPhoto } from "@/lib/api";
import { ApiError, errorMessage, formatWait } from "@/lib/errors";
import { peakName } from "@/lib/peaks";
import type { LatLon, LocateResult, PeakClick, PoseResult, RenderResult, UploadedPhoto } from "@/lib/types";

type Step = "upload" | "locate" | "pose" | "click" | "result";

const STEPS: { key: Step; label: string }[] = [
  { key: "upload", label: "Upload" },
  { key: "locate", label: "Locate" },
  { key: "pose", label: "Pose" },
  { key: "result", label: "Compare" },
];

const STEP_INDEX: Record<Step, number> = { upload: 0, locate: 1, pose: 2, click: 2, result: 3 };

export function TryFlow() {
  const [step, setStep] = useState<Step>("upload");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [photo, setPhoto] = useState<UploadedPhoto | null>(null);
  const [locate, setLocate] = useState<LocateResult | null>(null);
  const [locateNote, setLocateNote] = useState<string | null>(null);
  const [pin, setPin] = useState<LatLon | null>(null);
  const [pose, setPose] = useState<PoseResult | null>(null);
  const [firstPose, setFirstPose] = useState<PoseResult | null>(null);
  const headingRef = useRef<HTMLHeadingElement>(null);

  // Move focus to the step heading so screen-reader and keyboard users land on the new step.
  useEffect(() => {
    headingRef.current?.focus();
  }, [step]);

  const upload = async (file: File, caption: string) => {
    setBusy(true);
    setError(null);
    try {
      const p = await uploadPhoto(file, caption);
      setPhoto(p);
      setStep("locate");
      setLocate(null);
      setLocateNote(null);
      const loc = await locatePhoto(p.photo_id).catch((err): LocateResult => {
        // The pin can always be placed by hand, so a locate error only explains why there is no suggestion.
        setLocateNote(locateErrorMessage(err));
        return { status: "skipped", lat: null, lon: null, radius_km: null, place_names: [], confidence: null };
      });
      setLocate(loc);
      setPin(loc.status === "ok" && loc.lat !== null && loc.lon !== null ? { lat: loc.lat, lon: loc.lon } : null);
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(false);
    }
  };

  const runPose = async () => {
    if (!photo || !pin) return;
    setStep("pose");
    setError(null);
    try {
      const result = await estimatePose(photo.photo_id, pin);
      setFirstPose(result);
      setPose(result);
      setStep(result.status === "needs_click" ? "click" : "result");
    } catch (err) {
      setError(errorMessage(err));
      setStep("locate");
    }
  };

  const submitClicks = async (clicks: PeakClick[]) => {
    if (!photo || !pin) return;
    setBusy(true);
    setError(null);
    try {
      const result = await poseFromClicks(photo.photo_id, { ...pin, clicks });
      setPose(result);
      setStep(result.status === "needs_click" ? "click" : "result");
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(false);
    }
  };

  // Pin-stability guard: runs in the background for an automatic pose while the user traces the ice front.
  const pinCheck = usePinStability(photo?.photo_id ?? null, pin, pose?.status === "auto");
  const pinUnstable = pinCheck?.outcome?.ok === true && pinCheck.outcome.result.status === "needs_click";

  // Same click UI as a `needs_click` pose from /pose.
  const confirmWithPeak = () => {
    setPose((p) => (p ? { ...p, status: "needs_click", guard_flags: ["pin_unstable"], guard_reason: "pin_unstable" } : p));
    setError(null);
    setStep("click");
  };

  const restart = () => {
    setStep("upload");
    setPhoto(null);
    setLocate(null);
    setLocateNote(null);
    setPin(null);
    setPose(null);
    setFirstPose(null);
    setError(null);
  };

  const current = STEP_INDEX[step];
  const imageSrc = photo ? assetUrl(photo.image_url) : "";

  return (
    <div>
      <nav aria-label="Progress">
        <ol className="grid grid-cols-4 gap-1">
          {STEPS.map((s, i) => {
            const state = i < current ? "done" : i === current ? "current" : "todo";
            return (
              <li
                key={s.key}
                aria-current={state === "current" ? "step" : undefined}
                className={`px-3 py-3 text-[15px] sm:text-base ${
                  state === "current"
                    ? "bg-accent font-semibold text-on-accent"
                    : state === "done"
                      ? "bg-surface-2 text-ink"
                      : "bg-surface text-ink-2"
                }`}
              >
                {s.label}
                <span className="sr-only">{state === "done" ? " (completed)" : state === "todo" ? " (not started)" : ""}</span>
              </li>
            );
          })}
        </ol>
      </nav>

      <div className="mt-10">
        {step === "upload" ? (
          <>
            <StepHeading ref={headingRef}>Upload a mountain photo</StepHeading>
            <UploadStep busy={busy} error={error} onSubmit={upload} />
          </>
        ) : null}

        {step === "locate" && photo ? (
          <>
            <StepHeading ref={headingRef}>Where was the camera?</StepHeading>
            {locate ? (
              <LocateStep locate={locate} locateNote={locateNote} pin={pin} onPin={setPin} onEstimate={runPose} error={error} />
            ) : (
              <p className="flex items-center gap-3 bg-surface p-5 text-lg" role="status">
                <Spinner className="text-accent" /> Reading the caption for place names…
              </p>
            )}
          </>
        ) : null}

        {step === "pose" ? (
          <>
            <StepHeading ref={headingRef}>Matching the skyline to the terrain</StepHeading>
            <PoseProgress />
          </>
        ) : null}

        {step === "click" && photo && pose ? (
          <>
            <StepHeading ref={headingRef}>Mark one named peak</StepHeading>
            {pose.guard_reason === "pin_unstable" ? (
              <p className="-mt-4 mb-8 max-w-[70ch] text-lg">
                The automatic pose is not stable: moving the camera pin 100 m gives a different heading, so a map pin
                alone is not precise enough here. Pick a peak from the list, then click its summit in the photo.
              </p>
            ) : (
              <p className="-mt-4 mb-8 max-w-[70ch] text-lg">
                The skyline fits {pose.candidates.length} poses about equally well (confidence{" "}
                {Math.round(pose.confidence * 100)}%, below the {Math.round(pose.threshold * 100)}% threshold). Pick a
                peak from the list, then click its summit in the photo.
              </p>
            )}
            <PeakClickStep
              // Remount when the peak list changes so the selected peak and marks never point at stale ids.
              key={pose.peaks.map((p) => p.id).join("|")}
              photo={photo} imageSrc={imageSrc} pose={pose} busy={busy} error={error} onSubmit={submitClicks} />
          </>
        ) : null}

        {step === "result" && photo && pose && pin ? (
          <>
            <StepHeading ref={headingRef}>Camera pose recovered</StepHeading>
            {pinUnstable ? (
              <div role="alert" className="mb-8 border-l-4 border-warn bg-surface p-5">
                <p className="text-lg font-semibold">The pose is not stable yet</p>
                <p className="mt-1 max-w-[70ch] text-[15px]">{GUARD_FLAG_TEXT.pin_unstable}</p>
                <button type="button" className={`${buttonPrimary} mt-4`} onClick={confirmWithPeak}>
                  Mark a peak to confirm the pose
                </button>
              </div>
            ) : null}
            <ResultView
              photo={photo}
              imageSrc={imageSrc}
              pose={pose}
              firstPose={firstPose}
              station={pin}
              pinCheck={pinCheck}
            />
            <div className="mt-10 flex flex-wrap gap-3">
              <button type="button" className={buttonSecondary} onClick={restart}>
                Process another photo
              </button>
              {pose.status === "clicked" ? (
                <button type="button" className={buttonSecondary} onClick={() => setStep("click")}>
                  Adjust peak marks
                </button>
              ) : null}
            </div>
          </>
        ) : null}
      </div>
    </div>
  );
}

function StepHeading({ children, ref }: { children: React.ReactNode; ref: React.Ref<HTMLHeadingElement> }) {
  return (
    <h2 ref={ref} tabIndex={-1} className="mb-8 font-serif text-4xl leading-tight outline-none sm:text-5xl">
      {children}
    </h2>
  );
}

function PoseProgress() {
  const [seconds, setSeconds] = useState(0);
  useEffect(() => {
    const t = setInterval(() => setSeconds((s) => s + 1), 1000);
    return () => clearInterval(t);
  }, []);
  return (
    <div className="bg-night p-6 text-on-night sm:p-8" role="status" aria-live="polite">
      <p className="flex items-center gap-3 text-xl">
        <Spinner className="text-line-photo" /> Rendering terrain skylines and searching heading, tilt, roll and field of
        view…
      </p>
      <p className="mt-3 text-on-night-2 tabular" aria-live="off">
        {seconds} s elapsed · usually about 10 s
      </p>
    </div>
  );
}

function renderKey(photoId: string, station: LatLon, pose: PoseResult): string {
  const { yaw, pitch, roll, fov_deg } = pose.pose;
  return [photoId, station.lat, station.lon, yaw, pitch, roll, fov_deg].join("|");
}

type RenderState =
  | { status: "loading" }
  | { status: "error"; message: string }
  | { status: "ready"; render: RenderResult };

function locateErrorMessage(err: unknown): string {
  if (err instanceof ApiError && err.status === 429) {
    const wait = err.retryAfter;
    return wait
      ? `AI location suggestions are busy or used up for now; they are available again in ${formatWait(wait)}. Place the pin on the map yourself.`
      : "AI location suggestions are busy or used up for now. Place the pin on the map yourself.";
  }
  return errorMessage(err);
}

function renderErrorMessage(err: unknown): string {
  if (err instanceof ApiError) {
    if (err.status === 429) {
      const wait = err.retryAfter;
      return wait
        ? `The terrain renderer is busy. Please wait ${wait} second${wait === 1 ? "" : "s"} and try again.`
        : "The terrain renderer is busy. Please wait a moment and try again.";
    }
    if (err.status === 504) return "Rendering the terrain took too long and was stopped. Try again in a moment.";
    if (err.status === 503) return "The terrain renderer is not available on this server right now.";
  }
  return errorMessage(err);
}

/**
 * Then (the uploaded photo) vs now (a synthetic render of today's terrain from the solved pose).
 * Only mounted for confirmed poses (`auto` or `clicked`), so `needs_click` never triggers a render.
 */
function SyntheticCompare({
  photo,
  imageSrc,
  pose,
  station,
  onSettled,
}: {
  photo: UploadedPhoto;
  imageSrc: string;
  pose: PoseResult;
  station: LatLon;
  /** Called once the render finished or failed; the ice-front step starts after it. */
  onSettled: () => void;
}) {
  const [state, setState] = useState<RenderState>({ status: "loading" });
  const settled = state.status !== "loading";

  useEffect(() => {
    if (settled) onSettled();
  }, [settled, onSettled]);
  const [attempt, setAttempt] = useState(0);
  const confirmed = pose.status !== "needs_click";
  // Primitive deps: a re-created pose object with the same values must not trigger a new render.
  const { yaw, pitch, roll, fov_deg } = pose.pose;

  useEffect(() => {
    if (!confirmed) return;
    const ctrl = new AbortController();
    const body = { lat: station.lat, lon: station.lon, pose: { yaw, pitch, roll, fov_deg } };
    renderPhoto(photo.photo_id, body, ctrl.signal)
      .then((render) => !ctrl.signal.aborted && setState({ status: "ready", render }))
      .catch((err) => !ctrl.signal.aborted && setState({ status: "error", message: renderErrorMessage(err) }));
    return () => ctrl.abort();
  }, [confirmed, photo.photo_id, station.lat, station.lon, yaw, pitch, roll, fov_deg, attempt]);

  if (!confirmed) return null;

  return (
    <section aria-labelledby="synthetic-heading" className="space-y-3 pt-6">
      <h3 id="synthetic-heading" className="font-serif text-2xl">
        Then (photo) vs Now (synthetic terrain render)
      </h3>
      {state.status === "loading" ? (
        <p className="flex items-center gap-3 bg-night p-5 text-lg text-on-night" role="status">
          <Spinner className="text-line-photo" /> Rendering today’s terrain from your camera pose… usually a few seconds
        </p>
      ) : null}
      {state.status === "error" ? (
        <ErrorNote
          title="The synthetic view could not be rendered"
          message={state.message}
          action={
            <button
              type="button"
              className={buttonSecondary}
              onClick={() => {
                setState({ status: "loading" });
                setAttempt((a) => a + 1);
              }}
            >
              Try again
            </button>
          }
        />
      ) : null}
      {state.status === "ready" ? (
        <>
          <CompareSlider
            thenUrl={imageSrc}
            nowUrl={assetUrl(state.render.render_url)}
            yearThen={0}
            yearNow={0}
            glacier="Your photo"
            thenLabel="Then (photo)"
            nowLabel="Synthetic view"
            thenAlt="Your uploaded photo"
            nowAlt="Synthetic terrain render of the same view today, from the recovered camera pose"
            overlaySrc={assetUrl(state.render.outline_url)}
          />
          <RenderMeta render={state.render} />
        </>
      ) : null}
    </section>
  );
}

function ResultView({
  photo,
  imageSrc,
  pose,
  firstPose,
  station,
  pinCheck,
}: {
  photo: UploadedPhoto;
  imageSrc: string;
  pose: PoseResult;
  firstPose: PoseResult | null;
  station: LatLon;
  /** Background pin-stability check; null when the pose needs none (clicked). */
  pinCheck: PinCheck | null;
}) {
  const [showSkyline, setShowSkyline] = useState(true);
  const [showPeaks, setShowPeaks] = useState(true);
  const visible = pose.peaks.filter((p) => p.px);
  const key = renderKey(photo.photo_id, station, pose);
  // Render key whose render has finished (ready or error): the ice-front step follows the render.
  const [settledKey, setSettledKey] = useState<string | null>(null);
  const onSettled = useCallback(() => setSettledKey(key), [key]);

  return (
    <>
    <div className="grid gap-8 lg:grid-cols-[minmax(0,1fr)_400px]">
      <div className="min-w-0 space-y-4">
        <PhotoWithOverlay
          src={imageSrc}
          alt={`Your photo with ${visible.length ? visible.map(peakName).join(", ") : "the terrain skyline"} overlaid`}
          width={photo.width}
          height={photo.height}
          pose={pose}
          showSkyline={showSkyline}
          showPeaks={showPeaks}
        />
        <OverlayControls showSkyline={showSkyline} showPeaks={showPeaks} onSkyline={setShowSkyline} onPeaks={setShowPeaks} />
        {firstPose && firstPose.status === "needs_click" && pose.status === "clicked" ? (
          <p className="text-[15px]">
            Your marks moved the heading from {firstPose.pose.yaw.toFixed(1)}° to {pose.pose.yaw.toFixed(1)}°.
          </p>
        ) : null}
        <SyntheticCompare
          // New photo, station or pose → fresh component, so an old render never shows for a new pose.
          key={key}
          photo={photo}
          imageSrc={imageSrc}
          pose={pose}
          station={station}
          onSettled={onSettled}
        />
      </div>
      <div className="space-y-6">
        <PosePanel pose={pose} />
        <section aria-labelledby="try-map-heading" className="bg-surface">
          <h2 id="try-map-heading" className="p-5 pb-3 font-serif text-2xl sm:px-6">
            Camera and field of view
          </h2>
          <StationMap
            station={station}
            pose={pose.pose}
            peaks={visible}
            label="Map of your camera position with its field of view"
            className="h-[300px]"
          />
        </section>
      </div>
    </div>
    {settledKey === key ? (
      // New photo, station or pose → fresh trace and measurement.
      <RetreatStep key={key} photo={photo} imageSrc={imageSrc} pose={pose} station={station} pinCheck={pinCheck} />
    ) : null}
    </>
  );
}
