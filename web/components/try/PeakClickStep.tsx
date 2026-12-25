"use client";

import { useId, useState } from "react";
import { PhotoWithOverlay } from "../PhotoWithOverlay";
import { ErrorNote, Spinner, buttonPrimary, buttonSecondary } from "../Status";
import { peakLabel, peakName as displayName } from "@/lib/peaks";
import type { PeakClick, PixelPoint, PoseResult, UploadedPhoto } from "@/lib/types";

const MAX_CLICKS = 3;

type Props = {
  photo: UploadedPhoto;
  imageSrc: string;
  pose: PoseResult;
  busy: boolean;
  error: string | null;
  onSubmit: (clicks: PeakClick[]) => void;
};

export function PeakClickStep({ photo, imageSrc, pose, busy, error, onSubmit }: Props) {
  const groupName = useId();
  const helpId = useId();
  const [keyboardActive, setKeyboardActive] = useState(false);
  // Peaks the current pose projects into the frame come first: they are the likeliest to be visible.
  const peaks = [...pose.peaks.filter((p) => p.px), ...pose.peaks.filter((p) => !p.px)];
  const [peakId, setPeakId] = useState<string>(peaks[0]?.id ?? "");
  const [showAll, setShowAll] = useState(false);
  const [clicks, setClicks] = useState<PeakClick[]>([]);
  const [cursor, setCursor] = useState<PixelPoint>([photo.width / 2, photo.height / 3]);
  const [announce, setAnnounce] = useState("");
  const inView = peaks.filter((p) => p.px).length;
  // Long lists (30+ peaks around a ridge) are trimmed to the in-frame ones; marked/selected peaks always stay visible.
  const listed =
    showAll || inView === 0
      ? peaks
      : peaks.filter((p) => p.px || p.id === peakId || clicks.some((c) => c.peak_id === p.id));
  const hidden = peaks.length - listed.length;

  const peakName = (id: string) => {
    const peak = pose.peaks.find((p) => p.id === id);
    return peak ? displayName(peak) : id;
  };
  const full = clicks.length >= MAX_CLICKS && !clicks.some((c) => c.peak_id === peakId);

  const place = (px: PixelPoint) => {
    if (!peakId) return;
    if (full) {
      setAnnounce(`Already ${MAX_CLICKS} peaks marked. Remove one to add another.`);
      return;
    }
    const rounded: PixelPoint = [Math.round(px[0]), Math.round(px[1])];
    setClicks((prev) => [...prev.filter((c) => c.peak_id !== peakId), { peak_id: peakId, px: rounded }]);
    setAnnounce(`${peakName(peakId)} marked at ${rounded[0]}, ${rounded[1]}.`);
    // Move the selection to the next unmarked peak to speed up multi-peak marking.
    const next = listed.find((p) => p.id !== peakId && !clicks.some((c) => c.peak_id === p.id));
    if (next) setPeakId(next.id);
  };

  const onPointer = (e: React.MouseEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    // Display pixels → original photo pixels.
    const x = ((e.clientX - rect.left) / rect.width) * photo.width;
    const y = ((e.clientY - rect.top) / rect.height) * photo.height;
    setCursor([x, y]);
    place([x, y]);
  };

  const onKey = (e: React.KeyboardEvent<HTMLDivElement>) => {
    const step = (e.shiftKey ? 40 : 6) * (photo.width / 1000);
    const moves: Record<string, PixelPoint> = {
      ArrowLeft: [-step, 0],
      ArrowRight: [step, 0],
      ArrowUp: [0, -step],
      ArrowDown: [0, step],
    };
    if (moves[e.key]) {
      e.preventDefault();
      setKeyboardActive(true);
      setCursor(([x, y]) => [
        Math.min(photo.width - 1, Math.max(0, x + moves[e.key][0])),
        Math.min(photo.height - 1, Math.max(0, y + moves[e.key][1])),
      ]);
    } else if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      place(cursor);
    }
  };

  const pct = (p: PixelPoint) => ({ left: `${(p[0] / photo.width) * 100}%`, top: `${(p[1] / photo.height) * 100}%` });

  return (
    <div className="grid gap-8 lg:grid-cols-[minmax(0,8fr)_minmax(0,4fr)]">
      <div>
        <div
          tabIndex={0}
          onFocus={(e) => setKeyboardActive(e.currentTarget.matches(":focus-visible"))}
          onBlur={() => setKeyboardActive(false)}
          role="group"
          aria-roledescription="peak marker"
          aria-label={`Photo. Marking ${peakName(peakId)}.`}
          aria-describedby={helpId}
          onClick={onPointer}
          onKeyDown={onKey}
          className="cursor-crosshair focus-visible:outline-3 focus-visible:outline-offset-4 focus-visible:outline-accent"
        >
          <PhotoWithOverlay
            src={imageSrc}
            alt="Your photo"
            width={photo.width}
            height={photo.height}
            pose={pose}
            showPeaks={false}
            muted
          >
            {clicks.map((c) => (
              <span
                key={c.peak_id}
                className="pointer-events-none absolute -translate-x-1/2 -translate-y-1/2"
                style={pct(c.px)}
                aria-hidden="true"
              >
                <span className="block h-4 w-4 rounded-full bg-line-photo ring-[3px] ring-night" />
                <span className="absolute left-1/2 top-5 -translate-x-1/2 whitespace-nowrap bg-night px-1.5 py-0.5 text-sm font-semibold text-on-night">
                  {peakName(c.peak_id)}
                </span>
              </span>
            ))}
            {keyboardActive ? (
              <span
                className="pointer-events-none absolute h-9 w-9 -translate-x-1/2 -translate-y-1/2"
                style={pct(cursor)}
                aria-hidden="true"
              >
                <span className="absolute left-1/2 top-0 h-full w-[3px] -translate-x-1/2 bg-line-photo" />
                <span className="absolute left-0 top-1/2 h-[3px] w-full -translate-y-1/2 bg-line-photo" />
              </span>
            ) : null}
          </PhotoWithOverlay>
        </div>
        <p id={helpId} className="mt-3 text-[15px] text-ink-2">
          Click the summit of the selected peak. With a keyboard, focus the photo, move the marker with the arrow keys
          (Shift for larger steps) and press Enter to place it.
        </p>
        <p className="sr-only" aria-live="polite">
          {announce}
        </p>
      </div>

      <div className="space-y-6">
        <div>
          <h3 className="text-lg font-semibold">Which peak are you marking?</h3>
          <p className="mt-1 text-[15px] text-ink-2">
            One peak is usually enough. Mark two or three if the result still looks wrong.
          </p>
          <fieldset className="mt-3 space-y-1.5">
            <legend className="sr-only">Peaks near the camera</legend>
            {listed.map((p) => {
              const marked = clicks.some((c) => c.peak_id === p.id);
              return (
                <label
                  key={p.id}
                  className="flex min-h-11 cursor-pointer items-center gap-3 bg-surface px-3 py-2 has-[:checked]:bg-accent has-[:checked]:text-on-accent"
                >
                  <input
                    type="radio"
                    name={groupName}
                    value={p.id}
                    checked={peakId === p.id}
                    onChange={() => setPeakId(p.id)}
                    className="h-4 w-4 accent-[var(--on-accent)]"
                  />
                  <span className="flex-1">
                    <span className="tabular">{peakLabel(p)}</span>
                  </span>
                  {marked ? <span className="text-sm font-semibold">Marked</span> : null}
                </label>
              );
            })}
          </fieldset>
          {hidden > 0 || (showAll && inView > 0 && inView < peaks.length) ? (
            <button
              type="button"
              className="mt-2 min-h-11 px-1 text-[15px] text-accent underline underline-offset-2"
              aria-expanded={showAll}
              onClick={() => setShowAll((v) => !v)}
            >
              {showAll ? "Show only peaks in the frame" : `Show ${hidden} more peak${hidden === 1 ? "" : "s"} outside the current frame`}
            </button>
          ) : null}
        </div>

        {clicks.length ? (
          <ul className="space-y-1.5" aria-label="Marked peaks">
            {clicks.map((c) => (
              <li key={c.peak_id} className="flex items-center justify-between gap-2 text-[15px]">
                <span>
                  {peakName(c.peak_id)} <span className="tabular text-ink-2">({c.px[0]}, {c.px[1]} px)</span>
                </span>
                <button
                  type="button"
                  className="min-h-11 px-3 text-accent underline underline-offset-2"
                  onClick={() => setClicks((prev) => prev.filter((x) => x.peak_id !== c.peak_id))}
                >
                  Remove<span className="sr-only"> {peakName(c.peak_id)}</span>
                </button>
              </li>
            ))}
          </ul>
        ) : null}

        <div className="flex flex-wrap gap-3">
          <button type="button" className={buttonPrimary} disabled={!clicks.length || busy} onClick={() => onSubmit(clicks)}>
            {busy ? <Spinner /> : null}
            {busy ? "Recomputing pose…" : `Recompute pose from ${clicks.length || "the"} peak${clicks.length === 1 ? "" : "s"}`}
          </button>
          {clicks.length ? (
            <button type="button" className={buttonSecondary} onClick={() => setClicks([])} disabled={busy}>
              Clear marks
            </button>
          ) : null}
        </div>
        {error ? <ErrorNote title="Could not recompute the pose" message={error} /> : null}
      </div>
    </div>
  );
}
