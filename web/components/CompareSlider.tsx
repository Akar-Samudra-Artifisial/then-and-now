"use client";

import { useId, useState } from "react";
import { Toggle } from "./OverlayControls";
import { SkylineOverlay } from "./SkylineOverlay";
import { useImageSize } from "./useImageSize";
import type { PoseResult } from "@/lib/types";

type Props = {
  thenUrl: string;
  nowUrl: string;
  yearThen: number;
  yearNow: number;
  glacier: string;
  pose?: PoseResult;
  showSkyline?: boolean;
  showPeaks?: boolean;
  /** Initial divider position, percent from the left. */
  initial?: number;
  priority?: boolean;
  /** Corner badge + slider wording for each side; default to the years. */
  thenLabel?: string;
  nowLabel?: string;
  /** Alt text of each image; defaults describe a historic photo and a repeat photograph. */
  thenAlt?: string;
  nowAlt?: string;
  /** Transparent PNG at photo size drawn over both sides (e.g. the 2015 glacier outline). */
  overlaySrc?: string;
  /** Toggle text for the overlay; it starts switched on. */
  overlayLabel?: string;
};

/**
 * Then/now comparison at an identical viewpoint. The "then" photo sits on the left of the
 * divider. A native range input drives the divider, so mouse, touch and keyboard all work.
 */
export function CompareSlider({
  thenUrl,
  nowUrl,
  yearThen,
  yearNow,
  glacier,
  pose,
  showSkyline = false,
  showPeaks = false,
  initial = 50,
  priority,
  thenLabel = String(yearThen),
  nowLabel = String(yearNow),
  thenAlt = `${glacier} in ${yearThen}, historic photograph`,
  nowAlt = `${glacier} in ${yearNow}, repeat photograph from the same station`,
  overlaySrc,
  overlayLabel = "Show 2015 glacier outline",
}: Props) {
  const [pos, setPos] = useState(initial);
  const [showOverlay, setShowOverlay] = useState(true);
  const { size, ref, onLoad, failed, onError } = useImageSize();
  const inputId = useId();
  const aspect = size ? `${size.width} / ${size.height}` : "3 / 2";

  return (
    <figure className="m-0">
      <div className="group relative w-full overflow-hidden bg-night" style={{ aspectRatio: aspect }}>
        {/* eslint-disable-next-line @next/next/no-img-element -- photos come from the API host; overlay needs natural pixel size */}
        <img
          src={nowUrl}
          alt={nowAlt}
          className="absolute inset-0 h-full w-full object-cover"
          loading={priority ? "eager" : "lazy"}
          decoding="async"
        />
        <div className="absolute inset-0" style={{ clipPath: `inset(0 ${100 - pos}% 0 0)` }}>
          {/* eslint-disable-next-line @next/next/no-img-element -- see above */}
          <img
            ref={ref}
            src={thenUrl}
            alt={thenAlt}
            className="absolute inset-0 h-full w-full object-cover"
            onLoad={onLoad}
            onError={onError}
            loading={priority ? "eager" : "lazy"}
            decoding="async"
          />
          {/* The pose was solved on the historic photo, so its overlay lives on that side. */}
          {pose && size ? (
            <SkylineOverlay
              width={size.width}
              height={size.height}
              skyline={pose.skyline_px}
              demSkyline={pose.dem_skyline_px}
              peaks={pose.peaks}
              showSkyline={showSkyline}
              showPeaks={showPeaks}
            />
          ) : null}
        </div>
        {overlaySrc && showOverlay ? (
          // Same pixel grid as both images, so it lines up across the divider. Described by the toggle below.
          // eslint-disable-next-line @next/next/no-img-element -- see above
          <img
            src={overlaySrc}
            alt=""
            className="pointer-events-none absolute inset-0 h-full w-full object-cover"
            decoding="async"
          />
        ) : null}

        <span className="pointer-events-none absolute left-3 top-3 bg-night/85 px-2.5 py-1 font-serif text-lg text-on-night tabular">
          {thenLabel}
        </span>
        <span className="pointer-events-none absolute right-3 top-3 bg-night/85 px-2.5 py-1 font-serif text-lg text-on-night tabular">
          {nowLabel}
        </span>

        <div aria-hidden="true" className="pointer-events-none absolute inset-y-0 w-0" style={{ left: `${pos}%` }}>
          <div className="absolute inset-y-0 -left-[1.5px] w-[3px] bg-on-night" />
          <div className="absolute left-1/2 top-1/2 flex h-11 w-11 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full bg-on-night text-night outline-offset-2 group-has-[input:focus-visible]:outline-3 group-has-[input:focus-visible]:outline-line-photo">
            <svg width="22" height="22" viewBox="0 0 22 22" fill="currentColor">
              <path d="M8 5 2 11l6 6V5Zm6 0v12l6-6-6-6Z" />
            </svg>
          </div>
        </div>

        <label htmlFor={inputId} className="sr-only">
          Compare {thenLabel} and {nowLabel}: move left to show more of {nowLabel}, right to show more of {thenLabel}
        </label>
        <input
          id={inputId}
          type="range"
          min={0}
          max={100}
          step={1}
          value={pos}
          onChange={(e) => setPos(Number(e.target.value))}
          aria-valuetext={`${Math.round(pos)}% ${thenLabel}, ${Math.round(100 - pos)}% ${nowLabel}`}
          className="absolute inset-0 h-full w-full cursor-ew-resize opacity-0"
        />
        {failed ? (
          <p className="absolute inset-0 flex items-center justify-center bg-night p-6 text-center text-on-night">
            The photo could not be loaded. Reload the page or check the API connection.
          </p>
        ) : null}
      </div>
      {overlaySrc ? (
        <figcaption className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-2">
          <Toggle checked={showOverlay} onChange={setShowOverlay}>
            {overlayLabel}
          </Toggle>
          {showOverlay ? (
            <span className="flex items-center gap-1.5 text-sm text-ink-2">
              <svg width="28" height="8" aria-hidden="true">
                <line x1="0" y1="4" x2="28" y2="4" stroke="#00e5ff" strokeWidth="4" />
              </svg>
              USGS 2015 glacier margin, hidden where terrain blocks the view
            </span>
          ) : null}
        </figcaption>
      ) : null}
    </figure>
  );
}
