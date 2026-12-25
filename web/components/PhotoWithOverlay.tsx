"use client";

import { SkylineOverlay } from "./SkylineOverlay";
import type { PoseResult } from "@/lib/types";

type Props = {
  src: string;
  alt: string;
  width: number;
  height: number;
  pose?: PoseResult | null;
  showSkyline?: boolean;
  showPeaks?: boolean;
  muted?: boolean;
  children?: React.ReactNode;
};

/** A photo at its natural aspect ratio with the pose overlay in original-pixel space. */
export function PhotoWithOverlay({ src, alt, width, height, pose, showSkyline = true, showPeaks = true, muted, children }: Props) {
  return (
    <div className="relative w-full overflow-hidden bg-night" style={{ aspectRatio: `${width} / ${height}` }}>
      {/* eslint-disable-next-line @next/next/no-img-element -- uploaded photo (blob or API URL) */}
      <img src={src} alt={alt} className="absolute inset-0 h-full w-full object-fill" />
      {pose ? (
        <SkylineOverlay
          width={width}
          height={height}
          skyline={pose.skyline_px}
          demSkyline={pose.dem_skyline_px}
          peaks={pose.peaks}
          showSkyline={showSkyline}
          showPeaks={showPeaks}
          muted={muted}
        />
      ) : null}
      {children}
    </div>
  );
}
