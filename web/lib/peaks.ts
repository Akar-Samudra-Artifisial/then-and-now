import type { Peak } from "./types";

const elev = (m: number) => `${Math.round(m).toLocaleString("en-US")} m`;

/** Display name for a peak. Unnamed skyline summits (id `sky-<bin>`) may arrive with an empty or null name. */
export function peakName(peak: Pick<Peak, "name">): string {
  return peak.name?.trim() || "Unnamed peak";
}

/** Name plus elevation, e.g. "Unnamed peak · 2,431 m". */
export function peakLabel(peak: Pick<Peak, "name" | "elev_m">): string {
  return `${peakName(peak)} · ${elev(peak.elev_m)}`;
}

export function formatElevation(m: number): string {
  return elev(m);
}
