import type { LatLon, PixelPoint } from "./types";

const EARTH_R = 6_371_000;
const rad = (d: number) => (d * Math.PI) / 180;
const deg = (r: number) => (r * 180) / Math.PI;

/** Point at `distM` metres from `from` along compass bearing `bearingDeg`. */
export function destination(from: LatLon, bearingDeg: number, distM: number): [number, number] {
  const d = distM / EARTH_R;
  const b = rad(bearingDeg);
  const lat1 = rad(from.lat);
  const lon1 = rad(from.lon);
  const lat2 = Math.asin(Math.sin(lat1) * Math.cos(d) + Math.cos(lat1) * Math.sin(d) * Math.cos(b));
  const lon2 = lon1 + Math.atan2(Math.sin(b) * Math.sin(d) * Math.cos(lat1), Math.cos(d) - Math.sin(lat1) * Math.sin(lat2));
  return [deg(lon2), deg(lat2)];
}

/** Polygon ring [lon, lat][] for the camera's horizontal field of view. */
export function fovWedge(station: LatLon, yawDeg: number, fovDeg: number, radiusM: number): [number, number][] {
  const start = yawDeg - fovDeg / 2;
  const steps = 24;
  const ring: [number, number][] = [[station.lon, station.lat]];
  for (let i = 0; i <= steps; i++) ring.push(destination(station, start + (fovDeg * i) / steps, radiusM));
  ring.push([station.lon, station.lat]);
  return ring;
}

export function circle(center: LatLon, radiusM: number, steps = 64): [number, number][] {
  const ring: [number, number][] = [];
  for (let i = 0; i <= steps; i++) ring.push(destination(center, (360 * i) / steps, radiusM));
  return ring;
}

/** Split a pixel polyline wherever consecutive x values jump more than `maxGap` (masked columns). */
export function splitRuns(points: PixelPoint[], maxGap: number): PixelPoint[][] {
  const runs: PixelPoint[][] = [];
  let run: PixelPoint[] = [];
  for (const p of points) {
    const prev = run[run.length - 1];
    if (prev && Math.abs(p[0] - prev[0]) > maxGap) {
      if (run.length > 1) runs.push(run);
      run = [];
    }
    run.push(p);
  }
  if (run.length > 1) runs.push(run);
  return runs;
}

export function compassLabel(bearing: number): string {
  const names = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"];
  return names[Math.round((((bearing % 360) + 360) % 360) / 22.5) % 16];
}
