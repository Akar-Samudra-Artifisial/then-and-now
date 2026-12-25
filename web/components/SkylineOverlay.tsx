import { splitRuns } from "@/lib/geo";
import { peakName } from "@/lib/peaks";
import type { Peak, PixelPoint } from "@/lib/types";

type Props = {
  width: number;
  height: number;
  skyline: PixelPoint[];
  demSkyline: PixelPoint[];
  peaks: Peak[];
  showSkyline: boolean;
  showPeaks: boolean;
  /** Dim the overlay, e.g. while a pose is still unconfirmed. */
  muted?: boolean;
};

const toPoints = (run: PixelPoint[]) => run.map(([x, y]) => `${x},${y}`).join(" ");

/**
 * Draws photo skyline (yellow) and DEM skyline (red) in ORIGINAL photo pixel space.
 * The SVG viewBox equals the photo size, so it scales with the displayed image.
 */
export function SkylineOverlay({ width, height, skyline, demSkyline, peaks, showSkyline, showPeaks, muted }: Props) {
  const stroke = Math.max(2, width / 420);
  const font = Math.max(14, width / 55);
  const visiblePeaks = peaks.filter((p): p is Peak & { px: PixelPoint } => p.px !== null);

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      preserveAspectRatio="none"
      className={`pointer-events-none absolute inset-0 h-full w-full ${muted ? "opacity-55" : ""}`}
      aria-hidden="true"
    >
      {showSkyline ? (
        <g fill="none" strokeLinejoin="round" strokeLinecap="round">
          {splitRuns(skyline, 14).map((run, i) => (
            <polyline key={`p${i}`} points={toPoints(run)} stroke="var(--line-photo)" strokeWidth={stroke} />
          ))}
          {splitRuns(demSkyline, 24).map((run, i) => (
            <polyline
              key={`d${i}`}
              points={toPoints(run)}
              stroke="var(--line-dem)"
              strokeWidth={stroke}
              strokeDasharray={`${stroke * 4} ${stroke * 2.5}`}
            />
          ))}
        </g>
      ) : null}
      {showPeaks
        ? visiblePeaks.map((p) => {
            const [x, y] = p.px;
            const labelY = Math.max(font * 1.4, y - font * 0.9);
            const anchor = x > width * 0.8 ? "end" : x < width * 0.2 ? "start" : "middle";
            return (
              <g key={p.id}>
                <circle cx={x} cy={y} r={stroke * 2.6} fill="var(--line-dem)" stroke="#101a19" strokeWidth={stroke * 0.8} />
                <text
                  x={x}
                  y={labelY}
                  textAnchor={anchor}
                  fontSize={font}
                  fontFamily="var(--font-public-sans), system-ui, sans-serif"
                  fontWeight={600}
                  fill="#ffffff"
                  stroke="#101a19"
                  strokeWidth={font * 0.22}
                  paintOrder="stroke"
                >
                  {peakName(p)}
                </text>
              </g>
            );
          })
        : null}
    </svg>
  );
}
