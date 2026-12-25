import type { RenderResult } from "@/lib/types";

/** NAIP must drape at least this fraction of the terrain to be credited without a caveat. */
const FULL_COVERAGE = 0.98;

function pct(fraction: number): number {
  // Floor so a near-perfect score never reads as a perfect one.
  return Math.floor(Math.min(1, Math.max(0, fraction)) * 100);
}

function isFraction(v: unknown): v is number {
  return typeof v === "number" && Number.isFinite(v);
}

function scoreText(render: RenderResult): { visible: string; spoken: string } {
  const { sky_iou: iou, coverage } = render.alignment;
  if (!isFraction(iou)) {
    const t = "Skyline match: not available (too little skyline detected)";
    return { visible: t, spoken: t };
  }
  if (!isFraction(coverage)) {
    return { visible: `Skyline match: ${pct(iou)}%`, spoken: `Skyline match ${pct(iou)} percent` };
  }
  return {
    visible: `Skyline match: ${pct(iou)}% (${pct(coverage)}% of columns)`,
    spoken: `Skyline match ${pct(iou)} percent, measured on ${pct(coverage)} percent of the photo columns`,
  };
}

function imageryText(render: RenderResult): string {
  const { source, year, coverage } = render.imagery;
  if (source !== "NAIP") return "Shaded relief (no aerial imagery)";
  const name = `USDA NAIP${year ? ` ${year}` : ""}`;
  if (isFraction(coverage) && coverage < FULL_COVERAGE) {
    return `Imagery: ${name} (${pct(coverage)}% of terrain; rest shaded relief)`;
  }
  return `Imagery: ${name}`;
}

/** Skyline-match score and imagery credit under a synthetic "today" render. */
export function RenderMeta({ render }: { render: RenderResult }) {
  const score = scoreText(render);
  return (
    <div className="space-y-1 text-sm text-ink-2">
      <p>
        <span className="tabular" aria-hidden="true">
          {score.visible}
        </span>
        <span className="sr-only">{score.spoken}.</span>
        {" · "}
        {imageryText(render)}
        {" · "}Terrain: modern elevation model, not a photograph.
      </p>
      <p>Skyline match: overlap between the photo&apos;s skyline and the rendered terrain.</p>
    </div>
  );
}
