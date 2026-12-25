import { compassLabel } from "@/lib/geo";
import type { GuardFlag, PoseResult, PoseStatus, Retreat, RetreatReason, RetreatWarningCode } from "@/lib/types";

const STATUS: Record<PoseStatus, { label: string; note: string; tone: string }> = {
  auto: {
    label: "Solved automatically",
    note: "Skyline match cleared the confidence threshold without help.",
    tone: "bg-ok text-white",
  },
  clicked: {
    label: "Confirmed by peak clicks",
    note: "Named peaks marked in the photo picked the correct pose.",
    tone: "bg-accent text-on-accent",
  },
  needs_click: {
    label: "Needs a peak click",
    note: "Several poses fit the skyline almost equally well. Mark one named peak to choose.",
    tone: "bg-warn text-white",
  },
};

const fmt = (n: number, digits = 1) => n.toFixed(digits);

export function PoseStatusBadge({ status }: { status: PoseStatus }) {
  return <span className={`inline-block px-2.5 py-1 text-sm font-semibold ${STATUS[status].tone}`}>{STATUS[status].label}</span>;
}

export function PosePanel({ pose, heading = "Camera pose" }: { pose: PoseResult; heading?: string }) {
  const { yaw, pitch, roll, fov_deg } = pose.pose;
  const pct = Math.round(pose.confidence * 100);
  const thr = Math.round(pose.threshold * 100);
  const passed = pose.confidence >= pose.threshold;

  return (
    <section aria-labelledby="pose-heading" className="bg-surface p-5 sm:p-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h2 id="pose-heading" className="font-serif text-2xl">
          {heading}
        </h2>
        <PoseStatusBadge status={pose.status} />
      </div>
      <p className="mt-2 text-[15px] text-ink-2">
        {pose.guard_reason === "pin_unstable" ? GUARD_FLAG_TEXT.pin_unstable : STATUS[pose.status].note}
      </p>

      <dl className="mt-5 grid grid-cols-2 gap-x-6 gap-y-4 tabular">
        <div>
          <dt className="text-sm text-ink-2">Heading (yaw)</dt>
          <dd className="text-2xl font-semibold">
            {fmt(yaw)}° <span className="text-base font-normal text-ink-2">{compassLabel(yaw)}</span>
          </dd>
        </div>
        <div>
          <dt className="text-sm text-ink-2">Field of view</dt>
          <dd className="text-2xl font-semibold">{fmt(fov_deg)}°</dd>
        </div>
        <div>
          <dt className="text-sm text-ink-2">Tilt (pitch)</dt>
          <dd className="text-2xl font-semibold">{fmt(pitch)}°</dd>
        </div>
        <div>
          <dt className="text-sm text-ink-2">Roll</dt>
          <dd className="text-2xl font-semibold">{fmt(roll)}°</dd>
        </div>
      </dl>

      <div className="mt-6">
        <div className="flex items-baseline justify-between gap-3 text-[15px]">
          <span id="conf-label">Match confidence</span>
          <span className="tabular font-semibold">
            {pct}% <span className="font-normal text-ink-2">· threshold {thr}%</span>
          </span>
        </div>
        <div
          data-ui
          role="meter"
          aria-labelledby="conf-label"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={pct}
          aria-valuetext={`${pct}%, ${passed ? "above" : "below"} the ${thr}% threshold`}
          className="relative mt-2 h-3 bg-surface-2"
        >
          <div className={`h-full ${passed ? "bg-ok" : "bg-warn"}`} style={{ width: `${pct}%` }} />
          <div className="absolute -top-1 h-5 w-[3px] bg-ink" style={{ left: `calc(${thr}% - 1.5px)` }} aria-hidden="true" />
        </div>
      </div>

      {pose.candidates.length > 1 ? (
        <details className="mt-6 text-[15px]">
          <summary className="cursor-pointer font-medium">Other candidate poses ({pose.candidates.length})</summary>
          <table className="mt-3 w-full text-left tabular">
            <caption className="sr-only">Candidate poses ranked by skyline cost (lower is better)</caption>
            <thead className="text-sm text-ink-2">
              <tr>
                <th scope="col" className="py-1 font-normal">Yaw</th>
                <th scope="col" className="py-1 font-normal">Pitch</th>
                <th scope="col" className="py-1 font-normal">FoV</th>
                <th scope="col" className="py-1 text-right font-normal">Cost</th>
              </tr>
            </thead>
            <tbody>
              {pose.candidates.map((c) => {
                const chosen = Math.abs(c.yaw - yaw) < 0.01 && Math.abs(c.fov_deg - fov_deg) < 0.01;
                return (
                  <tr key={c.id} className={chosen ? "font-semibold" : undefined}>
                    <td className="py-1">
                      {fmt(c.yaw)}°{chosen ? <span className="sr-only"> (selected)</span> : null}
                    </td>
                    <td className="py-1">{fmt(c.pitch)}°</td>
                    <td className="py-1">{fmt(c.fov_deg)}°</td>
                    <td className="py-1 text-right">{c.cost.toFixed(3)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </details>
      ) : null}
    </section>
  );
}

const RETREAT_REASON: Record<RetreatReason, string> = {
  uncertainty_too_large: "The uncertainty band is wider than ±100 m, too wide to report a number honestly.",
  too_few_valid_rays: "Less than 60% of the traced ice front lands on measurable terrain.",
  pose_unconfirmed: "The camera pose is not confirmed by the skyline match, so distances would be unreliable.",
  reference_ambiguous: "No 2015 glacier outline lies close enough to the traced ice front to measure against.",
  pin_sensitive:
    "The result changes a lot if the camera pin moves 100 m, so it is shown as qualitative instead of a number.",
  front_inside_1966:
    "Most of the traced front lies inside the 1966 glacier outline, where an older front should not be — check the trace and the camera pin.",
};

/** Short, plain-English meaning of each pin-stability guard flag. */
export const GUARD_FLAG_TEXT: Record<GuardFlag, string> = {
  pin_unstable:
    "Pose not stable: moving the camera pin 100 m gives a different heading, so the automatic pose needs a peak click to be trusted.",
  retreat_pin_sensitive: "Result changes a lot if the camera pin moves 100 m — shown as qualitative.",
  front_inside_1966: "Traced front lies mostly inside the 1966 outline — likely a wrong trace or camera pin.",
};

const isGuardFlag = (f: string): f is GuardFlag => Object.hasOwn(GUARD_FLAG_TEXT, f);

const RETREAT_WARNING: Record<RetreatWarningCode, string> = {
  reference_glacier_inferred:
    "The reference glacier was inferred from the nearest 2015 outline, because the photo carries no glacier name.",
};

const warningText = (w: string) => (Object.hasOwn(RETREAT_WARNING, w) ? RETREAT_WARNING[w as RetreatWarningCode] : w);

type RetreatPanelProps = {
  /** Null/undefined → no measurement for this photo. */
  retreat?: Retreat | null;
  yearThen?: number;
  /** No result yet because the user still has to trace the ice front and measure (upload flow). */
  pending?: boolean;
};

export function RetreatPanel({ retreat, yearThen, pending = false }: RetreatPanelProps) {
  const since = yearThen ? ` since ${yearThen}` : "";
  const refYear = retreat?.reference_year ?? 2015;

  return (
    <section aria-labelledby="retreat-heading" className="bg-night p-5 text-on-night sm:p-6">
      <h2 id="retreat-heading" className="font-serif text-2xl">
        Ice-margin retreat
      </h2>

      {retreat?.status === "measured" ? (
        <>
          <p className="mt-3 text-[15px] text-on-night-2">
            Glacier front retreat{since}, measured to the {refYear} USGS margin
            {retreat.reference_glacier ? ` of ${retreat.reference_glacier}` : ""}
          </p>
          <p
            className="mt-2 font-serif text-5xl tabular"
            aria-label={`About ${retreat.retreat_m} metres, minus ${retreat.minus_m} plus ${retreat.plus_m} metres`}
          >
            ≈{retreat.retreat_m} m{" "}
            <span className="text-2xl text-on-night-2">
              (−{retreat.minus_m}/+{retreat.plus_m} m)
            </span>
          </p>
          <p className="mt-3 text-[15px] tabular text-on-night-2">
            {Math.round(retreat.valid_fraction * 100)}% of the traced ice front could be measured.
          </p>
        </>
      ) : retreat?.status === "qualitative" ? (
        <>
          <p className="mt-3 font-serif text-3xl">
            {retreat.direction === "retreated" ? "Retreat visible, not measurable" : "Retreat not measurable"}
          </p>
          <p className="mt-2 text-[15px] text-on-night-2">
            {retreat.reason ? RETREAT_REASON[retreat.reason] : "The measurement did not pass the quality checks."}
          </p>
        </>
      ) : pending ? (
        <>
          <p className="mt-3 font-serif text-3xl text-on-night-2">Not measured yet</p>
          <p className="mt-2 text-[15px] text-on-night-2">
            Trace the foot of the ice front on your photo, then press “Measure retreat”.
          </p>
        </>
      ) : (
        <p className="mt-3 font-serif text-3xl text-on-night-2">No measurement available</p>
      )}

      {retreat?.margin_geometry === "lateral" ? (
        <p className="mt-2 text-[15px] text-on-night-2">
          This trace follows the side of the glacier, not its terminus: the result describes lateral shrinkage and is
          not comparable with published terminus retreat.
        </p>
      ) : null}

      {retreat?.guard_flags?.length ? (
        <ul className="mt-4 space-y-1 border-l-2 border-warn pl-3 text-[15px]" aria-label="Pin-stability checks">
          {retreat.guard_flags.filter(isGuardFlag).map((f) => (
            <li key={f}>
              <span className="sr-only">Check failed: </span>
              {GUARD_FLAG_TEXT[f]}
            </li>
          ))}
        </ul>
      ) : null}

      {retreat?.guard_checked === false ? (
        <p className="mt-4 border-l-2 border-warn pl-3 text-[15px]">
          Pin not checked: this number was not tested for camera-pin errors (moving the pin 100 m), so treat it as
          provisional.
        </p>
      ) : null}

      {retreat?.warnings.length ? (
        <ul className="mt-4 space-y-1 border-l-2 border-warn pl-3 text-[15px]">
          {retreat.warnings.map((w) => (
            <li key={w}>
              <span className="sr-only">Warning: </span>
              {warningText(w)}
            </li>
          ))}
        </ul>
      ) : null}

      {retreat ? (
        <p className="mt-4 text-sm text-on-night-2">
          {retreat.status === "measured"
            ? "Interval reflects camera-pose uncertainty only; ice surface uses a modern DEM."
            : `Checked against the ${refYear} USGS glacier outline; ice surface uses a modern DEM.`}
        </p>
      ) : null}
    </section>
  );
}
