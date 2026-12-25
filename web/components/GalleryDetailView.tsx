"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { CompareSlider } from "./CompareSlider";
import { OverlayControls } from "./OverlayControls";
import { PosePanel, RetreatPanel } from "./PosePanel";
import { RenderMeta } from "./RenderMeta";
import { StationMap } from "./StationMap";
import { ErrorNote, buttonSecondary } from "./Status";
import { assetUrl, getGalleryItem } from "@/lib/api";
import { errorMessage } from "@/lib/errors";
import { peakName } from "@/lib/peaks";
import type { GalleryDetail, LatLon } from "@/lib/types";
import { safeHttpUrl } from "@/lib/url";

const NO_FRONT: LatLon[] = [];

type View = "repeat" | "render";

type State = { status: "loading" } | { status: "error"; message: string } | { status: "ready"; item: GalleryDetail };

export function GalleryDetailView({ id }: { id: string }) {
  const [state, setState] = useState<State>({ status: "loading" });
  const [attempt, setAttempt] = useState(0);
  const [showSkyline, setShowSkyline] = useState(true);
  const [showPeaks, setShowPeaks] = useState(true);
  const [view, setView] = useState<View>("repeat");

  useEffect(() => {
    const ctrl = new AbortController();
    getGalleryItem(id, ctrl.signal)
      .then((item) => !ctrl.signal.aborted && setState({ status: "ready", item }))
      .catch((err) => !ctrl.signal.aborted && setState({ status: "error", message: errorMessage(err) }));
    return () => ctrl.abort();
  }, [id, attempt]);

  if (state.status === "loading") return <DetailSkeleton />;
  if (state.status === "error") {
    return (
      <div className="mx-auto max-w-[1360px] px-4 py-16 sm:px-8">
        <ErrorNote
          title="This pair could not be loaded"
          message={state.message}
          action={
            <div className="flex flex-wrap gap-2">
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
              <Link href="/#gallery" className={buttonSecondary}>
                Back to the gallery
              </Link>
            </div>
          }
        />
      </div>
    );
  }

  const { item } = state;
  const visiblePeaks = item.pose.peaks.filter((p) => p.px);
  const frontThen = item.retreat?.front_then ?? NO_FRONT;
  const render = item.render ?? null;
  const rightsUrl = safeHttpUrl(item.rights_url);
  const sourceUrl = safeHttpUrl(item.source_url);

  return (
    <article className="mx-auto max-w-[1360px] px-4 pb-8 pt-8 sm:px-8">
      <Link href="/#gallery" className="text-[15px] text-accent underline-offset-4 hover:underline">
        ← All glaciers
      </Link>
      <h1 className="mt-4 max-w-[22ch] font-serif text-5xl leading-[1.02] tracking-tight sm:text-7xl">
        {item.glacier}, {item.year_then} and {item.year_now}
      </h1>
      <p className="mt-4 max-w-[60ch] text-lg">
        Both photographs were taken from the same station. The camera pose of the {item.year_then} photo was recovered by
        matching its skyline to the terrain model; drag the divider to compare.
      </p>

      <div className="mt-10 grid gap-8 lg:grid-cols-[minmax(0,1fr)_400px]">
        <div className="min-w-0 space-y-4">
          {render ? <ViewSwitch view={view} onChange={setView} /> : null}
          {render && view === "render" ? (
            <CompareSlider
              key="render"
              thenUrl={assetUrl(item.then_url)}
              nowUrl={assetUrl(render.render_url)}
              yearThen={item.year_then}
              yearNow={item.year_now}
              glacier={item.glacier}
              pose={item.pose}
              showSkyline={showSkyline}
              showPeaks={showPeaks}
              initial={50}
              nowLabel="Synthetic view"
              nowAlt={`Synthetic terrain render of ${item.glacier} today, seen from the ${item.year_then} camera pose`}
              overlaySrc={assetUrl(render.outline_url)}
            />
          ) : (
            <CompareSlider
              key="repeat"
              thenUrl={assetUrl(item.then_url)}
              nowUrl={assetUrl(item.now_url)}
              yearThen={item.year_then}
              yearNow={item.year_now}
              glacier={item.glacier}
              pose={item.pose}
              showSkyline={showSkyline}
              showPeaks={showPeaks}
              initial={62}
              priority
            />
          )}
          {render && view === "render" ? <RenderMeta render={render} /> : null}
          <OverlayControls
            showSkyline={showSkyline}
            showPeaks={showPeaks}
            onSkyline={setShowSkyline}
            onPeaks={setShowPeaks}
          />
          <p className="text-sm text-ink-2">
            {item.credit}
            {rightsUrl ? (
              <>
                {" "}
                <a href={rightsUrl} className="text-accent underline underline-offset-2" target="_blank" rel="noopener noreferrer">
                  Rights and credits
                </a>
              </>
            ) : null}
            {sourceUrl ? (
              <>
                {" · "}
                <a
                  href={sourceUrl}
                  className="text-accent underline underline-offset-2"
                  target="_blank"
                  rel="noopener noreferrer"
                >
                  Source<span className="sr-only"> (original archive record, opens in a new tab)</span>
                </a>
              </>
            ) : null}
            {item.pose.overlay_url ? (
              <>
                {" · "}
                <a
                  href={assetUrl(item.pose.overlay_url)}
                  className="text-accent underline underline-offset-2"
                  target="_blank"
                  rel="noreferrer"
                >
                  Raw pipeline overlay
                </a>
              </>
            ) : null}
          </p>
        </div>

        <div className="space-y-6">
          <PosePanel pose={item.pose} />
          <section aria-labelledby="map-heading" className="bg-surface">
            <div className="p-5 pb-3 sm:px-6">
              <h2 id="map-heading" className="font-serif text-2xl">
                Where the camera stood
              </h2>
              <p className="mt-1 text-[15px] text-ink-2 tabular">
                {item.station.lat.toFixed(4)}° N, {Math.abs(item.station.lon).toFixed(4)}° W · wedge shows the field of
                view
                {visiblePeaks.length ? `; ${visiblePeaks.map(peakName).join(", ")} in frame` : ""}
                {frontThen.length > 1 ? `; dashed line marks the ${item.year_then} ice front` : ""}.
              </p>
            </div>
            <StationMap
              station={item.station}
              pose={item.pose.pose}
              peaks={visiblePeaks}
              front={frontThen}
              label={`Map of the camera station for ${item.glacier} with its field of view`}
              className="h-[320px]"
            />
          </section>
          <RetreatPanel retreat={item.retreat} yearThen={item.year_then} />
        </div>
      </div>
    </article>
  );
}

const VIEWS: { key: View; label: string }[] = [
  { key: "repeat", label: "Repeat photo" },
  { key: "render", label: "Terrain render" },
];

/** Segmented control built on native radios: arrow keys move between options. */
function ViewSwitch({ view, onChange }: { view: View; onChange: (v: View) => void }) {
  return (
    <fieldset className="m-0 flex flex-wrap items-center gap-x-3 gap-y-2 border-0 p-0">
      <legend className="float-left mr-1 text-[15px] text-ink-2">Compare the old photo with</legend>
      <div className="flex">
        {VIEWS.map((v) => (
          <label
            key={v.key}
            className="flex min-h-11 cursor-pointer items-center bg-surface px-4 py-2 text-[15px] has-[:checked]:bg-night has-[:checked]:text-on-night has-[:focus-visible]:outline-3 has-[:focus-visible]:outline-offset-2 has-[:focus-visible]:outline-line-photo"
          >
            <input
              type="radio"
              name="compare-view"
              value={v.key}
              checked={view === v.key}
              onChange={() => onChange(v.key)}
              className="sr-only"
            />
            {v.label}
          </label>
        ))}
      </div>
    </fieldset>
  );
}

function DetailSkeleton() {
  return (
    <div className="mx-auto max-w-[1360px] px-4 pt-8 sm:px-8" aria-busy="true" aria-live="polite">
      <p className="sr-only">Loading glacier pair…</p>
      <div className="h-6 w-32 bg-surface" />
      <div className="mt-6 h-16 max-w-xl bg-surface" />
      <div className="mt-10 grid gap-8 lg:grid-cols-[minmax(0,1fr)_400px]">
        <div className="aspect-[3/2] bg-surface" />
        <div className="h-96 bg-surface" />
      </div>
    </div>
  );
}
