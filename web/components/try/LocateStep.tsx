"use client";

import { useId, useState } from "react";
import { StationMap } from "../StationMap";
import { ErrorNote, buttonPrimary } from "../Status";
import type { LatLon, LocateResult } from "@/lib/types";

type Props = {
  locate: LocateResult;
  /** Why there is no suggestion when the locate call itself failed (e.g. 429 with the wait time). */
  locateNote?: string | null;
  pin: LatLon | null;
  onPin: (ll: LatLon) => void;
  onEstimate: () => void;
  error: string | null;
};

// Rough Glacier National Park bounds, used only to warn about off-area pins.
const inPark = (ll: LatLon) => ll.lat > 48.2 && ll.lat < 49.1 && ll.lon > -114.6 && ll.lon < -113.2;

export function LocateStep({ locate, locateNote = null, pin, onPin, onEstimate, error }: Props) {
  const latId = useId();
  const lonId = useId();
  const [latText, setLatText] = useState(pin ? pin.lat.toFixed(5) : "");
  const [lonText, setLonText] = useState(pin ? pin.lon.toFixed(5) : "");
  const [syncedPin, setSyncedPin] = useState(pin);

  // Keep the text fields in step with map clicks (derived during render, not in an effect).
  if (pin !== syncedPin) {
    setSyncedPin(pin);
    if (pin) {
      setLatText(pin.lat.toFixed(5));
      setLonText(pin.lon.toFixed(5));
    }
  }

  const commitTyped = (lat: string, lon: string) => {
    const la = Number(lat);
    const lo = Number(lon);
    if (lat.trim() && lon.trim() && Number.isFinite(la) && Number.isFinite(lo) && Math.abs(la) <= 90 && Math.abs(lo) <= 180) {
      onPin({ lat: la, lon: lo });
    }
  };

  const estimate =
    locate.status === "ok" && locate.lat !== null && locate.lon !== null
      ? { lat: locate.lat, lon: locate.lon, radius_km: locate.radius_km ?? 5 }
      : null;

  return (
    <div className="grid gap-8 lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)]">
      <div className="space-y-6">
        {locate.status === "ok" ? (
          <section aria-labelledby="vlm-heading" className="bg-surface p-5">
            <h3 id="vlm-heading" className="text-lg font-semibold">
              Location suggested from the caption
            </h3>
            <p className="mt-2 text-[15px]">
              Places recognised: <strong>{locate.place_names.join(", ") || "none"}</strong>
            </p>
            <p className="mt-1 text-[15px] tabular text-ink-2">
              Within about {locate.radius_km ?? "?"} km · model confidence{" "}
              {locate.confidence !== null ? `${Math.round(locate.confidence * 100)}%` : "not reported"}
            </p>
            <p className="mt-3 text-[15px]">
              The pin starts at the suggested spot. Move it if you know where the photographer stood.
            </p>
          </section>
        ) : (
          <section aria-labelledby="vlm-heading" className="bg-surface p-5">
            <h3 id="vlm-heading" className="text-lg font-semibold">
              VLM unavailable
            </h3>
            {locateNote ? (
              <p className="mt-2 text-[15px]" role="status">
                {locateNote}
              </p>
            ) : null}
            <p className="mt-2 text-[15px]">
              No location was read from the caption (it was empty, or the vision model is offline). Click the map where
              the camera stood, or type the coordinates.
            </p>
          </section>
        )}

        <fieldset className="grid grid-cols-2 gap-3">
          <legend className="mb-2 text-[15px] font-semibold">Camera position (decimal degrees)</legend>
          <div>
            <label htmlFor={latId} className="block text-sm text-ink-2">
              Latitude
            </label>
            <input
              id={latId}
              inputMode="decimal"
              value={latText}
              onChange={(e) => setLatText(e.target.value)}
              onBlur={() => commitTyped(latText, lonText)}
              className="mt-1 w-full bg-white p-2.5 tabular outline-2 outline-surface-2 focus-visible:outline-3 focus-visible:outline-accent"
              placeholder="48.59"
            />
          </div>
          <div>
            <label htmlFor={lonId} className="block text-sm text-ink-2">
              Longitude
            </label>
            <input
              id={lonId}
              inputMode="decimal"
              value={lonText}
              onChange={(e) => setLonText(e.target.value)}
              onBlur={() => commitTyped(latText, lonText)}
              className="mt-1 w-full bg-white p-2.5 tabular outline-2 outline-surface-2 focus-visible:outline-3 focus-visible:outline-accent"
              placeholder="-113.70"
            />
          </div>
        </fieldset>
        {pin && !inPark(pin) ? (
          <p className="text-[15px] font-medium text-warn">
            This pin is outside Glacier National Park. Terrain data covers the park only, so the pose may fail.
          </p>
        ) : null}

        <button type="button" className={buttonPrimary} disabled={!pin} onClick={onEstimate}>
          Estimate camera pose
        </button>
        {!pin ? <p className="text-sm text-ink-2">Place a pin first.</p> : null}
        {error ? <ErrorNote title="Pose estimation failed" message={error} /> : null}
      </div>

      <StationMap
        station={pin}
        estimate={estimate}
        onPick={onPin}
        label="Map: click to place the camera position"
        className="h-[360px] lg:h-[520px]"
      />
    </div>
  );
}
