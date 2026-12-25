"use client";

import { useEffect, useRef, useState } from "react";
import type { GeoJSONSource, Map as MlMap, Marker } from "maplibre-gl";
import { circle, fovWedge } from "@/lib/geo";
import { peakName } from "@/lib/peaks";
import type { CameraPose, LatLon, Peak } from "@/lib/types";

const STYLE_URL = "https://tiles.openfreemap.org/styles/liberty";
const GNP_CENTER: LatLon = { lat: 48.68, lon: -113.8 };
const WEDGE_M = 7000;

type Props = {
  station: LatLon | null;
  pose?: CameraPose | null;
  peaks?: Peak[];
  /** Historic ice front on the ground, drawn as a dashed line. */
  front?: LatLon[];
  estimate?: { lat: number; lon: number; radius_km: number } | null;
  /** When set, clicking the map places the camera pin. */
  onPick?: (ll: LatLon) => void;
  label: string;
  className?: string;
};

type FC = GeoJSON.FeatureCollection;
const empty: FC = { type: "FeatureCollection", features: [] };

function wedgeData(station: LatLon | null, pose?: CameraPose | null): FC {
  if (!station || !pose) return empty;
  return {
    type: "FeatureCollection",
    features: [
      {
        type: "Feature",
        properties: {},
        geometry: { type: "Polygon", coordinates: [fovWedge(station, pose.yaw, pose.fov_deg, WEDGE_M)] },
      },
    ],
  };
}

function estimateData(est: Props["estimate"]): FC {
  if (!est) return empty;
  return {
    type: "FeatureCollection",
    features: [
      { type: "Feature", properties: {}, geometry: { type: "Polygon", coordinates: [circle(est, est.radius_km * 1000)] } },
    ],
  };
}

function peakData(peaks: Peak[] = []): FC {
  return {
    type: "FeatureCollection",
    features: peaks.map((p) => ({
      type: "Feature",
      properties: { name: peakName(p) },
      geometry: { type: "Point", coordinates: [p.lon, p.lat] },
    })),
  };
}

function frontData(front: LatLon[] = []): FC {
  if (front.length < 2) return empty;
  return {
    type: "FeatureCollection",
    features: [
      {
        type: "Feature",
        properties: {},
        geometry: { type: "LineString", coordinates: front.map((p) => [p.lon, p.lat]) },
      },
    ],
  };
}

export function StationMap({ station, pose, peaks, front, estimate, onPick, label, className }: Props) {
  const containerRef = useRef<HTMLDivElement>(null);
  const mapRef = useRef<MlMap | null>(null);
  const markerRef = useRef<Marker | null>(null);
  const onPickRef = useRef(onPick);
  const [ready, setReady] = useState(false);
  const [failed, setFailed] = useState<string | null>(null);

  useEffect(() => {
    onPickRef.current = onPick;
  }, [onPick]);

  // Create the map once.
  useEffect(() => {
    let cancelled = false;
    let map: MlMap | null = null;
    (async () => {
      const maplibregl = (await import("maplibre-gl")).default;
      if (cancelled || !containerRef.current) return;
      try {
        map = new maplibregl.Map({
          container: containerRef.current,
          style: STYLE_URL,
          center: [GNP_CENTER.lon, GNP_CENTER.lat],
          zoom: 8.5,
          attributionControl: { compact: false },
          cooperativeGestures: true,
        });
      } catch {
        setFailed("The map needs WebGL, which this browser has turned off.");
        return;
      }
      mapRef.current = map;
      map.addControl(new maplibregl.NavigationControl({ showCompass: true }), "top-right");
      markerRef.current = new maplibregl.Marker({ color: "#0b5d73" });
      map.on("click", (e) => onPickRef.current?.({ lat: e.lngLat.lat, lon: e.lngLat.lng }));
      map.on("error", (e) => {
        if (!map?.isStyleLoaded()) setFailed(`Basemap could not load (${e.error?.message ?? "network error"}).`);
      });
      map.on("load", () => {
        if (!map) return;
        map.addSource("estimate", { type: "geojson", data: empty });
        map.addSource("wedge", { type: "geojson", data: empty });
        map.addSource("peaks", { type: "geojson", data: empty });
        map.addSource("front", { type: "geojson", data: empty });
        map.addLayer({ id: "estimate-fill", type: "fill", source: "estimate", paint: { "fill-color": "#0b5d73", "fill-opacity": 0.12 } });
        map.addLayer({ id: "estimate-line", type: "line", source: "estimate", paint: { "line-color": "#0b5d73", "line-width": 2, "line-dasharray": [2, 2] } });
        map.addLayer({ id: "wedge-fill", type: "fill", source: "wedge", paint: { "fill-color": "#ff5a36", "fill-opacity": 0.22 } });
        map.addLayer({ id: "wedge-line", type: "line", source: "wedge", paint: { "line-color": "#c2381a", "line-width": 2 } });
        map.addLayer({
          id: "front-casing",
          type: "line",
          source: "front",
          layout: { "line-cap": "round", "line-join": "round" },
          paint: { "line-color": "#ffffff", "line-width": 6 },
        });
        map.addLayer({
          id: "front-line",
          type: "line",
          source: "front",
          layout: { "line-join": "round" },
          paint: { "line-color": "#0b5d73", "line-width": 3, "line-dasharray": [2, 1] },
        });
        map.addLayer({
          id: "peaks",
          type: "circle",
          source: "peaks",
          paint: { "circle-radius": 5, "circle-color": "#ffffff", "circle-stroke-color": "#15211f", "circle-stroke-width": 2 },
        });
        setReady(true);
      });
    })();
    return () => {
      cancelled = true;
      map?.remove();
      mapRef.current = null;
      setReady(false);
    };
  }, []);

  // Sync data.
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !ready) return;
    (map.getSource("wedge") as GeoJSONSource | undefined)?.setData(wedgeData(station, pose));
    (map.getSource("estimate") as GeoJSONSource | undefined)?.setData(estimateData(estimate));
    (map.getSource("peaks") as GeoJSONSource | undefined)?.setData(peakData(peaks));
    (map.getSource("front") as GeoJSONSource | undefined)?.setData(frontData(front));
    const marker = markerRef.current;
    if (marker) {
      if (station) marker.setLngLat([station.lon, station.lat]).addTo(map);
      else marker.remove();
    }
  }, [ready, station, pose, peaks, front, estimate]);

  // Frame the view when the station or estimate changes (not on every pose tweak).
  const frameKey = `${station?.lat.toFixed(4)}:${station?.lon.toFixed(4)}:${estimate?.lat}:${estimate?.radius_km}:${pose ? "p" : ""}`;
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !ready) return;
    const pts: [number, number][] = [];
    if (station) pts.push([station.lon, station.lat]);
    if (station && pose) pts.push(...fovWedge(station, pose.yaw, pose.fov_deg, WEDGE_M));
    if (estimate) pts.push(...circle(estimate, estimate.radius_km * 1000, 8));
    if (!pts.length) return;
    const lons = pts.map((p) => p[0]);
    const lats = pts.map((p) => p[1]);
    if (pts.length === 1) {
      map.easeTo({ center: pts[0], zoom: 11 });
      return;
    }
    map.fitBounds(
      [
        [Math.min(...lons), Math.min(...lats)],
        [Math.max(...lons), Math.max(...lats)],
      ],
      { padding: { top: 56, bottom: 40, left: 40, right: 64 }, maxZoom: 12.5, duration: 600 },
    );
    // frameKey summarises station/estimate/pose presence; the objects themselves change identity often.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ready, frameKey]);

  return (
    <div className={`relative bg-surface ${className ?? ""}`}>
      {/* h-full/w-full, not absolute: maplibre's unlayered CSS forces position: relative on the container. */}
      <div ref={containerRef} role="region" aria-label={label} className="h-full w-full" />
      {failed ? (
        <p className="absolute inset-0 flex items-center justify-center p-6 text-center text-ink-2">{failed}</p>
      ) : null}
    </div>
  );
}
