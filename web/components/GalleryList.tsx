"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { ErrorNote, buttonSecondary } from "./Status";
import { assetUrl, getGallery } from "@/lib/api";
import { errorMessage } from "@/lib/errors";
import type { GalleryItem } from "@/lib/types";

type State = { status: "loading" } | { status: "error"; message: string } | { status: "ready"; items: GalleryItem[] };

export function useGallery() {
  const [state, setState] = useState<State>({ status: "loading" });
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    const ctrl = new AbortController();
    getGallery(ctrl.signal)
      .then((items) => !ctrl.signal.aborted && setState({ status: "ready", items }))
      .catch((err) => !ctrl.signal.aborted && setState({ status: "error", message: errorMessage(err) }));
    return () => ctrl.abort();
  }, [attempt]);
  const retry = () => {
    setState({ status: "loading" });
    setAttempt((a) => a + 1);
  };
  return { state, retry };
}

export function GalleryList() {
  const { state, retry } = useGallery();

  if (state.status === "loading") {
    return (
      <ul className="grid gap-x-8 gap-y-14 md:grid-cols-2" aria-busy="true" aria-label="Loading glacier pairs">
        {[0, 1, 2, 3].map((i) => (
          <li key={i}>
            <div className="grid grid-cols-2 gap-1">
              <div className="aspect-[4/3] bg-surface" />
              <div className="aspect-[4/3] bg-surface" />
            </div>
            <div className="mt-4 h-8 w-2/3 bg-surface" />
          </li>
        ))}
      </ul>
    );
  }
  if (state.status === "error") {
    return (
      <ErrorNote
        title="The gallery could not be loaded"
        message={state.message}
        action={
          <button type="button" className={buttonSecondary} onClick={retry}>
            Try again
          </button>
        }
      />
    );
  }
  if (!state.items.length) {
    return (
      <div className="bg-surface p-6">
        <p className="text-lg">No glacier pairs have been processed yet.</p>
        <Link href="/try" className="mt-2 inline-block text-accent underline underline-offset-4">
          Process the first one with your own photo
        </Link>
      </div>
    );
  }

  return (
    <ul className="grid gap-x-8 gap-y-16 md:grid-cols-2">
      {state.items.map((item) => (
        <li key={item.id}>
          <Link href={`/g/${encodeURIComponent(item.id)}`} className="group block">
            <div className="grid grid-cols-2 gap-1 overflow-hidden">
              {/* eslint-disable-next-line @next/next/no-img-element -- photos come from the API host */}
              <img
                src={assetUrl(item.then_url)}
                alt={`${item.glacier}, ${item.year_then}`}
                className="aspect-[4/3] w-full object-cover transition-transform duration-500 group-hover:scale-[1.02] motion-reduce:transition-none"
                loading="lazy"
              />
              {/* eslint-disable-next-line @next/next/no-img-element -- photos come from the API host */}
              <img
                src={assetUrl(item.now_url)}
                alt={`${item.glacier}, ${item.year_now}`}
                className="aspect-[4/3] w-full object-cover transition-transform duration-500 group-hover:scale-[1.02] motion-reduce:transition-none"
                loading="lazy"
              />
            </div>
            <h3 className="mt-4 font-serif text-3xl leading-tight group-hover:underline group-hover:underline-offset-4">
              {item.glacier}
            </h3>
            <p className="mt-1 text-[15px] text-ink-2 tabular">
              {item.year_then} → {item.year_now} · {item.year_now - item.year_then} years apart · station{" "}
              {item.station.lat.toFixed(3)}° N, {Math.abs(item.station.lon).toFixed(3)}° W
            </p>
          </Link>
        </li>
      ))}
    </ul>
  );
}
