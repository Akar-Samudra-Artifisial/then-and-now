"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { CompareSlider } from "./CompareSlider";
import { assetUrl, getGallery, getGalleryItem } from "@/lib/api";
import type { GalleryDetail } from "@/lib/types";

/** Large interactive comparison of the first gallery pair, with its skyline overlay. */
export function HeroCompare() {
  const [item, setItem] = useState<GalleryDetail | null>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    const ctrl = new AbortController();
    getGallery(ctrl.signal)
      .then((items) => (items[0] ? getGalleryItem(items[0].id, ctrl.signal) : Promise.reject(new Error("empty"))))
      .then((d) => !ctrl.signal.aborted && setItem(d))
      .catch(() => !ctrl.signal.aborted && setFailed(true));
    return () => ctrl.abort();
  }, []);

  if (failed) {
    return (
      <div className="flex aspect-[3/2] items-center justify-center bg-surface p-6 text-center text-ink-2">
        Sample pair unavailable. The gallery below lists every processed glacier.
      </div>
    );
  }
  if (!item) return <div className="aspect-[1260/714] bg-surface" aria-busy="true" aria-label="Loading sample pair" />;

  return (
    <div>
      <CompareSlider
        thenUrl={assetUrl(item.then_url)}
        nowUrl={assetUrl(item.now_url)}
        yearThen={item.year_then}
        yearNow={item.year_now}
        glacier={item.glacier}
        pose={item.pose}
        showSkyline
        showPeaks
        initial={58}
        priority
      />
      <p className="mt-3 text-sm text-ink-2">
        {item.glacier} from the same station. Yellow: skyline in the photo. Red dashes: terrain model at the recovered
        pose.{" "}
        <Link href={`/g/${encodeURIComponent(item.id)}`} className="text-accent underline underline-offset-2">
          Open this pair
        </Link>
      </p>
    </div>
  );
}
