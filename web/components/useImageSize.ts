"use client";

import { useCallback, useState } from "react";

export type ImageSize = { width: number; height: number };

/** Natural size of an <img>, robust to images that finished loading before hydration. */
export function useImageSize(): {
  size: ImageSize | null;
  ref: (img: HTMLImageElement | null) => void;
  onLoad: (e: React.SyntheticEvent<HTMLImageElement>) => void;
  failed: boolean;
  onError: () => void;
} {
  const [size, setSize] = useState<ImageSize | null>(null);
  const [failed, setFailed] = useState(false);
  const read = useCallback((img: HTMLImageElement) => {
    if (img.naturalWidth > 0) setSize({ width: img.naturalWidth, height: img.naturalHeight });
  }, []);
  const ref = useCallback(
    (img: HTMLImageElement | null) => {
      if (img?.complete) read(img);
    },
    [read],
  );
  const onLoad = useCallback((e: React.SyntheticEvent<HTMLImageElement>) => read(e.currentTarget), [read]);
  const onError = useCallback(() => setFailed(true), []);
  return { size, ref, onLoad, failed, onError };
}
