"use client";

import { useId, useState } from "react";
import { ErrorNote, Spinner, buttonPrimary, buttonSecondary } from "../Status";

const SAMPLE_URL = "/mock/blackfoot_and_jackson_1914_2009_modern.jpg";
const SAMPLE_CAPTION =
  "Blackfoot Mountain and Mount Jackson with Blackfoot Glacier, seen from the Gunsight Pass trail, Glacier National Park, Montana. September 3, 2009.";
const MAX_MB = 20;

type Props = {
  busy: boolean;
  error: string | null;
  onSubmit: (file: File, caption: string) => void;
};

export function UploadStep({ busy, error, onSubmit }: Props) {
  const fileId = useId();
  const captionId = useId();
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [caption, setCaption] = useState("");
  const [fileError, setFileError] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);

  const choose = (f: File | null | undefined) => {
    if (!f) return;
    if (!f.type.startsWith("image/")) {
      setFileError("Choose an image file (JPEG or PNG).");
      return;
    }
    if (f.size > MAX_MB * 1024 * 1024) {
      setFileError(`That image is over ${MAX_MB} MB. Export a smaller copy and try again.`);
      return;
    }
    setFileError(null);
    setFile(f);
    setPreview((old) => {
      if (old) URL.revokeObjectURL(old);
      return URL.createObjectURL(f);
    });
  };

  const loadSample = async () => {
    try {
      const res = await fetch(SAMPLE_URL);
      if (!res.ok) throw new Error(String(res.status));
      const blob = await res.blob();
      choose(new File([blob], "blackfoot_2009.jpg", { type: blob.type || "image/jpeg" }));
      setCaption(SAMPLE_CAPTION);
    } catch {
      setFileError("The sample photo could not be loaded. Choose a file from your device instead.");
    }
  };

  return (
    <form
      className="grid gap-8 lg:grid-cols-[minmax(0,7fr)_minmax(0,5fr)]"
      onSubmit={(e) => {
        e.preventDefault();
        if (!file) {
          setFileError("Choose a photo first, or use the sample photo.");
          return;
        }
        onSubmit(file, caption);
      }}
    >
      <div>
        <label
          htmlFor={fileId}
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            choose(e.dataTransfer.files[0]);
          }}
          className={`relative flex min-h-[280px] cursor-pointer flex-col items-center justify-center gap-2 p-6 text-center transition-colors has-[:focus-visible]:outline-3 has-[:focus-visible]:outline-accent ${
            dragging ? "bg-surface-2" : "bg-surface hover:bg-surface-2"
          }`}
        >
          {preview ? (
            // eslint-disable-next-line @next/next/no-img-element -- local preview (blob URL)
            <img src={preview} alt="Selected photo preview" className="max-h-[420px] w-auto" />
          ) : (
            <>
              <span className="font-serif text-3xl">Drop a mountain photo here</span>
              <span className="text-[15px] text-ink-2">or choose a file · JPEG or PNG, up to {MAX_MB} MB</span>
            </>
          )}
          <input
            id={fileId}
            type="file"
            accept="image/jpeg,image/png,image/webp"
            className="sr-only"
            aria-describedby={fileError ? `${fileId}-err` : undefined}
            aria-invalid={fileError ? true : undefined}
            onChange={(e) => choose(e.target.files?.[0])}
          />
        </label>
        {file ? <p className="mt-2 text-sm text-ink-2">Selected: {file.name}. Choose again to replace it.</p> : null}
        {fileError ? (
          <p id={`${fileId}-err`} className="mt-2 text-[15px] font-medium text-danger">
            {fileError}
          </p>
        ) : null}
      </div>

      <div className="flex flex-col gap-5">
        <div>
          <label htmlFor={captionId} className="block text-lg font-semibold">
            Caption or archive note <span className="font-normal text-ink-2">(optional)</span>
          </label>
          <p id={`${captionId}-hint`} className="mt-1 text-[15px] text-ink-2">
            Place names help the model guess where the camera stood. Leave it empty to place a pin yourself.
          </p>
          <textarea
            id={captionId}
            value={caption}
            onChange={(e) => setCaption(e.target.value)}
            rows={5}
            aria-describedby={`${captionId}-hint`}
            className="mt-3 w-full bg-white p-3 text-[16px] outline-2 outline-surface-2 focus-visible:outline-3 focus-visible:outline-accent"
            placeholder="e.g. Grinnell Glacier from Mount Gould, Glacier National Park, 1938"
          />
        </div>
        <div className="flex flex-wrap gap-3">
          <button type="submit" className={buttonPrimary} disabled={busy}>
            {busy ? <Spinner /> : null}
            {busy ? "Uploading…" : "Upload and locate"}
          </button>
          <button type="button" className={buttonSecondary} onClick={loadSample} disabled={busy}>
            Use a sample photo
          </button>
        </div>
        {error ? <ErrorNote title="Upload failed" message={error} /> : null}
      </div>
    </form>
  );
}
