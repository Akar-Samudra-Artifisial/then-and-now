"use client";

type Props = {
  showSkyline: boolean;
  showPeaks: boolean;
  onSkyline: (v: boolean) => void;
  onPeaks: (v: boolean) => void;
};

export function Toggle({ checked, onChange, children }: { checked: boolean; onChange: (v: boolean) => void; children: React.ReactNode }) {
  return (
    <label className="flex min-h-11 cursor-pointer items-center gap-2.5 bg-surface px-3 py-2 text-[15px] has-[:checked]:bg-surface-2">
      <input
        type="checkbox"
        checked={checked}
        onChange={(e) => onChange(e.target.checked)}
        className="h-5 w-5 accent-[var(--accent)]"
      />
      {children}
    </label>
  );
}

export function OverlayControls({ showSkyline, showPeaks, onSkyline, onPeaks }: Props) {
  return (
    <div className="flex flex-wrap items-center gap-2">
      <Toggle checked={showSkyline} onChange={onSkyline}>
        Skyline overlay
      </Toggle>
      <Toggle checked={showPeaks} onChange={onPeaks}>
        Peak labels
      </Toggle>
      {showSkyline ? (
        <p className="flex flex-wrap items-center gap-x-4 gap-y-1 text-sm text-ink-2">
          <span className="flex items-center gap-1.5">
            <svg width="28" height="8" aria-hidden="true">
              <line x1="0" y1="4" x2="28" y2="4" stroke="#b8a900" strokeWidth="4" />
            </svg>
            Skyline traced in photo
          </span>
          <span className="flex items-center gap-1.5">
            <svg width="28" height="8" aria-hidden="true">
              <line x1="0" y1="4" x2="28" y2="4" stroke="var(--line-dem)" strokeWidth="4" strokeDasharray="7 4" />
            </svg>
            Terrain-model skyline at the solved pose
          </span>
        </p>
      ) : null}
    </div>
  );
}
