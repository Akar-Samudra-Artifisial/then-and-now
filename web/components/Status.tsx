export function ErrorNote({ title, message, action }: { title: string; message: string; action?: React.ReactNode }) {
  return (
    <div role="alert" className="bg-surface p-5 text-[15px]">
      <p className="font-semibold text-danger">{title}</p>
      <p className="mt-1">{message}</p>
      {action ? <div className="mt-3">{action}</div> : null}
    </div>
  );
}

export function Spinner({ className = "" }: { className?: string }) {
  return (
    <span
      aria-hidden="true"
      className={`inline-block h-5 w-5 animate-spin rounded-full border-[3px] border-current border-r-transparent motion-reduce:animate-none ${className}`}
    />
  );
}

export const buttonPrimary =
  "inline-flex min-h-11 items-center justify-center gap-2 bg-accent px-5 py-2.5 font-medium text-on-accent transition-colors hover:bg-accent-strong active:translate-y-px disabled:cursor-not-allowed disabled:bg-surface-2 disabled:text-ink-2";

export const buttonSecondary =
  "inline-flex min-h-11 items-center justify-center gap-2 bg-surface px-5 py-2.5 font-medium text-ink transition-colors hover:bg-surface-2 active:translate-y-px disabled:cursor-not-allowed disabled:text-ink-2";
