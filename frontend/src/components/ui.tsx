import { useEffect, useState, type ReactNode } from "react";

export function Card({
  children,
  className = "",
  title,
  eyebrow,
  action,
}: {
  children: ReactNode;
  className?: string;
  title?: ReactNode;
  eyebrow?: string;
  action?: ReactNode;
}) {
  return (
    <section
      className={`min-w-0 rounded-[var(--radius-card)] border border-line bg-surface shadow-card ${className}`}
    >
      {(title || eyebrow || action) && (
        <header className="flex flex-wrap items-start justify-between gap-3 px-5 pt-4 pb-3">
          <div className="min-w-0">
            {eyebrow && <div className="eyebrow mb-1">{eyebrow}</div>}
            {title && <h3 className="text-[15px] font-semibold tracking-tight text-ink">{title}</h3>}
          </div>
          {action}
        </header>
      )}
      {children}
    </section>
  );
}

export function Button({
  children,
  variant = "ghost",
  className = "",
  ...props
}: React.ButtonHTMLAttributes<HTMLButtonElement> & { variant?: "primary" | "ghost" | "quiet" }) {
  const styles = {
    primary:
      "bg-orange text-[#2a1408] font-semibold hover:brightness-105 active:brightness-95 shadow-[inset_0_-1px_0_rgb(0_0_0/0.14)] disabled:bg-sunken disabled:text-faint disabled:shadow-none",
    ghost:
      "border border-line-strong bg-surface text-ink hover:border-brand hover:text-brand disabled:text-faint disabled:hover:border-line-strong",
    quiet: "text-muted hover:text-ink hover:bg-sunken disabled:text-faint",
  }[variant];
  return (
    <button
      type="button"
      className={`inline-flex cursor-pointer items-center justify-center gap-2 rounded-md px-3 py-2 text-[13px] whitespace-nowrap transition-colors disabled:cursor-not-allowed ${styles} ${className}`}
      {...props}
    >
      {children}
    </button>
  );
}

export function Notice({
  tone = "neutral",
  children,
  className = "",
}: {
  tone?: "neutral" | "warn" | "bad" | "brand";
  children: ReactNode;
  className?: string;
}) {
  const styles = {
    neutral: "bg-sunken text-muted",
    warn: "bg-orange-soft text-orange-ink",
    bad: "bg-bad-soft text-bad",
    brand: "bg-brand-soft text-brand",
  }[tone];
  return (
    <div className={`rounded-md px-3 py-2 text-[13px] leading-relaxed ${styles} ${className}`}>
      {children}
    </div>
  );
}

/** A stored value that does not exist. Never replaced by a zero. */
export function Unavailable({ what }: { what: string }) {
  return (
    <div className="rounded-md border border-dashed border-line-strong px-4 py-6 text-center text-[13px] text-muted">
      {what} is unavailable.
    </div>
  );
}

export function Loading({ what }: { what: string }) {
  return (
    <div className="flex items-center gap-3 px-1 py-6 text-[13px] text-muted">
      <span className="indeterminate h-[3px] w-24 rounded-full" />
      Loading {what}
    </div>
  );
}

export function Stat({
  label,
  value,
  sub,
  tone = "ink",
}: {
  label: string;
  value: ReactNode;
  sub?: ReactNode;
  tone?: "ink" | "brand" | "orange" | "good";
}) {
  const color = {
    ink: "text-ink",
    brand: "text-brand",
    orange: "text-orange-ink",
    good: "text-good",
  }[tone];
  return (
    <div className="min-w-0">
      <div className="eyebrow">{label}</div>
      <div className={`num mt-1 font-display text-[40px] leading-none ${color}`}>{value}</div>
      {sub && <div className="mt-1.5 text-[12px] leading-snug text-muted">{sub}</div>}
    </div>
  );
}

export function KeyValues({ rows }: { rows: [string, ReactNode][] }) {
  return (
    <dl className="divide-y divide-line">
      {rows.map(([key, value]) => (
        <div key={key} className="flex items-baseline justify-between gap-6 py-2">
          <dt className="shrink-0 text-[12.5px] text-muted">{key}</dt>
          <dd className="num min-w-0 text-right font-mono text-[12px] break-all text-ink">
            {value ?? <span className="text-faint">unavailable</span>}
          </dd>
        </div>
      ))}
    </dl>
  );
}

export function SourceTag({ live, children }: { live: boolean; children: ReactNode }) {
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded px-2 py-1 font-mono text-[11px] ${
        live ? "bg-orange-soft text-orange-ink" : "bg-brand-soft text-brand"
      }`}
    >
      <span
        className={`h-1.5 w-1.5 rounded-full ${live ? "bg-orange" : "bg-brand"}`}
        aria-hidden
      />
      {children}
    </span>
  );
}

export function useLoad<T>(load: () => Promise<T>, deps: unknown[] = []) {
  const [state, setState] = useState<{ data?: T; error?: string; loading: boolean }>({
    loading: true,
  });
  useEffect(() => {
    let alive = true;
    setState((s) => ({ ...s, loading: true }));
    load().then(
      (data) => alive && setState({ data, loading: false }),
      (e: Error) => alive && setState({ error: e.message, loading: false }),
    );
    return () => {
      alive = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);
  return state;
}

export const fmt = {
  score: (v: number | undefined | null, digits = 2) =>
    v === undefined || v === null ? "—" : v.toFixed(digits),
  pct: (v: number | undefined | null) =>
    v === undefined || v === null ? "—" : `${Math.round(v * 100)}%`,
  seconds: (v: number | undefined | null) => {
    if (v === undefined || v === null) return "—";
    if (v < 0.001) return "<1 ms";
    if (v < 1) return `${Math.round(v * 1000)} ms`;
    if (v < 90) return `${v.toFixed(1)} s`;
    return `${Math.floor(v / 60)} min ${Math.round(v % 60)} s`;
  },
  signed: (v: number, digits = 3) => `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(digits)}`,
  count: (v: number | undefined | null) => (v === undefined || v === null ? "—" : v.toLocaleString("en-US")),
};

export function Segmented<T extends string>({ value, options, onChange, label }: { value: T; options: [T, string][]; onChange: (v: T) => void; label: string }) {
  return (
    <div className="inline-flex flex-wrap rounded-md border border-line bg-sunken p-0.5" role="group" aria-label={label}>
      {options.map(([v, text]) => (
        <button
          key={v}
          type="button"
          aria-pressed={value === v}
          onClick={() => onChange(v)}
          className={`cursor-pointer rounded px-2.5 py-1 text-[12px] whitespace-nowrap transition-colors ${value === v ? "bg-surface font-medium text-ink shadow-sm" : "text-muted hover:text-ink"}`}
        >
          {text}
        </button>
      ))}
    </div>
  );
}
