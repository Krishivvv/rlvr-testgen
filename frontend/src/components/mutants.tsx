import { useState } from "react";
import type { MutantChange, Outcome } from "../api";

export const OPERATORS: Record<string, string> = {
  ROR: "Comparison changed",
  AOR: "Arithmetic changed",
  CRP: "Constant changed",
  BND: "Boundary shifted",
  CND: "Condition flipped",
  SDL: "Statement removed",
};

export type Verdict = "killed" | "survived" | "broken" | "indeterminate" | "not_run";

export const verdictOf = (outcomes: Outcome[] | undefined, id: string): Verdict => {
  const found = outcomes?.find((o) => o.id === id);
  if (!found) return "not_run";
  if (found.verdict === "killed" || found.verdict === "survived") return found.verdict;
  if (found.verdict === "broken") return "broken";
  if (found.verdict === "not_run") return "not_run";
  return "indeterminate";
};

export const VERDICT_LABEL: Record<Verdict, string> = {
  killed: "Caught",
  survived: "Survived",
  broken: "Mutant broke",
  indeterminate: "Timed out",
  not_run: "Not run",
};

const TILE: Record<Verdict, string> = {
  killed: "bg-brand",
  survived: "bg-orange",
  broken: "border border-line-strong bg-sunken",
  indeterminate: "border border-line-strong bg-sunken",
  not_run: "hatched border border-line-strong",
};

export function Tile({ verdict, size = 26 }: { verdict: Verdict; size?: number }) {
  return (
    <span
      className={`inline-block rounded-[3px] ${TILE[verdict]}`}
      style={{ width: size, height: size }}
      aria-hidden
    />
  );
}

/** The project's signature view: one tile per planted bug. */
export function MutantMatrix({
  mutants,
  outcomes,
  size = 30,
  active,
  onActive,
}: {
  mutants: MutantChange[];
  outcomes: Outcome[] | undefined;
  size?: number;
  active?: string | null;
  onActive?: (id: string | null) => void;
}) {
  return (
    <div className="flex flex-wrap gap-[5px]" role="list" aria-label="Planted bugs and outcomes">
      {mutants.map((m) => {
        const verdict = verdictOf(outcomes, m.id);
        return (
          <button
            key={m.id}
            type="button"
            role="listitem"
            title={`${m.id}: ${OPERATORS[m.operator] ?? m.operator}. ${VERDICT_LABEL[verdict]}.`}
            aria-label={`${m.id} ${VERDICT_LABEL[verdict]}`}
            onMouseEnter={() => onActive?.(m.id)}
            onFocus={() => onActive?.(m.id)}
            onMouseLeave={() => onActive?.(null)}
            className={`flex cursor-default rounded-[3px] transition-transform hover:scale-110 ${
              active === m.id ? "ring-2 ring-ink ring-offset-1 ring-offset-surface" : ""
            }`}
          >
            <Tile verdict={verdict} size={size} />
          </button>
        );
      })}
    </div>
  );
}

export function MatrixLegend({ showNotRun = false }: { showNotRun?: boolean }) {
  const items: [Verdict, string][] = [
    ["killed", "Caught: the tests failed on the bug"],
    ["survived", "Survived: the tests still passed"],
  ];
  if (showNotRun) items.push(["not_run", "Planted, not run"]);
  return (
    <div className="flex flex-wrap gap-x-5 gap-y-1.5 text-[12px] text-muted">
      {items.map(([v, text]) => (
        <span key={v} className="inline-flex items-center gap-2">
          <Tile verdict={v} size={12} /> {text}
        </span>
      ))}
    </div>
  );
}

export function ChangeLine({ m }: { m: MutantChange }) {
  return (
    <div className="min-w-0 font-mono text-[12px] leading-relaxed">
      {m.before &&
        m.before.split("\n").map((line, i) => (
          <div key={`b${i}`} className="truncate text-muted" title={line}>
            <span className="mr-2 text-faint select-none">−</span>
            {line}
          </div>
        ))}
      {m.after ? (
        m.after.split("\n").map((line, i) => (
          <div key={`a${i}`} className="truncate font-medium text-ink" title={line}>
            <span className="mr-2 text-orange-ink select-none">+</span>
            {line}
          </div>
        ))
      ) : (
        <div className="text-muted italic">
          <span className="mr-2 not-italic text-orange-ink select-none">+</span>line removed
        </div>
      )}
    </div>
  );
}

export function VerdictBadge({ verdict }: { verdict: Verdict }) {
  const style: Record<Verdict, string> = {
    killed: "bg-brand-soft text-brand",
    survived: "bg-orange-soft text-orange-ink",
    broken: "bg-sunken text-muted",
    indeterminate: "bg-sunken text-muted",
    not_run: "bg-sunken text-muted",
  };
  return (
    <span className={`inline-block rounded px-2 py-0.5 text-[11.5px] font-medium ${style[verdict]}`}>
      {VERDICT_LABEL[verdict]}
    </span>
  );
}

export function useMutantHover() {
  return useState<string | null>(null);
}
