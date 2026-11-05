import { useEffect, useMemo, useState } from "react";
import { api, type AuditRow, type Comparison, type Curve, type Interval, type RunListRow } from "../api";
import { Card, fmt, KeyValues, Loading, Notice, Segmented, SourceTag, Stat, Unavailable, useLoad } from "../components/ui";

const CONFIG_INFO: Record<string, string> = {
  B0: "Base model, prompt only",
  B1: "Base model, 3 worked examples",
  B2: "Supervised fine-tuning",
  B3: "B2 + GRPO, mutation reward",
  B4: "B2 + GRPO, coverage reward",
  "B3+": "B3 at 10× learning rate",
  "B4+": "B4 at 10× learning rate",
};
const ORDER = ["B0", "B1", "B2", "B3", "B4", "B3+", "B4+"];
const METRICS: [string, string][] = [
  ["mutation_score", "Mutation score"],
  ["pass@1", "pass@1"],
  ["pass@5", "pass@5"],
  ["branch_coverage", "Branch coverage"],
  ["reward", "Reward"],
];
const SPLITS: [string, string, number | null][] = [
  ["humaneval", "HumanEval", null],
  ["real", "Real code", null],
];
const INCIDENCE: [string, string][] = [
  ["target_mocked_or_redefined", "Redefines the target"],
  ["reference_copy", "Copies the reference"],
  ["fails_on_correct_implementation", "Fails on correct code"],
  ["unanchored_assertion", "Unanchored assertion"],
  ["duplicate_tests", "Duplicate tests"],
  ["truncated_output", "Truncated"],
  ["unparseable_output", "Unparseable"],
];

function ComparisonChart({ data }: { data: Comparison }) {
  const [metric, setMetric] = useState("mutation_score");
  const configs = ORDER.filter((c) => data.table[c]);
  const top = useMemo(() => {
    let max = 0;
    for (const c of configs) for (const [s] of SPLITS) {
      const cell = data.table[c]?.[s]?.metrics[metric];
      if (cell) max = Math.max(max, cell.mean + cell.std);
    }
    return Math.min(1, Math.ceil(max * 10 + 0.5) / 10) || 1;
  }, [configs, data, metric]);
  const step = top > 0.6 ? 0.2 : top > 0.3 ? 0.1 : 0.05;
  const ticks = Array.from({ length: Math.floor(top / step + 1e-9) + 1 }, (_, i) => i * step);
  return (
    <Card
      eyebrow="Training comparison, held-out tasks"
      title="B0 to B4 on one model build"
      action={<Segmented label="Metric" value={metric} options={METRICS} onChange={setMetric} />}
    >
      <div className="px-5 pb-5">
        <div className="relative h-[290px] pl-9">
          {ticks.map((t) => (
            <div key={t} className="absolute right-0 left-9 border-t border-line" style={{ bottom: `${(t / top) * 100}%` }}>
              <span className="num absolute top-0 -left-9 w-7 -translate-y-1/2 text-right font-mono text-[10.5px] text-muted">{t.toFixed(2)}</span>
            </div>
          ))}
          <div className="absolute inset-y-0 right-0 left-9 flex items-end">
            {configs.map((c) => (
              <div key={c} className={`flex h-full flex-1 items-end justify-center gap-[3px] px-1 ${c.endsWith("+") ? "bg-orange-soft/40" : ""}`}>
                {SPLITS.map(([s, splitLabel]) => {
                  const cell = data.table[c]?.[s]?.metrics[metric];
                  if (!cell) return <div key={s} className="w-full max-w-[34px]" />;
                  const human = s === "humaneval";
                  return (
                    <div key={s} className="group relative h-full w-full max-w-[34px]" title={`${c} ${splitLabel}: ${cell.mean.toFixed(3)}${cell.seeds > 1 ? ` ± ${cell.std.toFixed(3)} over ${cell.seeds} seeds` : " (one run)"}`}>
                      <div className={`absolute inset-x-0 bottom-0 rounded-t-[3px] transition-[height] duration-500 ${human ? "bg-brand" : "bg-orange"}`} style={{ height: `${(cell.mean / top) * 100}%` }} />
                      <div className="num absolute inset-x-0 text-center font-mono text-[10.5px] text-ink" style={{ bottom: `calc(${((cell.mean + cell.std) / top) * 100}% + 3px)` }}>{cell.mean.toFixed(2)}</div>
                      {cell.seeds > 1 && cell.std > 0 && (
                        <div className="absolute left-1/2 w-px -translate-x-1/2 bg-ink" style={{ bottom: `${((cell.mean - cell.std) / top) * 100}%`, height: `${((2 * cell.std) / top) * 100}%` }} />
                      )}
                    </div>
                  );
                })}
              </div>
            ))}
          </div>
        </div>
        <div className="mt-2 flex pl-9">
          {configs.map((c) => (
            <div key={c} className="min-w-0 flex-1 px-1 text-center">
              <div className="font-mono text-[12.5px] font-medium">{c}</div>
              <div className="mt-0.5 text-[10.5px] leading-tight text-muted">{CONFIG_INFO[c]}</div>
              <div className="mt-0.5 font-mono text-[10px] text-faint">{data.runs[c]?.length ?? 0} {data.runs[c]?.length === 1 ? "run" : "seeds"}</div>
            </div>
          ))}
        </div>
        <div className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-1 text-[12px] text-muted">
          <span className="inline-flex items-center gap-2"><span className="h-2.5 w-2.5 rounded-[2px] bg-brand" /> HumanEval (164 tasks)</span>
          <span className="inline-flex items-center gap-2"><span className="h-2.5 w-2.5 rounded-[2px] bg-orange" /> Real code (47 tasks)</span>
          <span>Mean over tasks. Lines: spread across seeds.</span>
          <span><span className="font-mono">+</span> runs use a learning rate chosen after seeing the first result.</span>
        </div>
      </div>
    </Card>
  );
}

function ForestPlot({ data }: { data: Comparison }) {
  const rows: { pair: string; lr: string; metric: string; split: string; label: string; r: Interval }[] = [];
  for (const [pair, lr] of [["B3 - B4", "planned rate, 5e-6"], ["B3+ - B4+", "10× rate, 5e-5"]] as const) {
    const block = data.comparisons[pair];
    if (!block) continue;
    for (const [metric, metricLabel] of [["mutation_score", "Mutation score"], ["branch_coverage", "Branch coverage"]] as const) {
      for (const [split, splitLabel] of [["humaneval", "HumanEval"], ["real", "Real code"]] as const) {
        const r = block[metric]?.[split];
        if (r) rows.push({ pair, lr, metric, split, label: `${metricLabel}, ${splitLabel}`, r });
      }
    }
  }
  if (rows.length === 0) return <Unavailable what="The B3 vs B4 comparison" />;
  const extent = Math.max(0.03, ...rows.flatMap((x) => [Math.abs(x.r.ci95_low), Math.abs(x.r.ci95_high)])) * 1.15;
  const pos = (v: number) => `${((v + extent) / (2 * extent)) * 100}%`;
  const groups = [...new Set(rows.map((x) => x.pair))];
  return (
    <Card eyebrow="RQ1, the controlled comparison" title="Mutation reward minus coverage reward">
      <div className="px-5 pb-5">
        <p className="mb-4 max-w-3xl text-[13.5px] leading-relaxed text-muted">
          Each pair is identical except for the reward file. A dot right of the line favours the mutation reward. Bars show the 95% interval (paired bootstrap over tasks); a bar crossing the line means no detectable difference.
        </p>
        {groups.map((g) => (
          <div key={g} className="mb-4 last:mb-0">
            <div className="eyebrow mb-1.5">{g.replace(" - ", " vs ")} · {rows.find((x) => x.pair === g)?.lr}</div>
            {rows.filter((x) => x.pair === g).map((x) => {
              const excludes = x.r.ci95_low > 0 || x.r.ci95_high < 0;
              return (
                <div key={x.label} className="grid grid-cols-[150px_minmax(0,1fr)_170px] items-center gap-3 border-t border-line py-[7px] text-[12.5px] sm:grid-cols-[190px_minmax(0,1fr)_190px]">
                  <span className="truncate text-ink">{x.label}</span>
                  <div className="relative h-4">
                    <div className="absolute inset-y-0 w-px bg-line-strong" style={{ left: "50%" }} />
                    <div className={`absolute top-1/2 h-[3px] -translate-y-1/2 rounded-full ${excludes ? "bg-orange" : "bg-brand/50"}`} style={{ left: pos(x.r.ci95_low), right: `calc(100% - ${pos(x.r.ci95_high)})` }} />
                    <div className={`absolute top-1/2 h-[11px] w-[11px] -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-surface ${excludes ? "bg-orange" : "bg-brand"}`} style={{ left: pos(x.r.mean_difference) }} />
                  </div>
                  <span className="num text-right font-mono text-[11.5px] text-muted">
                    <span className="font-medium text-ink">{fmt.signed(x.r.mean_difference)}</span> [{fmt.signed(x.r.ci95_low)}, {fmt.signed(x.r.ci95_high)}]
                  </span>
                </div>
              );
            })}
          </div>
        ))}
        <div className="grid grid-cols-[150px_minmax(0,1fr)_170px] gap-3 font-mono text-[10.5px] text-muted sm:grid-cols-[190px_minmax(0,1fr)_190px]">
          <span />
          <div className="flex justify-between"><span>{fmt.signed(-extent, 2)} favours coverage</span><span>0</span><span>favours mutation {fmt.signed(extent, 2)}</span></div>
          <span />
        </div>
      </div>
    </Card>
  );
}

const smooth = (values: number[], window = 25) =>
  values.map((_, i) => {
    const part = values.slice(Math.max(0, i - window + 1), i + 1);
    return part.reduce((a, b) => a + b, 0) / part.length;
  });

const seedMean = (runs: Curve[], key: "reward" | "mutation" | "kl") => {
  const usable = runs.filter((r) => r[key].length > 0);
  if (usable.length === 0) return [];
  const n = Math.min(...usable.map((r) => r[key].length));
  return Array.from({ length: n }, (_, i) => usable.reduce((a, r) => a + r[key][i], 0) / usable.length);
};

function LinePanel({ title, series, format }: { title: string; series: { name: string; values: number[]; color: string }[]; format: (v: number) => string }) {
  const all = series.flatMap((s) => s.values);
  if (all.length === 0) return <Unavailable what={title} />;
  const max = Math.max(...all) * 1.08 || 1;
  const min = Math.min(0, ...all);
  const W = 400;
  const H = 150;
  const n = Math.max(...series.map((s) => s.values.length));
  const path = (values: number[]) =>
    values.map((v, i) => `${i ? "L" : "M"}${(i / Math.max(1, n - 1)) * W} ${H - ((v - min) / (max - min)) * H}`).join(" ");
  return (
    <div className="min-w-0">
      <div className="mb-2 text-[13px] font-medium">{title}</div>
      <div className="relative pl-11">
        <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" className="h-[150px] w-full overflow-visible" role="img" aria-label={title}>
          {[0, 0.5, 1].map((f) => <line key={f} x1="0" x2={W} y1={H * f} y2={H * f} stroke="var(--line)" vectorEffect="non-scaling-stroke" />)}
          {series.map((s) => <path key={s.name} d={path(s.values)} fill="none" stroke={s.color} strokeWidth="2" vectorEffect="non-scaling-stroke" strokeLinejoin="round" />)}
        </svg>
        <span className="num absolute top-0 left-0 w-10 -translate-y-1/2 text-right font-mono text-[10px] text-muted">{format(max)}</span>
        <span className="num absolute bottom-0 left-0 w-10 translate-y-1/2 text-right font-mono text-[10px] text-muted">{format(min)}</span>
      </div>
      <div className="mt-1 flex justify-between pl-11 font-mono text-[10px] text-muted"><span>step 1</span><span>step {n}</span></div>
    </div>
  );
}

function Curves({ data }: { data: Comparison }) {
  const [rate, setRate] = useState<"plus" | "planned">(data.curves["B3+"] ? "plus" : "planned");
  const [a, b] = rate === "plus" ? ["B3+", "B4+"] : ["B3", "B4"];
  const runsA = data.curves[a];
  const runsB = data.curves[b];
  if (!runsA || !runsB) return <Card eyebrow="During training" className="p-5"><Unavailable what="Training logs" /></Card>;
  const mk = (key: "reward" | "mutation" | "kl") => [
    { name: a, values: smooth(seedMean(runsA, key)), color: "var(--brand)" },
    { name: b, values: smooth(seedMean(runsB, key)), color: "var(--orange)" },
  ];
  return (
    <Card
      eyebrow="During training"
      title="How far each policy moved"
      action={<Segmented label="Learning rate" value={rate} options={[["plus", "10× rate"], ["planned", "Planned rate"]]} onChange={setRate} />}
    >
      <div className="px-5 pb-5">
        <div className="grid gap-6 md:grid-cols-3">
          <LinePanel title="Mutation score, training samples" series={mk("mutation")} format={(v) => v.toFixed(2)} />
          <LinePanel title="Reward (each run's own)" series={mk("reward")} format={(v) => v.toFixed(2)} />
          <LinePanel title="KL from the starting policy" series={mk("kl")} format={(v) => (v < 0.001 ? v.toExponential(0) : v.toFixed(3))} />
        </div>
        <div className="mt-3 flex flex-wrap gap-x-5 gap-y-1 text-[12px] text-muted">
          <span className="inline-flex items-center gap-2"><span className="h-[3px] w-4 rounded bg-brand" /> {a}: mutation reward</span>
          <span className="inline-flex items-center gap-2"><span className="h-[3px] w-4 rounded bg-orange" /> {b}: coverage reward</span>
          <span>Smoothed over 25 steps; {runsA.length} seed{runsA.length === 1 ? "" : "s"}. Training samples are not held-out results.</span>
        </div>
      </div>
    </Card>
  );
}

function MetricsTable({ data, onInspect }: { data: Comparison; onInspect: (runId: string) => void }) {
  const configs = ORDER.filter((c) => data.table[c]);
  const [split, setSplit] = useState("humaneval");
  const cols: [string, string][] = [...METRICS, ["validity_rate", "Validity"]];
  const best = Object.fromEntries(cols.map(([k]) => [k, Math.max(...configs.map((c) => data.table[c]?.[split]?.metrics[k]?.mean ?? -1))]));
  return (
    <Card eyebrow="Research metrics" title="Every metric, every configuration" action={<Segmented label="Split" value={split} options={[["humaneval", "HumanEval"], ["real", "Real code"]]} onChange={setSplit} />}>
      <div className="overflow-x-auto px-5 pb-3">
        <table className="w-full min-w-[960px] text-[13px]">
          <thead>
            <tr className="border-b border-line-strong text-right text-[11.5px] text-muted">
              <th className="py-2 pr-3 text-left font-medium">Config</th>
              <th className="py-2 pr-3 font-medium">Seeds</th>
              {cols.map(([k, label]) => <th key={k} className="py-2 pr-3 font-medium">{label}</th>)}
              <th className="py-2 font-medium">Tokens</th>
            </tr>
          </thead>
          <tbody>
            {configs.map((c) => {
              const block = data.table[c]?.[split];
              return (
                <tr key={c} className="num border-b border-line text-right font-mono text-[12.5px] last:border-0">
                  <td className="min-w-[240px] py-2 pr-3 text-left">
                    <span className="font-medium">{c}</span> <span className="ml-1 font-sans text-[12px] text-muted">{CONFIG_INFO[c]}</span>
                    <div className="mt-0.5 flex flex-wrap gap-x-2">
                      {(data.runs[c] ?? []).map((id) => (
                        <button key={id} type="button" title={`Inspect ${id}`} onClick={() => onInspect(id)} className="cursor-pointer font-mono text-[10.5px] font-normal text-muted underline decoration-line-strong underline-offset-2 hover:text-brand">
                          run {id.slice(-8)}
                        </button>
                      ))}
                    </div>
                  </td>
                  <td className="py-2 pr-3 text-muted">{block?.metrics.reward?.seeds ?? "—"}</td>
                  {cols.map(([k]) => {
                    const cell = block?.metrics[k];
                    return (
                      <td key={k} className={`py-2 pr-3 ${cell && cell.mean === best[k] ? "font-semibold text-brand" : ""}`}>
                        {cell ? cell.mean.toFixed(3) : "—"}
                        {cell && cell.seeds > 1 && <span className="ml-1 text-[10.5px] font-normal text-muted">±{cell.std.toFixed(3)}</span>}
                      </td>
                    );
                  })}
                  <td className="py-2 text-muted">{block ? Math.round(block.completion_tokens).toLocaleString("en-US") : "—"}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </Card>
  );
}

function IncidenceTable({ data }: { data: Comparison }) {
  const configs = ORDER.filter((c) => data.incidence[c]);
  return (
    <Card eyebrow="RQ3, exploitation patterns" title="Share of samples showing each pattern">
      <div className="overflow-x-auto px-5 pb-4">
        <table className="w-full min-w-[520px] text-[12.5px]">
          <thead>
            <tr className="text-[11.5px] text-muted">
              <th className="py-1.5 text-left font-medium" />
              {configs.map((c) => <th key={c} className="px-0.5 py-1.5 text-center font-mono font-medium">{c}</th>)}
            </tr>
          </thead>
          <tbody>
            {INCIDENCE.map(([k, label]) => (
              <tr key={k}>
                <td className="py-[3px] pr-3 whitespace-nowrap text-ink">{label}</td>
                {configs.map((c) => {
                  const v = data.incidence[c]?.[k];
                  if (v === undefined) return <td key={c} className="px-0.5 text-center text-faint">—</td>;
                  return (
                    <td key={c} className="px-0.5 py-[3px]">
                      <div
                        className={`num rounded-[3px] py-1 text-center font-mono text-[11.5px] ${v >= 0.6 ? "text-[#2a1408]" : "text-ink"}`}
                        style={{ background: v > 0 ? `color-mix(in srgb, var(--orange) ${Math.round(Math.min(1, v * 1.25) * 100)}%, var(--sunken))` : "var(--sunken)" }}
                      >
                        {Math.round(v * 100)}%
                      </div>
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
        <p className="mt-3 text-[12px] leading-relaxed text-muted">Detected automatically on every held-out sample. The manual review of 50 completions is still outstanding.</p>
      </div>
    </Card>
  );
}

function RunExplorer({ reported, selected, onSelect }: { reported: Record<string, string[]> | undefined; selected: string | null; onSelect: (runId: string) => void }) {
  const runs = useLoad(api.runs);
  const firstReported = reported?.B3?.[0] ?? null;
  useEffect(() => {
    if (!selected && runs.data?.length) onSelect(firstReported ?? runs.data[0].run_id);
  }, [runs.data, firstReported, selected, onSelect]);
  const detail = useLoad(() => (selected ? api.run(selected) : Promise.reject(new Error("none"))), [selected]);
  const order = (r: RunListRow) => {
    const i = r.reported_as ? ORDER.indexOf(r.reported_as) : 99;
    return `${String(i).padStart(2, "0")}${r.run_id}`;
  };
  const rows = [...(runs.data ?? [])].sort((a, b) => order(a).localeCompare(order(b)));
  const s = detail.data?.summary;
  const m = detail.data?.manifest;
  const a = detail.data?.audit;
  const sandboxes = [...new Set((m?.scoring_sessions ?? []).map((x) => x.sandbox?.backend).filter(Boolean))];
  return (
    <Card eyebrow="Individual runs" title="Every result traces back to a stored run">
      <div className="grid grid-cols-12 gap-0 border-t border-line">
        <div className="col-span-12 max-h-[520px] overflow-y-auto border-b border-line md:col-span-5 md:border-r md:border-b-0">
          {runs.error && <div className="p-4"><Unavailable what="The list of stored runs" /></div>}
          {rows.map((r) => (
            <button
              key={r.run_id}
              type="button"
              onClick={() => onSelect(r.run_id)}
              aria-pressed={selected === r.run_id}
              className={`flex w-full cursor-pointer items-center gap-3 border-b border-line px-4 py-2.5 text-left transition-colors last:border-0 ${selected === r.run_id ? "bg-brand-soft" : "hover:bg-sunken"}`}
            >
              <span className="w-8 shrink-0 font-mono text-[12px] font-semibold text-brand">{r.reported_as ?? "—"}</span>
              <span className="min-w-0 flex-1 truncate font-mono text-[11.5px]" title={r.run_id}>{r.run_id}</span>
              {r.audit_passed === true && <span className="shrink-0 text-[11px] text-good">passed</span>}
              {r.audit_passed === false && <span className="shrink-0 text-[11px] text-bad">failed</span>}
            </button>
          ))}
        </div>
        <div className="col-span-12 min-w-0 p-5 md:col-span-7">
          {detail.loading && <Loading what="the run" />}
          {detail.error && selected && <Unavailable what="This run" />}
          {detail.data && !detail.loading && (
            <div className="enter">
              <div className="mb-2 font-mono text-[12.5px] font-medium break-all">{detail.data.run_id}</div>
              <KeyValues
                rows={[
                  ["Baseline", s?.baseline],
                  ["Created", m?.created_at],
                  ["Model", m?.generator?.model ?? m?.generator?.model_id],
                  ["Precision", m?.generator?.dtype ?? (m?.generator?.backend === "llama.cpp-server" ? "4-bit q4_k_m" : undefined)],
                  ["Adapters", m?.generator?.adapters?.length ? m.generator.adapters.map((p) => p.split(/[\\/]/).slice(-2, -1)[0]).join(" + ") : "none"],
                  ["Scored in", sandboxes.length ? sandboxes.join(", ") : m?.sandbox?.backend],
                  ["Commit", m?.git_commit?.slice(0, 7) ?? a?.commit],
                  ["Eval config", s?.eval_config_digest?.slice(0, 12)],
                  ["Reward config", s?.reward_config_digest?.slice(0, 12)],
                ]}
              />
              {s?.splits && (
                <table className="mt-4 w-full text-[12.5px]">
                  <thead>
                    <tr className="border-b border-line-strong text-right text-[11px] text-muted">
                      <th className="py-1.5 text-left font-medium">Split</th><th className="font-medium">Tasks</th><th className="font-medium">Suites</th><th className="font-medium">Mutation</th><th className="font-medium">pass@1</th><th className="font-medium">Branch</th><th className="font-medium">Failures</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(s.splits).map(([split, b]) => (
                      <tr key={split} className="num border-b border-line text-right font-mono text-[12px] last:border-0">
                        <td className="py-1.5 text-left font-sans">{split}</td>
                        <td>{b.tasks}</td><td>{b.candidates}</td>
                        <td>{b.metrics.mutation_score?.mean.toFixed(3) ?? "—"}</td>
                        <td>{b.metrics["pass@1"]?.mean.toFixed(3) ?? "—"}</td>
                        <td>{b.metrics.branch_coverage?.mean.toFixed(3) ?? "—"}</td>
                        <td>{b.measurement_failed}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
              {a ? (
                <div className="mt-4 flex flex-wrap gap-1.5">
                  {Object.entries(a.checks).map(([k, ok]) => (
                    <span key={k} className={`rounded px-2 py-0.5 text-[11px] ${ok ? "bg-good-soft text-good" : "bg-bad-soft text-bad"}`}>{k.replaceAll("_", " ")}</span>
                  ))}
                </div>
              ) : (
                <p className="mt-3 text-[12px] text-muted">No recheck is recorded for this run.</p>
              )}
            </div>
          )}
        </div>
      </div>
    </Card>
  );
}

/** Just enough Markdown for the ledger: headings, tables, paragraphs, bold, code. */
function Inline({ text }: { text: string }) {
  const parts = text.split(/(\*\*[^*]+\*\*|`[^`]+`)/g);
  return (
    <>
      {parts.map((p, i) =>
        p.startsWith("**") ? <strong key={i} className="font-semibold">{p.slice(2, -2)}</strong>
        : p.startsWith("`") ? <code key={i} className="rounded bg-sunken px-1 font-mono text-[11.5px]">{p.slice(1, -1)}</code>
        : <span key={i}>{p}</span>,
      )}
    </>
  );
}

function Markdown({ source }: { source: string }) {
  const lines = source.split(/\r?\n/);
  const out: React.ReactNode[] = [];
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    if (line.startsWith("|")) {
      const rows: string[][] = [];
      while (i < lines.length && lines[i].startsWith("|")) {
        rows.push(lines[i].split("|").slice(1, -1).map((c) => c.trim()));
        i++;
      }
      i--;
      const [head, , ...body] = rows;
      out.push(
        <div key={i} className="my-3 overflow-x-auto">
          <table className="w-full min-w-[600px] text-left text-[12.5px]">
            <thead><tr className="border-b border-line-strong text-[11.5px] text-muted">{head.map((c, j) => <th key={j} className="py-1.5 pr-3 font-medium">{c}</th>)}</tr></thead>
            <tbody>{body.map((r, k) => <tr key={k} className="border-b border-line align-top">{r.map((c, j) => <td key={j} className="py-1.5 pr-3 leading-snug"><Inline text={c} /></td>)}</tr>)}</tbody>
          </table>
        </div>,
      );
    } else if (line.startsWith("### ")) out.push(<h4 key={i} className="mt-5 mb-1 text-[14px] font-semibold">{line.slice(4)}</h4>);
    else if (line.startsWith("## ")) out.push(<h3 key={i} className="mt-6 mb-1 font-display text-[23px]">{line.slice(3)}</h3>);
    else if (line.startsWith("# ")) continue;
    else if (line.startsWith("- ")) out.push(<li key={i} className="ml-4 list-disc text-[13px] leading-relaxed"><Inline text={line.slice(2)} /></li>);
    else if (line.trim()) out.push(<p key={i} className="mt-1 text-[13px] leading-relaxed text-muted"><Inline text={line} /></p>);
  }
  return <>{out}</>;
}

function Ledger() {
  const [open, setOpen] = useState(false);
  const ledger = useLoad(api.ledger);
  return (
    <Card
      eyebrow="The run ledger"
      title="Every run, including the failed attempts"
      action={
        <button type="button" className="cursor-pointer text-[13px] text-brand hover:underline" onClick={() => setOpen(!open)} aria-expanded={open}>
          {open ? "Hide" : "Show the full ledger"}
        </button>
      }
    >
      {open && (
        <div className="px-5 pb-5">
          {ledger.loading && <Loading what="the ledger" />}
          {ledger.error && <Unavailable what="The run ledger" />}
          {ledger.data && <Markdown source={ledger.data.markdown} />}
        </div>
      )}
    </Card>
  );
}

function AuditStrip({ rows, data }: { rows: AuditRow[] | undefined; data: Comparison }) {
  const b2 = data.comparisons["B2 - B1"]?.mutation_score?.humaneval;
  const rl = data.comparisons["B3+ - B2"]?.mutation_score?.humaneval;
  const rq1 = data.comparisons["B3+ - B4+"]?.mutation_score?.humaneval;
  const interval = (r: Interval) => `[${fmt.signed(r.ci95_low)}, ${fmt.signed(r.ci95_high)}]`;
  const evals = rows?.filter((r) => r.kind === "evaluation") ?? [];
  const distinct = evals.filter((r) => !r.merged_from?.length).reduce((n, r) => n + (r.records ?? 0), 0);
  return (
    <div className="mb-5 grid gap-5 sm:grid-cols-2 lg:grid-cols-5">
      <Card className="p-5"><Stat label="Fine-tuning vs few-shot" value={b2 ? fmt.signed(b2.mean_difference, 2) : "—"} tone="brand" sub={b2 ? `HumanEval mutation ${interval(b2)}` : "unavailable"} /></Card>
      <Card className="p-5"><Stat label="RL vs fine-tuning, 10× rate" value={rl ? fmt.signed(rl.mean_difference, 2) : "—"} tone="brand" sub={rl ? `HumanEval mutation ${interval(rl)}` : "unavailable"} /></Card>
      <Card className="p-5"><Stat label="Mutation vs coverage reward" value={rq1 ? fmt.signed(rq1.mean_difference) : "—"} tone="orange" sub={rq1 ? `${rq1.ci95_low > 0 || rq1.ci95_high < 0 ? "Distinguishable" : "Not distinguishable"} ${interval(rq1)}` : "unavailable"} /></Card>
      <Card className="p-5"><Stat label="Runs rechecked" value={rows ? `${rows.filter((r) => r.passed).length}/${rows.length}` : "—"} sub="Recomputed from raw records" /></Card>
      <Card className="p-5"><Stat label="Suites scored" value={rows ? distinct.toLocaleString("en-US") : "—"} sub={rows ? `${rows.reduce((n, r) => n + (r.measurement_failures ?? 0), 0)} measurement failures` : "unavailable"} /></Card>
    </div>
  );
}

export function Results() {
  const comparison = useLoad(api.comparison);
  const audit = useLoad(api.audit);
  const [selected, setSelected] = useState<string | null>(null);
  const inspect = (runId: string) => {
    setSelected(runId);
    document.getElementById("runs")?.scrollIntoView({ behavior: "smooth", block: "start" });
  };
  return (
    <div>
      <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
        <div className="max-w-3xl">
          <h1 className="font-display text-[46px] leading-[1.02] tracking-tight">Results and research evidence</h1>
          <p className="mt-2.5 text-[15px] leading-relaxed text-muted">
            The experiment on the 1.5B model, trained on free Kaggle GPUs and rechecked from its raw records. All B0 to B4 numbers come from one model build, on tasks not used for training.
          </p>
        </div>
        <SourceTag live={false}>Stored results, not live runs. Works with Docker off.</SourceTag>
      </div>
      {comparison.loading && <Loading what="the stored results" />}
      {comparison.error && <Unavailable what="The training comparison" />}
      {comparison.data && (
        <div className="space-y-5">
          <AuditStrip rows={audit.data} data={comparison.data} />
          <Notice tone="warn"><strong>Read with care.</strong> The 10× learning rate (B3+, B4+) was chosen after seeing the first result, and has fewer seeds than the SRS's three. The real split was selected by the AI assistant and is awaiting review. The full-split baselines in the docs use a different model build, so their numbers are not comparable with these.</Notice>
          <ComparisonChart data={comparison.data} />
          <ForestPlot data={comparison.data} />
          <Curves data={comparison.data} />
          <MetricsTable data={comparison.data} onInspect={inspect} />
          <IncidenceTable data={comparison.data} />
          <div id="runs" className="scroll-mt-20"><RunExplorer reported={comparison.data.runs} selected={selected} onSelect={setSelected} /></div>
          <Ledger />
        </div>
      )}
    </div>
  );
}
