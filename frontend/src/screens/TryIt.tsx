import { useEffect, useState, type Dispatch, type SetStateAction } from "react";
import { api, ApiError, type Job, type Policy, type RecordedRun, type RunResult, type Status, type Step } from "../api";
import { CodeEditor, CodeView, CopyButton } from "../components/code";
import {
  ChangeLine,
  MatrixLegend,
  MutantMatrix,
  OPERATORS,
  VerdictBadge,
  verdictOf,
} from "../components/mutants";
import { Button, Card, fmt, KeyValues, Notice, Segmented, SourceTag } from "../components/ui";

// Also in demo/shop.py. Write your own over it: the name box follows.
const EXAMPLE_SOURCE = `def grade(marks):
    if marks >= 90:
        return "A"
    if marks >= 75:
        return "B"
    if marks >= 50:
        return "C"
    return "F"
`;
const EXAMPLE_NAME = "grade";

const STEP_INFO: Record<string, { label: string; idle: string }> = {
  extract: { label: "Extract function", idle: "Read through the syntax tree, never executed" },
  generate: { label: "Generate tests with the model", idle: "The selected policy writes a pytest suite" },
  sandbox: { label: "Execute tests in the sandbox", idle: "No network, capped memory, disposable container" },
  mutants: { label: "Plant bugs and re-run", idle: "Small faults, one at a time: do the tests notice?" },
  reward: { label: "Calculate final reward", idle: "One number, with every term shown" },
};
const STEP_ORDER = Object.keys(STEP_INFO);

function StepNode({ state, index }: { state: Step["state"]; index: number }) {
  if (state === "running") {
    return (
      <span className="grid h-6 w-6 place-items-center">
        <svg className="spin" width="22" height="22" viewBox="0 0 24 24" aria-label="Running">
          <circle cx="12" cy="12" r="9" fill="none" stroke="var(--orange-soft)" strokeWidth="3" />
          <path d="M12 3a9 9 0 0 1 9 9" fill="none" stroke="var(--orange)" strokeWidth="3" strokeLinecap="round" />
        </svg>
      </span>
    );
  }
  const base = "grid h-6 w-6 place-items-center rounded-full text-[11px] font-semibold";
  if (state === "completed") {
    return (
      <span className={`${base} bg-brand text-surface`} aria-label="Completed">
        <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden><path d="M5 13l4 4L19 7" /></svg>
      </span>
    );
  }
  if (state === "failed") {
    return <span className={`${base} bg-bad text-surface`} aria-label="Failed">×</span>;
  }
  if (state === "skipped") {
    return <span className={`${base} border border-line-strong text-muted`} aria-label="Skipped">–</span>;
  }
  return <span className={`${base} border border-line-strong font-mono text-faint`}>{index + 1}</span>;
}

function Pipeline({ steps, job, recorded }: { steps: Step[] | null; job: Job<RunResult> | null; recorded: boolean }) {
  const running = job?.status === "running";
  const sandboxTogether =
    steps?.find((s) => s.name === "sandbox")?.state === "running" &&
    steps?.find((s) => s.name === "mutants")?.state === "running";
  return (
    <Card
      eyebrow="Pipeline"
      title={running ? "Working" : recorded ? "Recorded run" : job ? (job.status === "failed" ? "Stopped" : "Finished") : "Ready"}
      action={
        job && !recorded ? (
          <span className="num font-mono text-[13px] text-muted">{fmt.seconds(job.elapsed_s)}</span>
        ) : undefined
      }
      className="flex h-full flex-col"
    >
      <ol className="flex-1 px-5 pb-2">
        {STEP_ORDER.map((name, i) => {
          const step = steps?.find((s) => s.name === name);
          const state = step?.state ?? "pending";
          const info = STEP_INFO[name];
          return (
            <li key={name} className="relative flex gap-3.5 pb-4 last:pb-1">
              {i < STEP_ORDER.length - 1 && (
                <span
                  className={`absolute top-7 bottom-1 left-[11.5px] w-px ${state === "completed" ? "bg-brand" : "bg-line-strong"}`}
                  aria-hidden
                />
              )}
              <StepNode state={state} index={i} />
              <div className="min-w-0 flex-1 pt-[2px]">
                <div className="flex items-baseline justify-between gap-3">
                  <span className={`text-[13.5px] font-medium ${state === "pending" ? "text-muted" : "text-ink"}`}>
                    {info.label}
                  </span>
                  {state !== "skipped" && step?.elapsed_s !== null && step?.elapsed_s !== undefined && (
                    <span className="num shrink-0 font-mono text-[11.5px] text-muted">{fmt.seconds(step.elapsed_s)}</span>
                  )}
                </div>
                <div className={`mt-0.5 text-[12.5px] leading-snug ${state === "failed" ? "text-bad" : "text-muted"}`}>
                  {step?.detail ?? info.idle}
                </div>
                {state === "running" && <div className="indeterminate mt-2 h-[3px] rounded-full" role="progressbar" aria-label={`${info.label} in progress`} />}
              </div>
            </li>
          );
        })}
      </ol>
      {sandboxTogether && (
        <div className="px-5 pb-4">
          <Notice>The tests and the planted bugs run together inside one sandbox run, which reports when it finishes.</Notice>
        </div>
      )}
    </Card>
  );
}

function verdictOfRun(result: RunResult): { headline: string; explain: string; tone: "good" | "warn" | "bad" } {
  const { reward } = result;
  const m = reward.mutation;
  const e = reward.execution;
  switch (reward.short_circuit_stage) {
    case "reference_failed": {
      const why = "Planted bugs only run once the tests pass on your function: until then, a failure would prove nothing.";
      if (e.status === "timeout") {
        return {
          headline: "The tests did not finish in time",
          explain: `The sandbox stops a run at its time limit, so a function that never returns cannot be tested. ${why}`,
          tone: "warn",
        };
      }
      const crash = result.test_report
        ?.flatMap((row) => row.message)
        .find((line) => /^\w*(Error|Exception)\b/.test(line) && !line.startsWith("AssertionError"));
      if (crash?.startsWith("ModuleNotFoundError")) {
        return {
          headline: "The sandbox does not have that package",
          explain: `${crash}. The sandbox has no network and cannot install anything, so use Python's standard library.`,
          tone: "warn",
        };
      }
      if (crash) {
        return {
          headline: "Running the tests raised an error",
          explain: `${crash}. If that comes from your function, fix it and run again. ${why}`,
          tone: "warn",
        };
      }
      return {
        headline: "These tests disagree with your function",
        explain: `${e.failed ?? 0} failed and ${e.passed ?? 0} passed, so either an expected value is wrong or the function has a bug. ${why}`,
        tone: "warn",
      };
    }
    case "parse":
      if (result.generation.finish_reason === "length") {
        return {
          headline: "The model ran out of room mid-test",
          explain: `It hit its limit of ${result.generation.completion_tokens} tokens, so the code stops part-way and is not valid Python. Nothing could be run.`,
          tone: "bad",
        };
      }
      return { headline: "The model's output is not valid Python", explain: "Nothing could be run, so nothing was measured.", tone: "bad" };
    case "no_tests":
      return { headline: "The model wrote no test functions", explain: "There was nothing to run.", tone: "bad" };
    case "empty_output":
      return { headline: "The model returned no code", explain: "There was nothing to run.", tone: "bad" };
    case "harness_failure":
      return { headline: "The measurement failed", explain: "This number is not a verdict on the tests.", tone: "bad" };
    default:
      return {
        headline: `These tests catch ${m.killed ?? 0} of ${m.scored ?? 0} planted bugs`,
        explain: `They pass on your function${(m.survived ?? 0) > 0 ? `, and ${m.survived} planted bug${m.survived === 1 ? "" : "s"} still slipped through` : ", and fail on every planted bug"}.`,
        tone: "good",
      };
  }
}

const TERM_LABEL: Record<string, string> = {
  validity: "Valid test code",
  execution: "Runs without errors",
  passes_on_correct: "Passes on your function",
  branch_coverage: "Branch coverage",
  mutation_score: "Planted bugs caught",
  triviality: "Trivial-test penalty",
  length: "Length penalty",
};

function TestRun({ result }: { result: RunResult }) {
  const rows = result.test_report;
  if (!rows || rows.length === 0) return null;
  const good = rows.filter((row) => row.outcome === "passed").length;
  return (
    <Card
      className="col-span-12"
      eyebrow={`What actually ran, in the ${result.reward.sandbox_backend} sandbox`}
      title={`${good} of ${rows.length} generated tests passed on ${result.function_name}`}
    >
      <ul className="px-5 pb-3">
        {rows.map((row) => {
          const passed = row.outcome === "passed";
          return (
            <li key={row.name} className="border-t border-line py-2.5">
              <div className="flex items-center justify-between gap-3">
                <span className="min-w-0 truncate font-mono text-[12.5px]" title={row.name}>{row.name}</span>
                <span className={`shrink-0 rounded px-2 py-0.5 text-[11.5px] font-medium ${passed ? "bg-good-soft text-good" : "bg-bad-soft text-bad"}`}>
                  {passed ? "Passed" : row.outcome === "error" ? "Error" : row.outcome === "skipped" ? "Skipped" : "Failed"}
                </span>
              </div>
              {row.message.length > 0 && (
                <pre className="mt-2 overflow-x-auto rounded bg-sunken px-3 py-2 font-mono text-[12px] leading-relaxed text-ink">{row.message.join("\n")}</pre>
              )}
            </li>
          );
        })}
      </ul>
    </Card>
  );
}

function RewardLedger({ result }: { result: RunResult }) {
  const r = result.reward;
  const scale = Math.max(...r.components.map((c) => c.weight), 0.4);
  return (
    <Card eyebrow="Reward breakdown" title="How the score adds up">
      <div className="px-5 pb-4">
        <div className="grid grid-cols-[minmax(0,1.25fr)_minmax(0,1fr)_auto] items-center gap-x-4 gap-y-[9px]">
          {r.components.map((c) => (
            <div key={c.name} className="contents">
              <div className="text-[13px] text-ink">{TERM_LABEL[c.name] ?? c.name}</div>
              <div className="relative h-[14px] rounded-[3px] bg-sunken" title={`raw ${c.raw.toFixed(3)} × weight ${c.weight.toFixed(2)}`}>
                <div className="absolute inset-y-0 left-0 rounded-[3px] border border-dashed border-line-strong" style={{ width: `${(c.weight / scale) * 100}%` }} />
                <div className="absolute inset-y-0 left-0 rounded-[3px] bg-brand transition-[width] duration-500" style={{ width: `${(c.weighted / scale) * 100}%` }} />
              </div>
              <div className="num text-right font-mono text-[12.5px] text-ink">
                {c.evaluated ? `+${c.weighted.toFixed(3)}` : <span className="text-faint">not run</span>}
              </div>
            </div>
          ))}
          {r.penalties.map((p) => (
            <div key={p.name} className="contents">
              <div className="text-[13px] text-muted">{TERM_LABEL[p.name] ?? p.name}</div>
              <div className="truncate text-[12px] text-muted" title={p.detail}>{p.detail}</div>
              <div className={`num text-right font-mono text-[12.5px] ${p.weighted > 0 ? "text-orange-ink" : "text-muted"}`}>
                {p.weighted > 0 ? "−" : ""}{p.weighted.toFixed(3)}
              </div>
            </div>
          ))}
        </div>
        <div className="mt-3 flex items-baseline justify-between border-t border-line-strong pt-3">
          <span className="text-[13px] font-semibold">Final reward</span>
          <span className="num font-mono text-[14px] font-semibold">{r.reward.toFixed(3)}</span>
        </div>
        <p className="mt-2 text-[12px] leading-relaxed text-muted">
          Dashed outline: the most each term can add. Weights are provisional ({r.config_name}, digest{" "}
          <span className="font-mono">{r.config_digest.slice(0, 12)}</span>).
        </p>
      </div>
    </Card>
  );
}

function CoverageDial({ value }: { value: number | undefined }) {
  const r = 44;
  const c = 2 * Math.PI * r;
  return (
    <svg viewBox="0 0 110 110" className="h-[110px] w-[110px] shrink-0" role="img" aria-label={`Branch coverage ${fmt.pct(value)}`}>
      <circle cx="55" cy="55" r={r} fill="none" stroke="var(--sunken)" strokeWidth="10" />
      {value !== undefined && (
        <circle cx="55" cy="55" r={r} fill="none" stroke="var(--brand)" strokeWidth="10" strokeDasharray={`${c * value} ${c}`} strokeLinecap={value > 0 ? "round" : "butt"} transform="rotate(-90 55 55)" />
      )}
      <text x="55" y="62" textAnchor="middle" style={{ font: "400 28px var(--font-display)", fill: "var(--ink)" }}>{fmt.pct(value)}</text>
    </svg>
  );
}

function Results({ result, recorded, policies }: { result: RunResult; recorded: RecordedRun | null; policies: Policy[] | undefined }) {
  const r = result.reward;
  const m = r.mutation;
  const c = r.coverage;
  const v = verdictOfRun(result);
  const [hover, setHover] = useState<string | null>(null);
  const toneClass = { good: "text-brand", warn: "text-orange-ink", bad: "text-bad" }[v.tone];
  const run = m.scored ? m.outcomes : undefined;
  return (
    <div className="enter mt-6 grid grid-cols-12 gap-5">
      <Card className="col-span-12 lg:col-span-5" eyebrow="Overall reward">
        <div className="px-5 pb-5">
          <div className="flex items-end gap-2">
            <span className={`num font-display text-[104px] leading-[0.85] ${toneClass}`}>{r.reward.toFixed(2)}</span>
            <span className="pb-1.5 font-mono text-[13px] text-muted">/ 1.00</span>
          </div>
          <h3 className="mt-4 font-display text-[27px] leading-[1.12] tracking-tight">{v.headline}</h3>
          <p className="mt-2 text-[14px] leading-relaxed text-muted">{v.explain}</p>
          {(c.branch_coverage ?? 0) >= 0.99 && (r.short_circuit_stage === "reference_failed" || (m.survived ?? 0) > 0) && (
            <Notice tone="warn" className="mt-3">Coverage alone would rate this suite {fmt.pct(c.branch_coverage)}. That is exactly the gap this project measures.</Notice>
          )}
          {r.inventory.detections && r.inventory.detections.length > 0 && (
            <Notice tone="warn" className="mt-3">Structural detectors flagged: {r.inventory.detections.join(", ")}.</Notice>
          )}
        </div>
      </Card>

      <div className="col-span-12 lg:col-span-7"><RewardLedger result={result} /></div>

      <TestRun result={result} />

      <Card className="col-span-12 md:col-span-5 lg:col-span-4" eyebrow="Branch coverage">
        <div className="flex items-center gap-5 px-5 pb-5">
          <CoverageDial value={c.branch_coverage} />
          <div className="text-[13px] leading-relaxed text-muted">
            <div><span className="num font-mono text-ink">{c.covered_branches ?? "—"}/{c.total_branches ?? "—"}</span> branches</div>
            <div><span className="num font-mono text-ink">{c.covered_statements ?? "—"}/{c.total_statements ?? "—"}</span> statements</div>
            <div className="mt-1 text-[12px]">Of the target function only.</div>
          </div>
        </div>
      </Card>

      <Card className="col-span-12 md:col-span-7 lg:col-span-8" eyebrow="Mutation score" action={result.mutants.length > 0 ? <MatrixLegend showNotRun={!m.scored} /> : undefined}>
        <div className="flex flex-wrap items-start gap-x-8 gap-y-4 px-5 pb-5">
          <div className="flex gap-7">
            <div>
              <div className="num font-display text-[46px] leading-none">{m.scored ? fmt.score(m.score) : "—"}</div>
              <div className="mt-1 text-[12px] text-muted">{m.scored ? "score" : "not evaluated"}</div>
            </div>
            <div className="num flex gap-5 pt-1 text-[12px] text-muted">
              <div><div className="font-mono text-[20px] text-ink">{result.mutants.length || "—"}</div>planted</div>
              <div><div className="font-mono text-[20px] text-brand">{m.killed ?? "—"}</div>caught</div>
              <div><div className="font-mono text-[20px] text-orange-ink">{m.survived ?? "—"}</div>survived</div>
            </div>
          </div>
          <div className="min-w-0 flex-1 basis-64">
            <MutantMatrix mutants={result.mutants} outcomes={run} active={hover} onActive={setHover} />
            {m.detail && <p className="mt-2.5 text-[12.5px] leading-snug text-muted">{m.detail}.</p>}
          </div>
        </div>
      </Card>

      <Card className="col-span-12" eyebrow={result.mutants.length ? `Every planted bug, ${result.mutants.length} in total` : "Planted bugs"} title="What was broken, and whether the tests noticed">
        {result.mutants.length === 0 ? (
          <p className="px-5 pb-5 text-[13px] text-muted">No bugs were planted, because the model's output had no runnable tests.</p>
        ) : (
          <div className="overflow-x-auto px-5 pb-3">
            <table className="w-full min-w-[640px] text-left text-[13px]">
              <thead>
                <tr className="border-b border-line-strong text-[11.5px] text-muted">
                  <th className="py-2 pr-4 font-medium">Bug</th>
                  <th className="py-2 pr-4 font-medium">Kind</th>
                  <th className="py-2 pr-4 font-medium">Change</th>
                  <th className="py-2 text-right font-medium">Outcome</th>
                </tr>
              </thead>
              <tbody>
                {result.mutants.map((mutant) => (
                  <tr key={mutant.id} onMouseEnter={() => setHover(mutant.id)} onMouseLeave={() => setHover(null)} className={`border-b border-line last:border-0 ${hover === mutant.id ? "bg-sunken" : ""}`}>
                    <td className="py-2 pr-4 align-top font-mono text-[12px] whitespace-nowrap">{mutant.id}</td>
                    <td className="py-2 pr-4 align-top whitespace-nowrap text-muted">{OPERATORS[mutant.operator] ?? mutant.operator}</td>
                    <td className="max-w-[520px] py-2 pr-4 align-top"><ChangeLine m={mutant} /></td>
                    <td className="py-2 text-right align-top"><VerdictBadge verdict={verdictOf(run, mutant.id)} /></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>

      <Card className="col-span-12 lg:col-span-7" eyebrow="Generated by the model" title={`Tests for ${result.function_name}`} action={result.test_code ? <CopyButton text={result.test_code} /> : undefined}>
        <div className="border-t border-line">
          {result.test_code ? <CodeView code={result.test_code} maxHeight="440px" /> : <p className="p-5 text-[13px] text-muted">The model returned no code.</p>}
        </div>
      </Card>

      <Card className="col-span-12 lg:col-span-5" eyebrow="Execution details">
        <div className="px-5 pb-3">
          <KeyValues
            rows={[
              ["Policy", policies?.find((p) => p.id === result.policy)?.name ?? result.policy ?? "—"],
              ["Prompt", result.prompt],
              ["Sample seed", result.generation.sample_seed],
              ["Sandbox", r.sandbox_backend === "not-started" ? "Not started, nothing to run" : r.sandbox_backend],
              ["Test status", r.execution.status ?? "not run"],
              ["Tests passed / failed", r.execution.collected !== undefined ? `${r.execution.passed ?? 0} / ${r.execution.failed ?? 0}` : "not run"],
              ["Model", `${result.model.label}, ${result.model.build}, ${result.model.state}`],
              ["Tokens written", result.generation.completion_tokens],
              ["Generation time", fmt.seconds(result.generation.seconds)],
              ["Static analysis", fmt.seconds(r.timings_s.static_s)],
              ["Reference run", fmt.seconds(r.timings_s.reference_run_s)],
              ["Mutant runs", fmt.seconds(r.timings_s.mutants_run_s)],
              ["Total scoring", fmt.seconds(r.timings_s.total_s)],
            ]}
          />
          <p className="mt-2 text-[12px] leading-relaxed text-muted">{r.mutation_note}</p>
          {recorded && <p className="mt-1 text-[12px] text-muted">Recorded at commit <span className="font-mono">{recorded.commit ?? "unknown"}</span>.</p>}
        </div>
      </Card>
    </div>
  );
}

export function TryIt({
  status,
  job,
  setJob,
  follow,
  busy,
}: {
  status: Status | null;
  job: Job<RunResult> | null;
  setJob: Dispatch<SetStateAction<Job<RunResult> | null>>;
  follow: (id: string) => void;
  busy: boolean;
}) {
  const [source, setSource] = useState(() => sessionStorage.getItem("source") ?? EXAMPLE_SOURCE);
  const [name, setName] = useState(() => sessionStorage.getItem("function") ?? EXAMPLE_NAME);
  const [policy, setPolicy] = useState<string | null>(null);
  const [sample, setSample] = useState(0);
  const [startError, setStartError] = useState<string | null>(null);
  const [recorded, setRecorded] = useState<RecordedRun | null>(null);
  const [hasRecorded, setHasRecorded] = useState(false);

  // Pasted code usually brings its own function. Follow it, unless the name still matches.
  useEffect(() => {
    const defined = [...source.matchAll(/^(?:async\s+)?def\s+([A-Za-z_]\w*)/gm)].map((m) => m[1]);
    if (defined.length > 0) setName((current) => (defined.includes(current) ? current : defined[0]));
  }, [source]);

  useEffect(() => {
    sessionStorage.setItem("source", source);
    sessionStorage.setItem("function", name);
  }, [source, name]);

  useEffect(() => {
    api.recorded().then(() => setHasRecorded(true), () => setHasRecorded(false));
  }, []);

  const running = job?.status === "running";
  const policies = status?.policies;
  const chosen = policies?.find((p) => p.id === policy) ?? policies?.find((p) => p.id === status?.default_policy) ?? policies?.[0];
  const sandboxDown = status && !status.sandbox.available;
  const modelDown = status && !status.model_server.available;
  const blocked = !status || sandboxDown || modelDown;
  const nameValid = /^[A-Za-z_][A-Za-z0-9_]*$/.test(name);
  const canStart = !busy && !blocked && nameValid && source.trim().length > 0;

  const start = async (nextSample = 0) => {
    setStartError(null);
    setRecorded(null);
    setSample(nextSample);
    try {
      const created = await api.startRun(source, name, chosen?.id ?? null, nextSample);
      setJob(created);
      follow(created.id);
    } catch (e) {
      setStartError(e instanceof ApiError ? e.message : "Could not start the run.");
    }
  };

  const showRecorded = async () => {
    setStartError(null);
    try {
      const run = await api.recorded();
      setRecorded(run);
      setSource(run.source);
      setName(run.result.function_name);
      if (run.result.policy) setPolicy(run.result.policy);
      setJob(null);
    } catch (e) {
      setStartError(e instanceof ApiError ? e.message : "The recorded run is unavailable.");
    }
  };

  const result = recorded?.result ?? job?.result ?? null;
  const steps = recorded?.steps ?? job?.steps ?? null;

  return (
    <div>
      <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
        <div className="max-w-3xl">
          <h1 className="font-display text-[46px] leading-[1.02] tracking-tight">
            Write a function. <span className="text-brand italic">See if the tests catch bugs.</span>
          </h1>
          <p className="mt-2.5 text-[15px] leading-relaxed text-muted">
            The model writes tests for it. The sandbox really runs them, plants bugs in copies of your function, and counts how many the tests notice.
          </p>
        </div>
        {status && chosen && (
          <SourceTag live>
            {chosen.trained
              ? `Live: ${chosen.state}, converted to the ${status.model.short} build. Stored results used the 16-bit GPU build.`
              : `Live: ${status.model.build}, untrained.`}
          </SourceTag>
        )}
      </div>

      <div className="grid grid-cols-12 gap-5">
        <Card className="col-span-12 flex flex-col lg:col-span-7">
          <div className="flex flex-wrap items-center gap-3 border-b border-line px-4 py-2.5">
            <label className="flex min-w-0 items-center gap-2 text-[12.5px] text-muted">
              Function name
              <input
                value={name}
                onChange={(e) => setName(e.target.value)}
                disabled={running}
                spellCheck={false}
                aria-invalid={!nameValid}
                className={`w-36 rounded border bg-paper px-2 py-1 font-mono text-[12.5px] text-ink outline-none focus:border-brand ${nameValid ? "border-line-strong" : "border-bad"}`}
              />
            </label>
            {policies && chosen && (
              <div className={`flex items-center gap-2 text-[12.5px] text-muted ${running ? "pointer-events-none opacity-60" : ""}`}>
                Policy
                <Segmented label="Policy" value={chosen.id} options={policies.map((p): [string, string] => [p.id, p.label])} onChange={setPolicy} />
              </div>
            )}
            <div className="ml-auto flex gap-1">
              <Button variant="quiet" disabled={running} onClick={() => { setSource(EXAMPLE_SOURCE); setName(EXAMPLE_NAME); setRecorded(null); setJob(null); setStartError(null); }}>Reset example</Button>
              <Button variant="quiet" disabled={running} onClick={() => { setSource(""); setName(""); setRecorded(null); setJob(null); setStartError(null); }}>Clear</Button>
            </div>
          </div>
          <div className="flex-1">
            <CodeEditor value={source} onChange={setSource} disabled={running} height="326px" />
          </div>
          <div className="space-y-2.5 border-t border-line px-4 py-3">
            {sandboxDown && <Notice tone="warn">Docker is not running. Start Docker Desktop, then wait a moment: this page updates itself.</Notice>}
            {modelDown && <Notice tone="warn">The model server is not running. Start the app with demo\run_app.ps1, which starts it for you.</Notice>}
            {startError && <Notice tone="bad">{startError}</Notice>}
            <div className="flex flex-wrap items-center justify-between gap-3">
              <p className="min-w-0 flex-1 basis-72 text-[12.5px] leading-snug text-muted">
                {chosen && <span className="block">{chosen.detail}</span>}
                {running ? "The model runs on this laptop's CPU, so this can take up to 2 minutes." : busy ? "Another run is in progress." : "Up to 2 minutes on this CPU. Your code runs only in the sandbox."}
              </p>
              <div className="flex gap-2">
                {hasRecorded && <Button onClick={showRecorded} disabled={running}>Show recorded run</Button>}
                {job?.status === "completed" && !recorded && <Button disabled={!canStart} onClick={() => start(sample + 1)}>Try another sample</Button>}
                <Button variant="primary" className="px-5" disabled={!canStart} onClick={() => start(0)}>
                  {running ? "Generating…" : "Generate tests"}
                </Button>
              </div>
            </div>
          </div>
        </Card>
        <div className="col-span-12 lg:col-span-5">
          <Pipeline steps={steps} job={job} recorded={Boolean(recorded)} />
        </div>
      </div>

      {recorded && (
        <Notice tone="brand" className="mt-5">
          <strong>Recorded run, not live.</strong> A real run through this same pipeline, saved on {new Date(recorded.recorded_at).toLocaleString()}. Press Generate tests for a live one.
        </Notice>
      )}
      {job?.status === "failed" && job.error && !recorded && (
        <Notice tone="bad" className="mt-5"><strong>The run stopped.</strong> {job.error}</Notice>
      )}
      {result && <Results result={result} recorded={recorded} policies={policies} />}
    </div>
  );
}
