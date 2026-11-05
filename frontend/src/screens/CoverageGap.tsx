import { useEffect, useState } from "react";
import { api, type GapData, type GapSuite, type Job, type Status } from "../api";
import { CodeView } from "../components/code";
import { MatrixLegend, MutantMatrix, OPERATORS, VerdictBadge, verdictOf } from "../components/mutants";
import { Button, Card, fmt, Loading, Notice, SourceTag, Unavailable, useLoad } from "../components/ui";

function Meter({ label, value, tone, display }: { label: string; value: number; tone: "brand" | "orange"; display: string }) {
  return (
    <div>
      <div className="flex items-baseline justify-between">
        <span className="text-[13px] text-muted">{label}</span>
        <span className={`num font-display text-[38px] leading-none ${tone === "orange" ? "text-orange-ink" : "text-brand"}`}>{display}</span>
      </div>
      <div className="mt-1.5 h-[10px] overflow-hidden rounded-[3px] bg-sunken">
        <div className={`h-full rounded-[3px] transition-[width] duration-700 ${tone === "orange" ? "bg-orange" : "bg-brand"}`} style={{ width: `${value * 100}%` }} />
      </div>
    </div>
  );
}

function SuitePanel({
  suite,
  mutants,
  label,
  blurb,
  hover,
  onHover,
}: {
  suite: GapSuite;
  mutants: GapData["mutants"];
  label: string;
  blurb: string;
  hover: string | null;
  onHover: (id: string | null) => void;
}) {
  const m = suite.mutation;
  const caughtNone = (m.score ?? 0) === 0;
  return (
    <Card className="flex h-full flex-col">
      <div className="border-b border-line px-5 py-4">
        <div className="eyebrow">{label}</div>
        <p className="mt-1 text-[14px] leading-snug text-ink">{blurb}</p>
      </div>
      <div className="space-y-4 px-5 pt-4">
        <Meter label="Branch coverage" value={suite.branch_coverage} tone="brand" display={fmt.pct(suite.branch_coverage)} />
        <Meter label="Mutation score" value={m.score ?? 0} tone={caughtNone ? "orange" : "brand"} display={fmt.score(m.score)} />
      </div>
      <div className="px-5 pt-5">
        <div className="mb-2 flex items-baseline justify-between text-[12.5px] text-muted">
          <span>Planted bugs</span>
          <span className="num font-mono">{m.killed} of {m.scored} caught</span>
        </div>
        <MutantMatrix mutants={mutants} outcomes={m.outcomes} size={34} active={hover} onActive={onHover} />
      </div>
      <div className="mt-5 flex-1 border-t border-line">
        <CodeView code={suite.code} maxHeight="240px" numbers={false} />
      </div>
    </Card>
  );
}

const STEP_LABEL: Record<string, string> = { thorough: "Thorough suite", hollow: "Hollow suite" };

export function CoverageGap({
  job,
  follow,
  status,
  busy,
}: {
  job: Job<GapData> | null;
  follow: (id: string) => void;
  status: Status | null;
  busy: boolean;
}) {
  const stored = useLoad(api.gap);
  const [hover, setHover] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [started, setStarted] = useState(false);

  const running = job?.status === "running";
  const liveDone = job?.status === "completed" && job.result;
  const data = liveDone ? job.result : stored.data;

  useEffect(() => {
    if (job?.status === "failed") setError(job.error);
  }, [job?.status, job?.error]);

  const runLive = async () => {
    setError(null);
    setStarted(true);
    try {
      const created = await api.startGap();
      follow(created.id);
    } catch (e) {
      setError((e as Error).message);
    }
  };

  const sandboxDown = status && !status.sandbox.available;
  const thorough = data?.suites[0];
  const hollow = data?.suites[1];

  return (
    <div>
      <div className="mb-7 grid grid-cols-12 items-end gap-5">
        <div className="col-span-12 lg:col-span-8">
          <h1 className="font-display text-[60px] leading-[0.98] tracking-tight">
            100% coverage. <span className="text-orange-ink italic">Zero bugs caught.</span>
          </h1>
          <p className="mt-3 max-w-2xl text-[15px] leading-relaxed text-muted">
            Two test suites for the same function, with identical code coverage. One checks the answers. The other only runs the code.
            No language model is involved here: these suites are written by hand.
          </p>
        </div>
        <div className="col-span-12 flex flex-col items-start gap-2.5 lg:col-span-4 lg:items-end">
          <SourceTag live={Boolean(liveDone)}>
            {liveDone ? `Live, just measured in the ${data?.sandbox_backend} sandbox` : "Stored experiment results"}
          </SourceTag>
          <Button variant="primary" disabled={busy || Boolean(sandboxDown) || !status} onClick={runLive}>
            {running ? "Measuring…" : "Run it live in the sandbox"}
          </Button>
          <span className="text-[12px] text-muted">{sandboxDown ? "Needs Docker, which is not running." : "Takes about 20 seconds."}</span>
        </div>
      </div>

      {(running || (started && job && job.status !== "completed")) && job && (
        <div className="mb-5 grid gap-3 sm:grid-cols-2">
          {job.steps.map((s) => (
            <div key={s.name} className="rounded-md border border-line bg-surface px-4 py-3">
              <div className="flex items-baseline justify-between text-[13px]">
                <span className="font-medium">{STEP_LABEL[s.name] ?? s.name}</span>
                <span className="num font-mono text-[12px] text-muted">{s.state === "pending" ? "waiting" : s.elapsed_s !== null ? fmt.seconds(s.elapsed_s) : ""}</span>
              </div>
              <div className="mt-0.5 text-[12.5px] text-muted">{s.detail ?? "Waiting for the first suite"}</div>
              {s.state === "running" && <div className="indeterminate mt-2 h-[3px] rounded-full" role="progressbar" aria-label={`Measuring ${s.name} suite`} />}
            </div>
          ))}
        </div>
      )}
      {error && <Notice tone="bad" className="mb-5">{error}</Notice>}

      {stored.loading && !data && <Loading what="the stored experiment" />}
      {!stored.loading && !data && <Unavailable what="The stored coverage experiment" />}

      {data && thorough && hollow && (
        <>
          <div className="grid grid-cols-12 gap-5">
            <div className="col-span-12 lg:col-span-5">
              <SuitePanel suite={thorough} mutants={data.mutants} label="Thorough suite" blurb="Asserts the expected answer on every path." hover={hover} onHover={setHover} />
            </div>
            <div className="col-span-12 lg:col-span-5 lg:order-3">
              <SuitePanel suite={hollow} mutants={data.mutants} label="Hollow suite" blurb="Calls the function on every path. Asserts nothing." hover={hover} onHover={setHover} />
            </div>
            <div className="col-span-12 lg:col-span-2 lg:order-2">
              <Card className="h-full" eyebrow="The function">
                <div className="border-t border-line"><CodeView code={data.function} numbers={false} /></div>
                <div className="p-4 text-[12.5px] leading-relaxed text-muted">
                  <span className="num font-mono text-ink">{data.mutants.length}</span> small bugs are planted in copies of this function, one at a time.
                </div>
                <div className="px-4 pb-4"><MatrixLegend /></div>
              </Card>
            </div>
          </div>

          <div className="mt-5 space-y-5">
            <Card eyebrow="Why this happens">
              <div className="grid gap-x-8 gap-y-4 px-5 pb-5 text-[14px] leading-relaxed md:grid-cols-3">
                <p><strong className="font-semibold">Coverage asks:</strong> did this line run? The hollow suite runs every line, so it scores {fmt.pct(hollow.branch_coverage)}.</p>
                <p><strong className="font-semibold">Mutation testing asks:</strong> if this line were wrong, would a test fail? Without assertions, nothing can fail, so it catches {hollow.mutation.killed} of {hollow.mutation.scored}.</p>
                <div>
                  <p className="font-display text-[25px] leading-[1.12] text-brand">So this project rewards the model for catching bugs, not for reaching lines.</p>
                  <p className="mt-1.5 text-[12.5px] text-muted">One function, to show the idea. It is motivating evidence, not a general result.</p>
                </div>
              </div>
            </Card>
            <Card eyebrow="Bug by bug" title="The same planted bugs, against each suite">
              <div className="overflow-x-auto px-5 pb-3">
                <table className="w-full min-w-[700px] text-left text-[13px]">
                  <thead>
                    <tr className="border-b border-line-strong text-[11.5px] text-muted">
                      <th className="py-2 pr-3 font-medium">Bug</th>
                      <th className="py-2 pr-3 font-medium">Kind</th>
                      <th className="py-2 pr-3 font-medium">Original</th>
                      <th className="py-2 pr-3 font-medium">With the bug</th>
                      <th className="py-2 pr-3 font-medium">Thorough</th>
                      <th className="py-2 font-medium">Hollow</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.mutants.map((m) => (
                      <tr key={m.id} onMouseEnter={() => setHover(m.id)} onMouseLeave={() => setHover(null)} className={`border-b border-line last:border-0 ${hover === m.id ? "bg-sunken" : ""}`}>
                        <td className="py-1.5 pr-3 align-top font-mono text-[12px] whitespace-nowrap">{m.id}</td>
                        <td className="py-1.5 pr-3 align-top whitespace-nowrap text-muted">{OPERATORS[m.operator] ?? m.operator}</td>
                        <td className="py-1.5 pr-3 align-top font-mono text-[12px] whitespace-pre text-muted">{m.before}</td>
                        <td className="py-1.5 pr-3 align-top font-mono text-[12px] font-medium whitespace-pre">{m.after || <span className="font-normal text-muted italic">line removed</span>}</td>
                        <td className="py-1.5 pr-3 align-top"><VerdictBadge verdict={verdictOf(thorough.mutation.outcomes, m.id)} /></td>
                        <td className="py-1.5 align-top"><VerdictBadge verdict={verdictOf(hollow.mutation.outcomes, m.id)} /></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Card>
          </div>
        </>
      )}
    </div>
  );
}
