import { useCallback, useEffect, useRef, useState } from "react";
import { api, ApiError, type GapData, type Job, type RunResult, type Status } from "./api";
import { CoverageGap } from "./screens/CoverageGap";
import { Results } from "./screens/Results";
import { TryIt } from "./screens/TryIt";

type Screen = "try" | "gap" | "results";

const SCREENS: { id: Screen; label: string }[] = [
  { id: "try", label: "Try it" },
  { id: "gap", label: "Coverage vs mutation" },
  { id: "results", label: "Results" },
];

const fromHash = (): Screen => {
  const hash = window.location.hash.slice(1);
  return SCREENS.some((s) => s.id === hash) ? (hash as Screen) : "try";
};

function Logo() {
  // Nine planted bugs, one survivor: the mutant matrix as a mark.
  const cells = [1, 1, 1, 1, 0, 1, 1, 1, 1];
  return (
    <svg width="24" height="24" viewBox="0 0 24 24" aria-hidden className="shrink-0">
      {cells.map((c, i) => (
        <rect
          key={i}
          x={(i % 3) * 8.5}
          y={Math.floor(i / 3) * 8.5}
          width="7"
          height="7"
          rx="1.2"
          fill={c ? "#b9a3e8" : "#ff8a32"}
        />
      ))}
    </svg>
  );
}

function Readout({ label, ok, value }: { label: string; ok: boolean | null; value: string }) {
  const dot = ok === null ? "bg-white/30" : ok ? "bg-[#4ade80]" : "bg-orange";
  return (
    <div className="min-w-0" title={`${label}: ${value}`}>
      <div className="font-mono text-[9.5px] tracking-[0.1em] text-white/45 uppercase">{label}</div>
      <div className="mt-0.5 flex items-center gap-1.5 font-mono text-[11.5px] whitespace-nowrap text-white/90">
        <span className={`h-[7px] w-[7px] shrink-0 rounded-full ${dot}`} aria-hidden />
        {value}
      </div>
    </div>
  );
}

function ThemeToggle({ dark, onToggle }: { dark: boolean; onToggle: () => void }) {
  return (
    <button
      type="button"
      onClick={onToggle}
      aria-label={dark ? "Switch to light theme" : "Switch to dark theme"}
      title={dark ? "Switch to light theme" : "Switch to dark theme"}
      className="grid h-8 w-8 shrink-0 cursor-pointer place-items-center rounded-md text-white/70 transition-colors hover:bg-white/10 hover:text-white"
    >
      <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
        {dark ? (
          <>
            <circle cx="12" cy="12" r="4" />
            <path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4" />
          </>
        ) : (
          <path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z" />
        )}
      </svg>
    </button>
  );
}

/** Follows one server job. Survives switching screens and reloading the page. */
function useJob<R>() {
  const [job, setJob] = useState<Job<R> | null>(null);
  const timer = useRef<number | null>(null);

  const follow = useCallback((id: string) => {
    if (timer.current !== null) window.clearInterval(timer.current);
    const poll = async () => {
      try {
        const next = await api.job<R>(id);
        setJob(next);
        if (next.status !== "running" && timer.current !== null) {
          window.clearInterval(timer.current);
          timer.current = null;
        }
      } catch (e) {
        if (e instanceof ApiError && e.status === 404 && timer.current !== null) {
          window.clearInterval(timer.current);
          timer.current = null;
        }
      }
    };
    void poll();
    timer.current = window.setInterval(poll, 700);
  }, []);

  useEffect(
    () => () => {
      if (timer.current !== null) window.clearInterval(timer.current);
    },
    [],
  );
  return { job, setJob, follow };
}

export function App() {
  const [screen, setScreen] = useState<Screen>(fromHash);
  const [dark, setDark] = useState(() => localStorage.getItem("theme") === "dark");
  const [status, setStatus] = useState<Status | null>(null);
  const [serverDown, setServerDown] = useState(false);
  const run = useJob<RunResult>();
  const gap = useJob<GapData>();
  const followRun = run.follow;
  const followGap = gap.follow;
  const attached = useRef<string | null>(null);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
    localStorage.setItem("theme", dark ? "dark" : "light");
  }, [dark]);

  useEffect(() => {
    const onHash = () => setScreen(fromHash());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  useEffect(() => {
    let alive = true;
    const load = async () => {
      try {
        const next = await api.status();
        if (!alive) return;
        setStatus(next);
        setServerDown(false);
        // A run started before a reload: pick it back up.
        if (next.active_job && next.active_job !== attached.current) {
          attached.current = next.active_job;
          const job = await api.job(next.active_job);
          if (job.kind === "generate") followRun(job.id);
          else followGap(job.id);
        }
      } catch {
        if (alive) setServerDown(true);
      }
    };
    void load();
    const id = window.setInterval(load, 4000);
    return () => {
      alive = false;
      window.clearInterval(id);
    };
  }, [followRun, followGap]);

  // The status poll can lag a finished job by a few seconds; the job itself knows.
  const active = status?.active_job ?? null;
  const justFinished = (j: { id: string; status: string } | null) => j !== null && j.status !== "running" && j.id === active;
  const busy =
    (active !== null && !justFinished(run.job) && !justFinished(gap.job)) ||
    run.job?.status === "running" ||
    gap.job?.status === "running";

  return (
    <div className="flex min-h-screen flex-col">
      <header className="sticky top-0 z-20 bg-aubergine text-white">
        <div className="mx-auto flex max-w-[1400px] flex-wrap items-center gap-x-8 gap-y-2 px-6 py-2.5">
          <a href="#try" className="flex items-center gap-2.5 no-underline">
            <Logo />
            <span className="font-display text-[23px] leading-none tracking-tight text-white">
              RLVR<span className="text-[#b9a3e8]">-</span>TestGen
            </span>
          </a>
          <nav className="flex items-center gap-1" aria-label="Screens">
            {SCREENS.map((s) => (
              <a
                key={s.id}
                href={`#${s.id}`}
                aria-current={screen === s.id ? "page" : undefined}
                className={`relative rounded-md px-3 py-2 text-[13px] whitespace-nowrap no-underline transition-colors ${
                  screen === s.id ? "font-medium text-white" : "text-white/60 hover:text-white"
                }`}
              >
                {s.label}
                {screen === s.id && (
                  <span className="absolute inset-x-3 bottom-0 h-[3px] rounded-t bg-orange md:-bottom-[11px]" />
                )}
              </a>
            ))}
          </nav>
          <div className="ml-auto flex items-center gap-5">
            <Readout
              label="Sandbox"
              ok={status ? status.sandbox.available : null}
              value={status ? `${status.sandbox.backend} ${status.sandbox.available ? "ready" : "down"}` : "checking"}
            />
            <Readout
              label="Model server"
              ok={status ? status.model_server.available : null}
              value={status ? (status.model_server.available ? "ready" : "down") : "checking"}
            />
            <div className="hidden min-w-0 lg:block">
              <Readout
                label="Live model"
                ok={null}
                value={status ? `${status.model.label} · ${status.model.short}` : "checking"}
              />
            </div>
            <ThemeToggle dark={dark} onToggle={() => setDark(!dark)} />
          </div>
        </div>
      </header>

      {serverDown && (
        <div className="bg-bad-soft px-6 py-2 text-center text-[13px] text-bad">
          The local server is not responding. Restart it with demo\run_app.ps1.
        </div>
      )}

      <main className="mx-auto w-full max-w-[1400px] flex-1 px-6 pt-8 pb-16">
        {/* Stays mounted, so pasted code and results survive a look at another screen. */}
        <div hidden={screen !== "try"}>
          <TryIt status={status} job={run.job} setJob={run.setJob} follow={run.follow} busy={busy} />
        </div>
        {screen === "gap" && <CoverageGap job={gap.job} follow={gap.follow} status={status} busy={busy} />}
        {screen === "results" && <Results />}
      </main>

      <footer className="border-t border-line">
        <div className="mx-auto flex max-w-[1400px] flex-wrap justify-between gap-2 px-6 py-4 text-[12px] text-muted">
          <span>Krishiv Sharma · B.Tech CSE major project · Jagran Lakecity University, Bhopal</span>
          <span>Runs locally. All model-written code executes only in the sandbox.</span>
        </div>
      </footer>
    </div>
  );
}
