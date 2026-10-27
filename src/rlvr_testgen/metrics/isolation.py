"""In-container process isolation for measurement runners.

Why this exists (found 26 Oct 2026, see ``docs/reward_audit.md``, attack 13):
the original runners executed the candidate suite in the same process that
printed the measurement report. pytest's fd-level capture hides file
descriptor 1 during a run, but keeps a duplicate of the real stdout, so a
suite could write a forged report to that duplicate and call ``os._exit(0)``.
Demonstrated against the reward: a suite that checks nothing scored 1.000,
with every mutant "killed".

The fix is structural rather than a list of banned calls:

* every pytest run (reference and each mutant) happens in a ``fork``-ed child
  whose stdout and stderr are pointed at ``/dev/null``, so the child cannot
  write to the stream the host parses;
* the verdict for a mutant comes only from the child's exit status, observed
  by the parent - a child cannot fake failing on a mutant without actually
  behaving differently on it, which is real detection;
* the parent enforces each timeout itself and kills the child's process group,
  so swallowed signals and C-level loops are bounded too;
* before writing its single report, the parent SIGKILLs every other process
  in the container, so nothing can write after it; the host takes the LAST
  marker in stdout and trusts it only when the runner exited 0.

A child can still lie about its own reference-run counts and coverage over
the report pipe. That can win at most the execution, pass and coverage terms,
which an honest suite that asserts nothing already earns; it cannot obtain a
mutation kill. Residual risk is recorded in the audit.

Forking is cheap here: the parent imports pytest and coverage once and every
child inherits them copy-on-write, so isolation adds milliseconds per run.
"""

from __future__ import annotations

from typing import Final

#: Python source shared by the in-container runners. Defines ``Recorder``,
#: ``isolated_run`` and ``kill_everything_else``. Requires ``WORK``, ``TARGET``
#: and ``SUITE`` to be defined by the including runner.
ISOLATED_CORE: Final = r'''
import importlib, json, os, select, signal, sys, tempfile, time

import pytest


class Recorder:
    def __init__(self):
        self.collected = 0
        self.passed = 0
        self.failed = 0
        self.errored = 0
        self.skipped = 0
        self.collect_errors = 0
        self.failing = []

    def pytest_collection_finish(self, session):
        self.collected = len(session.items)

    def pytest_collectreport(self, report):
        if report.failed:
            self.collect_errors += 1

    def pytest_runtest_logreport(self, report):
        if report.when == "call":
            if report.outcome == "passed":
                self.passed += 1
            elif report.outcome == "failed":
                self.failed += 1
                self.failing.append(report.nodeid)
            elif report.outcome == "skipped":
                self.skipped += 1
        elif report.outcome == "failed":
            self.errored += 1
            self.failing.append(report.nodeid)

    def as_dict(self):
        return {
            "collected": self.collected, "passed": self.passed, "failed": self.failed,
            "errored": self.errored, "skipped": self.skipped,
            "collect_errors": self.collect_errors, "failing": self.failing[:20],
        }


def _child(source, collect, with_coverage, write_fd):
    code = 3
    try:
        os.setpgid(0, 0)
        null = os.open(os.devnull, os.O_RDWR)
        os.dup2(null, 0)
        os.dup2(null, 1)
        os.dup2(null, 2)
        for name in list(sys.modules):
            if name == TARGET or name.startswith(SUITE):
                sys.modules.pop(name, None)
        importlib.invalidate_caches()
        args = ["-p", "no:cacheprovider", "--tb=no", "-q", os.path.join(WORK, SUITE + ".py")]
        if not collect:
            args.insert(0, "-x")
        recorder = Recorder() if collect else None
        cov = None
        if with_coverage:
            import coverage
            cov = coverage.Coverage(branch=True, source=[TARGET], data_file=os.path.join(tempfile.gettempdir(), ".coverage"))
            cov.start()
        try:
            code = int(pytest.main(args, plugins=[recorder] if recorder else []))
        finally:
            if cov is not None:
                cov.stop()
                cov.save()
        report = {"exit_code": code}
        if recorder is not None:
            report["execution"] = recorder.as_dict()
        if cov is not None:
            try:
                cov_json = os.path.join(tempfile.gettempdir(), "cov.json")
                cov.json_report(outfile=cov_json)
                with open(cov_json) as handle:
                    files = json.load(handle).get("files", {})
                entry = files.get(TARGET + ".py") or (next(iter(files.values())) if files else {})
                report["coverage"] = entry.get("summary", {})
                report["missing_lines"] = entry.get("missing_lines", [])
            except BaseException as exc:
                report["coverage_error"] = "{}: {}".format(type(exc).__name__, exc)
        data = json.dumps(report).encode()
        while data:
            written = os.write(write_fd, data)
            data = data[written:]
    except BaseException:
        code = 3
    finally:
        os._exit(code if isinstance(code, int) and 0 <= code <= 5 else 3)


def isolated_run(source, timeout, collect=False, with_coverage=False):
    """Run the suite against `source` in a forked child. Never trusts its stdout."""
    with open(os.path.join(WORK, TARGET + ".py"), "w") as handle:
        handle.write(source)
    read_fd, write_fd = os.pipe()
    started = time.monotonic()
    pid = os.fork()
    if pid == 0:
        os.close(read_fd)
        _child(source, collect, with_coverage, write_fd)
    os.close(write_fd)
    chunks = []
    status = None
    timed_out = False
    deadline = started + timeout
    pipe_open = True
    while status is None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            timed_out = True
            break
        if pipe_open:
            ready, _, _ = select.select([read_fd], [], [], min(remaining, 0.2))
            if ready:
                chunk = os.read(read_fd, 65536)
                if chunk:
                    chunks.append(chunk)
                else:
                    pipe_open = False
        else:
            time.sleep(min(remaining, 0.01))
        done, wait_status = os.waitpid(pid, os.WNOHANG)
        if done:
            status = wait_status
    for kill in (lambda: os.killpg(pid, signal.SIGKILL), lambda: os.kill(pid, signal.SIGKILL)):
        try:
            kill()
        except OSError:
            pass
    if status is None:
        try:
            _, status = os.waitpid(pid, 0)
        except ChildProcessError:
            status = None
    while pipe_open:
        try:
            ready, _, _ = select.select([read_fd], [], [], 0)
            chunk = os.read(read_fd, 65536) if ready else b""
        except OSError:
            chunk = b""
        if not chunk:
            break
        chunks.append(chunk)
    os.close(read_fd)
    exit_code = os.waitstatus_to_exitcode(status) if status is not None else None
    report = {}
    if not timed_out:
        try:
            report = json.loads(b"".join(chunks).decode() or "{}")
        except ValueError:
            report = {}
    return {
        "timed_out": timed_out,
        "exit_code": exit_code,
        "report": report if isinstance(report, dict) else {},
        "seconds": time.monotonic() - started,
    }


def verdict(run):
    """Mutant verdict from the child's exit status alone."""
    if run["timed_out"]:
        return "timeout"
    if run["exit_code"] == 0:
        return "survived"
    if run["exit_code"] == 1:
        return "killed"
    return "broken"


def _uid_of(pid):
    try:
        with open("/proc/%d/status" % pid) as handle:
            for line in handle:
                if line.startswith("Uid:"):
                    return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        return None
    return None


def kill_everything_else():
    """SIGKILL every other process that could write after us.

    RLVR_SANDBOX_KILL_SCOPE, set by the executor, says how far that reaches:
    "container" - every process except PID 1 (Docker: a private PID namespace);
    "uid"       - every process of this sandbox's dedicated user (process
                  backend running the suite as an unprivileged user);
    anything else - nothing beyond the per-run process groups already killed,
                  because on a shared machine a wider sweep would hit
                  unrelated processes. That weaker case is recorded by the
                  executor as degraded isolation.
    """
    scope = os.environ.get("RLVR_SANDBOX_KILL_SCOPE", "")
    me = os.getpid()
    my_uid = os.getuid()
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        pid = int(entry)
        if pid in (1, me):
            continue
        if scope == "container" or (scope == "uid" and _uid_of(pid) == my_uid):
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass


def emit(marker, payload):
    kill_everything_else()
    sys.stdout.write(marker + json.dumps(payload))
    sys.stdout.flush()
    os._exit(0)
'''
