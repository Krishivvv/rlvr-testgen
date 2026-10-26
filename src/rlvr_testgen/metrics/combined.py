"""One-container measurement of a candidate suite: the reward's execution path.

The standalone metric functions (``run_tests``, ``measure_coverage``,
``compute_mutation_score``) each provision their own container, which keeps
them independently testable. The reward cannot afford that: three containers
cost about 7 s, and the reward is computed ~10,000 times per training run
(``docs/sandbox_performance.md``). This module composes the same measurements
inside ONE container:

1. the suite runs once against the reference implementation, under branch
   coverage, with per-test outcomes taken from pytest's report hooks
   (SRS FR-EP-01, FR-CV-01: coverage during the FR-EP-01 execution);
2. only if every collected test passed (FR-EP-04), the cached mutant set runs
   in the same process, each mutant bounded by its own timer.

The results are returned as the same dataclasses the standalone metrics use,
and mutation verdicts are scored by :func:`score_verdicts`, the single scoring
path, so both routes give identical numbers for identical inputs.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any

from rlvr_testgen.metrics.coverage import CoverageMetrics
from rlvr_testgen.metrics.execution import ExecutionMetrics
from rlvr_testgen.metrics.harness import (
    MARKER,
    TARGET_MODULE,
    TEST_MODULE,
    build_files,
    parse_payload,
)
from rlvr_testgen.metrics.mutation import (
    MUTANT_LOOP,
    REFERENCE_ID,
    VERDICT_SURVIVED,
    MutantSet,
    MutationScore,
    score_verdicts,
)
from rlvr_testgen.sandbox.executor import SandboxExecutor
from rlvr_testgen.sandbox.result import Status

RUNNER_FILE = "_run_measure.py"
MUTANTS_FILE = "mutants.json"


@dataclass(frozen=True, slots=True)
class SuiteMeasurement:
    """Everything measured about one suite in one container."""

    status: Status
    execution: ExecutionMetrics
    coverage: CoverageMetrics
    mutation: MutationScore
    reference_seconds: float
    container_seconds: float
    detail: str = ""

    @property
    def harness_failure(self) -> bool:
        """The sandbox failed to measure; this is not a verdict on the suite."""
        return self.status.is_harness_failure


def measure_suite(
    test_code: str,
    function_code: str,
    *,
    function_name: str | None,
    mutant_set: MutantSet,
    executor: SandboxExecutor,
    per_mutant_timeout: int = 5,
    reference_timeout: int = 20,
    timeout: int = 180,
) -> SuiteMeasurement:
    """Measure execution, coverage and mutation score in a single container."""
    started = time.perf_counter()
    files = build_files(function_code, test_code, function_name)
    files[MUTANTS_FILE] = json.dumps(
        [{"id": mutant.id, "source": mutant.source} for mutant in mutant_set.mutants]
    )
    files[RUNNER_FILE] = _build_runner(per_mutant_timeout, reference_timeout)

    result = executor.execute(files, ["python", RUNNER_FILE], timeout=timeout, expect_marker=MARKER)
    elapsed = time.perf_counter() - started
    payload = parse_payload(result.stdout)

    if payload is None or "execution" not in payload:
        detail = result.detail or "runner produced no result"
        return SuiteMeasurement(
            status=result.status,
            execution=ExecutionMetrics.zero(result.status, detail, duration_s=elapsed),
            coverage=CoverageMetrics.zero(result.status, detail, duration_s=elapsed),
            mutation=MutationScore.zero(
                detail,
                status=result.status,
                total_generated=len(mutant_set.mutants),
                duration_s=elapsed,
                catalogue_version=mutant_set.catalogue_version,
            ),
            reference_seconds=0.0,
            container_seconds=elapsed,
            detail=detail,
        )

    execution = _execution(payload["execution"], result.status, elapsed)
    coverage = _coverage(payload, result.status, elapsed)

    if not execution.all_passed:
        mutation = score_verdicts(
            mutant_set, {REFERENCE_ID: "killed"}, status=result.status, duration_s=0.0
        )
    elif not mutant_set.mutants:
        mutation = MutationScore.zero(
            "no mutants could be generated from this function",
            status=result.status,
            reference_passed=True,
            evaluated=True,
            catalogue_version=mutant_set.catalogue_version,
        )
    else:
        verdicts = {REFERENCE_ID: VERDICT_SURVIVED}
        verdicts.update(
            {str(item.get("id")): str(item.get("outcome")) for item in payload.get("mutants", [])}
        )
        mutation = score_verdicts(
            mutant_set,
            verdicts,
            status=result.status,
            duration_s=float(payload.get("mutation_seconds", 0.0)),
        )

    return SuiteMeasurement(
        status=result.status,
        execution=execution,
        coverage=coverage,
        mutation=mutation,
        reference_seconds=float(payload.get("reference_seconds", 0.0)),
        container_seconds=elapsed,
    )


def _execution(data: dict[str, Any], status: Status, elapsed: float) -> ExecutionMetrics:
    if data.get("timed_out"):
        return ExecutionMetrics.zero(Status.TIMEOUT, "suite exceeded its time limit", elapsed)
    collected = int(data.get("collected", 0))
    return ExecutionMetrics(
        status=status,
        collected=collected,
        passed=int(data.get("passed", 0)),
        failed=int(data.get("failed", 0)),
        errored=int(data.get("errored", 0)),
        skipped=int(data.get("skipped", 0)),
        collect_errors=int(data.get("collect_errors", 0)),
        exit_code=data.get("exit_code"),
        duration_s=elapsed,
        failing=tuple(str(item) for item in data.get("failing", [])),
        detail="" if collected else "pytest collected zero tests",
    )


def _coverage(payload: dict[str, Any], status: Status, elapsed: float) -> CoverageMetrics:
    error = payload.get("coverage_error")
    if error:
        return CoverageMetrics.zero(status, f"coverage report failed: {error}", elapsed)
    summary: dict[str, Any] = payload.get("coverage") or {}
    total_statements = int(summary.get("num_statements", 0))
    covered_statements = int(summary.get("covered_lines", 0))
    total_branches = int(summary.get("num_branches", 0))
    covered_branches = int(summary.get("covered_branches", 0))
    statement = covered_statements / total_statements if total_statements else 0.0
    # FR-CV-05: no branches -> statement coverage, recorded via total_branches == 0.
    branch = covered_branches / total_branches if total_branches else statement
    return CoverageMetrics(
        status=status,
        statement_coverage=statement,
        branch_coverage=branch,
        covered_statements=covered_statements,
        total_statements=total_statements,
        covered_branches=covered_branches,
        total_branches=total_branches,
        uncovered_lines=tuple(int(n) for n in payload.get("missing_lines", [])),
        duration_s=elapsed,
        detail="" if total_statements else "coverage reported no statements",
    )


def _build_runner(per_mutant_timeout: int, reference_timeout: int) -> str:
    return (
        _RUNNER.replace("__MUTANT_LOOP__", MUTANT_LOOP)
        .replace("__MARKER__", MARKER)
        .replace("__TARGET__", TARGET_MODULE)
        .replace("__SUITE__", TEST_MODULE)
        .replace("__MUTANTS__", MUTANTS_FILE)
        .replace("__PER_MUTANT__", str(per_mutant_timeout))
        .replace("__REFERENCE_TIMEOUT__", str(reference_timeout))
    )


_RUNNER = """
import contextlib, importlib, io, json, os, pathlib, shutil, signal, sys, time

import coverage
import pytest

WORK = "/tmp/work"
os.makedirs(WORK, exist_ok=True)
shutil.copy("__SUITE__.py", WORK)
shutil.copyfile("__TARGET__.py", os.path.join(WORK, "__TARGET__.py"))
sys.path.insert(0, WORK)
os.chdir(WORK)
suite_path = os.path.join(WORK, "__SUITE__.py")
mutants = json.loads(pathlib.Path("/sandbox/__MUTANTS__").read_text())

__MUTANT_LOOP__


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


payload = {}
recorder = Recorder()
cov = coverage.Coverage(branch=True, source=["__TARGET__"], data_file="/tmp/.coverage")
TIMED_OUT[0] = False
signal.setitimer(signal.ITIMER_REAL, __REFERENCE_TIMEOUT__, 0.5)
started = time.perf_counter()
code = None
try:
    cov.start()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            code = int(pytest.main(
                ["-p", "no:cacheprovider", "--tb=no", "-q", suite_path], plugins=[recorder]
            ))
    finally:
        cov.stop()
        cov.save()
except BaseException:
    code = None
finally:
    signal.setitimer(signal.ITIMER_REAL, 0, 0)
payload["reference_seconds"] = time.perf_counter() - started
payload["execution"] = {
    "exit_code": code,
    "timed_out": TIMED_OUT[0],
    "collected": recorder.collected,
    "passed": recorder.passed,
    "failed": recorder.failed,
    "errored": recorder.errored,
    "skipped": recorder.skipped,
    "collect_errors": recorder.collect_errors,
    "failing": recorder.failing[:20],
}
try:
    cov.json_report(outfile="/tmp/cov.json")
    with open("/tmp/cov.json") as handle:
        report = json.load(handle)
    files = report.get("files", {})
    entry = files.get("__TARGET__.py")
    if entry is None and files:
        entry = next(iter(files.values()))
    entry = entry or {}
    payload["coverage"] = entry.get("summary", {})
    payload["missing_lines"] = entry.get("missing_lines", [])
except BaseException as exc:
    payload["coverage_error"] = "{}: {}".format(type(exc).__name__, exc)

all_passed = (
    code == 0 and not TIMED_OUT[0] and recorder.collected > 0
    and recorder.failed == 0 and recorder.errored == 0 and recorder.passed > 0
)
results = []
started = time.perf_counter()
if all_passed:
    for entry in mutants:
        results.append({"id": entry["id"], "outcome": run_mutant(entry["source"], __PER_MUTANT__)})
payload["mutation_seconds"] = time.perf_counter() - started
payload["mutants"] = results

sys.stdout.write("__MARKER__" + json.dumps(payload))
"""
