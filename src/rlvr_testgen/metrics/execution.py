"""Does the suite actually run, and what happened when it did.

Pure in the sense that matters here: same inputs give the same outputs, and
nothing is cached between calls. Never raises - a malformed suite comes back as
a zero-scored result, because during training a metric that throws takes the
whole run down with it.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from rlvr_testgen.metrics.harness import (
    EXECUTION_RUNNER,
    MARKER,
    build_files,
    parse_payload,
)
from rlvr_testgen.sandbox.executor import SandboxExecutor
from rlvr_testgen.sandbox.result import Status

RUNNER_FILE = "_run_tests.py"
DEFAULT_TIMEOUT_S = 60


@dataclass(frozen=True, slots=True)
class ExecutionMetrics:
    """Outcome counts for one run of a candidate suite."""

    status: Status
    collected: int
    passed: int
    failed: int
    errored: int
    skipped: int
    collect_errors: int
    exit_code: int | None
    duration_s: float
    failing: tuple[str, ...] = ()
    detail: str = ""

    @classmethod
    def zero(cls, status: Status, detail: str, duration_s: float = 0.0) -> ExecutionMetrics:
        return cls(
            status=status,
            collected=0,
            passed=0,
            failed=0,
            errored=0,
            skipped=0,
            collect_errors=0,
            exit_code=None,
            duration_s=duration_s,
            detail=detail,
        )

    @property
    def ran(self) -> bool:
        """Pytest collected tests, and none of them failed to even start."""
        return self.collected > 0 and self.collect_errors == 0

    @property
    def score(self) -> float:
        """The w2 reward term: the suite executed rather than failing to load."""
        return 1.0 if self.ran else 0.0

    @property
    def all_passed(self) -> bool:
        """Basis for w3 - every test green against the implementation supplied."""
        return self.ran and self.failed == 0 and self.errored == 0 and self.passed > 0

    @property
    def pass_rate(self) -> float:
        return self.passed / self.collected if self.collected else 0.0


def run_tests(
    test_code: str,
    function_code: str,
    *,
    executor: SandboxExecutor,
    function_name: str | None = None,
    timeout: int = DEFAULT_TIMEOUT_S,
) -> ExecutionMetrics:
    """Execute a candidate suite against an implementation, in the sandbox.

    Takes plain strings rather than a TestGenExample, so the metrics stay
    decoupled from the dataset schema. The same call works for a reference
    implementation, a mutant, or a hand-written fixture.
    """
    started = time.perf_counter()
    files = build_files(function_code, test_code, function_name)
    files[RUNNER_FILE] = EXECUTION_RUNNER

    result = executor.execute(files, ["python", RUNNER_FILE], timeout=timeout, expect_marker=MARKER)
    elapsed = time.perf_counter() - started

    payload = parse_payload(result.stdout)
    if payload is None:
        # No payload means the runner never reached its final write: a timeout,
        # an OOM kill, or a harness failure. The sandbox status already records
        # which, and that distinction is load-bearing for the reward.
        return ExecutionMetrics.zero(
            result.status,
            result.detail or "runner produced no result",
            duration_s=elapsed,
        )

    collected = int(payload.get("collected", 0))
    return ExecutionMetrics(
        status=result.status,
        collected=collected,
        passed=int(payload.get("passed", 0)),
        failed=int(payload.get("failed", 0)),
        errored=int(payload.get("errored", 0)),
        skipped=int(payload.get("skipped", 0)),
        collect_errors=int(payload.get("collect_errors", 0)),
        exit_code=payload.get("exit_code"),
        duration_s=elapsed,
        failing=tuple(str(item) for item in payload.get("failing", [])),
        detail="" if collected else "pytest collected zero tests",
    )
