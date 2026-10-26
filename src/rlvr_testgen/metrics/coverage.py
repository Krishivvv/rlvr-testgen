"""How much of the target function a candidate suite actually reaches.

Branch coverage, not statement coverage. A test that calls a function once
achieves high statement coverage while checking nothing about its logic, which
is precisely the failure mode this project exists to measure.

Coverage is scoped to target.py alone. See harness.build_files: the
implementation and the tests are written as separate modules so that the test
code's own lines cannot inflate the number.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from rlvr_testgen.metrics.harness import (
    COVERAGE_RUNNER,
    MARKER,
    build_files,
    parse_payload,
)
from rlvr_testgen.sandbox.executor import SandboxExecutor
from rlvr_testgen.sandbox.result import Status

RUNNER_FILE = "_run_coverage.py"
DEFAULT_TIMEOUT_S = 90


@dataclass(frozen=True, slots=True)
class CoverageMetrics:
    """Line and branch coverage of the function under test."""

    status: Status
    statement_coverage: float
    branch_coverage: float
    covered_statements: int
    total_statements: int
    covered_branches: int
    total_branches: int
    uncovered_lines: tuple[int, ...]
    duration_s: float
    detail: str = ""

    @classmethod
    def zero(cls, status: Status, detail: str, duration_s: float = 0.0) -> CoverageMetrics:
        return cls(
            status=status,
            statement_coverage=0.0,
            branch_coverage=0.0,
            covered_statements=0,
            total_statements=0,
            covered_branches=0,
            total_branches=0,
            uncovered_lines=(),
            duration_s=duration_s,
            detail=detail,
        )

    @property
    def score(self) -> float:
        """The w4 reward term."""
        return self.branch_coverage


def measure_coverage(
    test_code: str,
    function_code: str,
    *,
    executor: SandboxExecutor,
    function_name: str | None = None,
    timeout: int = DEFAULT_TIMEOUT_S,
) -> CoverageMetrics:
    """Run the suite under coverage and report what it reached."""
    started = time.perf_counter()
    files = build_files(function_code, test_code, function_name)
    files[RUNNER_FILE] = COVERAGE_RUNNER

    result = executor.execute(files, ["python", RUNNER_FILE], timeout=timeout, expect_marker=MARKER)
    elapsed = time.perf_counter() - started

    payload = parse_payload(result.stdout)
    if payload is None:
        return CoverageMetrics.zero(
            result.status,
            result.detail or "runner produced no result",
            duration_s=elapsed,
        )

    reported_error = payload.get("error")
    if reported_error:
        return CoverageMetrics.zero(
            result.status,
            f"coverage report failed: {reported_error}",
            duration_s=elapsed,
        )

    summary: dict[str, Any] = payload.get("summary") or {}
    total_statements = int(summary.get("num_statements", 0))
    covered_statements = int(summary.get("covered_lines", 0))
    total_branches = int(summary.get("num_branches", 0))
    covered_branches = int(summary.get("covered_branches", 0))

    statement_coverage = covered_statements / total_statements if total_statements else 0.0

    # A straight-line function has no branches to take. Reporting 0.0 there would
    # punish the suite for the shape of the function; reporting 1.0 would reward
    # it for nothing. Statement coverage is the honest stand-in.
    branch_coverage = covered_branches / total_branches if total_branches else statement_coverage

    return CoverageMetrics(
        status=result.status,
        statement_coverage=statement_coverage,
        branch_coverage=branch_coverage,
        covered_statements=covered_statements,
        total_statements=total_statements,
        covered_branches=covered_branches,
        total_branches=total_branches,
        uncovered_lines=tuple(int(line) for line in payload.get("missing_lines", [])),
        duration_s=elapsed,
        detail="" if total_statements else "coverage reported no statements",
    )
