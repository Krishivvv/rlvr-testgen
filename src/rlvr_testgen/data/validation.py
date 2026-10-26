"""Verify that reference solutions actually execute, using the Day 2 sandbox.

Why this matters more than it looks: a broken reference solution produces a
permanently-zero reward for that example. During GRPO that example drags down
the group mean for every rollout it appears in, and because the advantage is
computed *relative to the group*, it silently distorts the learning signal for
the examples around it. Bad training data here is not noise, it is bias.

Verification is batched. Day 2 measured ~880 ms of Docker lifecycle plus ~1.1 s
of pytest startup per container, both paid per *container* rather than per
test. Verifying ~1,100 examples one at a time would take about 42 minutes;
batching them into groups of 25 brings that down to a few minutes.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field

from rlvr_testgen.data.schema import TestGenExample
from rlvr_testgen.sandbox.executor import SandboxExecutor

logger = logging.getLogger(__name__)

DEFAULT_BATCH_SIZE = 25
DEFAULT_TIMEOUT_S = 180

_RESULT_MARKER = "###RESULTS###"

# Runs each test file in-process and reports a per-file exit code, so one
# container yields per-example attribution. Results go to stdout after a marker
# rather than to a file, which avoids needing to extract artifacts from the
# container before it is destroyed.
_RUNNER = f"""
import contextlib, io, json, sys
import pytest

results = {{}}
for path in sys.argv[1:]:
    sink = io.StringIO()
    try:
        with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            code = int(pytest.main(["-q", "-p", "no:cacheprovider", "--tb=no", "-x", path]))
    except BaseException:
        code = -1
    results[path] = code

sys.stdout.write({_RESULT_MARKER!r} + json.dumps(results))
"""

_EXIT_REASONS = {
    1: "reference tests fail against the reference solution",
    2: "collection error - the module could not be imported",
    3: "pytest internal error",
    4: "pytest usage error",
    5: "no tests were collected",
    -1: "the runner crashed on this file",
}


@dataclass(slots=True)
class VerificationReport:
    """Which examples survived execution, and why the rest did not."""

    passed: list[TestGenExample] = field(default_factory=list)
    failed: list[tuple[TestGenExample, str]] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.passed) + len(self.failed)

    @property
    def pass_rate(self) -> float:
        return len(self.passed) / self.total if self.total else 0.0

    def extend(self, other: VerificationReport) -> None:
        self.passed.extend(other.passed)
        self.failed.extend(other.failed)


def build_check_module(example: TestGenExample) -> str:
    """Assemble one self-contained pytest module for an example.

    Implementation first, tests second, in a single file - matching the
    ``reference_tests`` convention that tests assume the function is already in
    scope. Day 5 substitutes a mutant by replacing only the first half.
    """
    tests = example.reference_tests or (
        f"def test_{example.function_name}_is_defined():\n"
        f"    assert callable({example.function_name})\n"
    )
    return f"{example.reference_solution.rstrip()}\n\n\n{tests.strip()}\n"


def verify_examples(
    examples: Sequence[TestGenExample],
    executor: SandboxExecutor,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    timeout: int = DEFAULT_TIMEOUT_S,
) -> VerificationReport:
    """Execute every example's reference solution and report which ones work."""
    report = VerificationReport()
    if not examples:
        return report

    for start in range(0, len(examples), batch_size):
        batch = examples[start : start + batch_size]
        logger.info("verifying %d-%d of %d", start + 1, start + len(batch), len(examples))
        report.extend(_verify_batch(batch, executor, timeout=timeout))

    return report


def _verify_batch(
    batch: Sequence[TestGenExample], executor: SandboxExecutor, *, timeout: int
) -> VerificationReport:
    """Run one batch, bisecting on failure to isolate the culprit.

    A single hanging example would otherwise take its whole batch down with it.
    Halving on failure isolates it in log2(batch_size) extra runs instead of
    discarding 25 good examples.
    """
    report = VerificationReport()
    files = {f"test_{example.module_name}.py": build_check_module(example) for example in batch}
    files["_runner.py"] = _RUNNER

    result = executor.execute(
        files,
        ["python", "_runner.py", *sorted(name for name in files if name != "_runner.py")],
        timeout=timeout,
        expect_marker=_RESULT_MARKER,
    )

    exit_codes = _parse_results(result.stdout)
    if exit_codes is None:
        if len(batch) == 1:
            reason = f"{result.status.value}: {result.detail or 'no per-file result'}"
            report.failed.append((batch[0], reason))
            return report
        midpoint = len(batch) // 2
        logger.warning("batch of %d returned %s - bisecting", len(batch), result.status.value)
        report.extend(_verify_batch(batch[:midpoint], executor, timeout=timeout))
        report.extend(_verify_batch(batch[midpoint:], executor, timeout=timeout))
        return report

    for example in batch:
        code = exit_codes.get(f"test_{example.module_name}.py")
        if code == 0:
            report.passed.append(example)
        elif code is None:
            report.failed.append((example, "the runner produced no result for this file"))
        else:
            report.failed.append((example, _EXIT_REASONS.get(code, f"pytest exit {code}")))
    return report


def _parse_results(stdout: str) -> dict[str, int] | None:
    """Recover the runner's JSON payload from stdout."""
    marker = stdout.rfind(_RESULT_MARKER)
    if marker < 0:
        return None
    try:
        payload = json.loads(stdout[marker + len(_RESULT_MARKER) :].strip())
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    return {str(key): int(value) for key, value in payload.items()}
