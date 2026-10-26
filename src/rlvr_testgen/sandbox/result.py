"""Structured outcomes from sandboxed execution.

Classification is deliberately a pure function with no Docker dependency. The
distinction it draws is load-bearing for the Week 2 reward function, so it must
be unit-testable anywhere - including on Kaggle, where no daemon exists.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Final

# GNU coreutils `timeout` exits 124 when it had to terminate the child. This is
# the authoritative timeout signal: unlike a client-side wait, it cannot race.
TIMEOUT_EXIT_CODE: Final = 124

# 128 + signal. Note 137 is produced by BOTH an OOM kill and an explicit
# `docker kill`, so it can never be classified on its own - the OOMKilled flag
# from container state is what disambiguates.
SIGKILL_EXIT_CODE: Final = 137
SIGTERM_EXIT_CODE: Final = 143

_SYNTAX_MARKERS: Final = ("SyntaxError", "IndentationError", "TabError")


class PytestExitCode(enum.IntEnum):
    """Documented pytest exit codes. See pytest docs, "Possible exit codes"."""

    OK = 0
    TESTS_FAILED = 1
    INTERRUPTED = 2
    INTERNAL_ERROR = 3
    USAGE_ERROR = 4
    NO_TESTS_COLLECTED = 5


class Status(enum.Enum):
    """Outcome of one sandboxed command.

    TEST_FAILURE ("the tests ran and failed") and COLLECTION_ERROR ("the tests
    could not run") must never be collapsed into one another: they earn
    opposite rewards, and merging them corrupts training silently.
    """

    SUCCESS = "success"
    SYNTAX_ERROR = "syntax_error"
    COLLECTION_ERROR = "collection_error"
    TEST_FAILURE = "test_failure"
    TIMEOUT = "timeout"
    RESOURCE_EXCEEDED = "resource_exceeded"
    SANDBOX_ERROR = "sandbox_error"

    @property
    def is_harness_failure(self) -> bool:
        """True when the harness broke, not the code under test.

        Week 2 contract: a SANDBOX_ERROR must never be scored as reward 0.
        Zero means "your tests were worthless"; this means "we failed to
        measure". Conflating them feeds noise into GRPO's group-relative
        advantage, which is close to undebuggable after the fact.
        """
        return self is Status.SANDBOX_ERROR


@dataclass(frozen=True, slots=True)
class ExecutionResult:
    """Everything the reward function needs to know about one execution."""

    status: Status
    exit_code: int | None
    stdout: str
    stderr: str
    duration_s: float
    detail: str = ""
    timed_out: bool = False
    oom_killed: bool = False

    @property
    def ok(self) -> bool:
        return self.status is Status.SUCCESS

    @classmethod
    def from_container(
        cls,
        *,
        exit_code: int | None,
        stdout: str,
        stderr: str,
        duration_s: float,
        timed_out: bool = False,
        oom_killed: bool = False,
    ) -> ExecutionResult:
        status, detail = classify(
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            timed_out=timed_out,
            oom_killed=oom_killed,
        )
        return cls(
            status=status,
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            duration_s=duration_s,
            detail=detail,
            timed_out=timed_out,
            oom_killed=oom_killed,
        )

    def premature_exit(self) -> ExecutionResult:
        """Reclassify a clean exit that never reported a result.

        The process exited 0 but the runner's completion marker is absent, so
        nothing was measured. Attributed to the executed code (it terminated
        the interpreter), never to the harness.
        """
        return ExecutionResult(
            status=Status.COLLECTION_ERROR,
            exit_code=self.exit_code,
            stdout=self.stdout,
            stderr=self.stderr,
            duration_s=self.duration_s,
            detail="process exited before reporting a result (premature interpreter exit)",
            timed_out=self.timed_out,
            oom_killed=self.oom_killed,
        )

    @classmethod
    def sandbox_error(cls, detail: str, *, duration_s: float = 0.0) -> ExecutionResult:
        return cls(
            status=Status.SANDBOX_ERROR,
            exit_code=None,
            stdout="",
            stderr="",
            duration_s=duration_s,
            detail=detail,
        )


def classify(
    *,
    exit_code: int | None,
    stdout: str = "",
    stderr: str = "",
    timed_out: bool = False,
    oom_killed: bool = False,
) -> tuple[Status, str]:
    """Map a raw container outcome onto a Status and a human-readable reason.

    Pure: no I/O, no Docker, same inputs give the same outputs.
    """
    # OOM is checked first because it is the more specific cause and shares
    # exit code 137 with a timeout kill.
    if oom_killed:
        return Status.RESOURCE_EXCEEDED, "OOM-killed: exceeded the container memory limit"

    if timed_out or exit_code == TIMEOUT_EXIT_CODE:
        return Status.TIMEOUT, "wall-clock timeout"

    if exit_code is None:
        return Status.SANDBOX_ERROR, "container produced no exit code"

    if exit_code == PytestExitCode.OK:
        return Status.SUCCESS, ""

    if exit_code == PytestExitCode.TESTS_FAILED:
        return Status.TEST_FAILURE, "one or more tests failed"

    if exit_code == PytestExitCode.NO_TESTS_COLLECTED:
        return Status.COLLECTION_ERROR, "pytest collected zero tests"

    if exit_code == PytestExitCode.USAGE_ERROR:
        # Bad CLI arguments are a defect in how we built the command, not in
        # the generated code. Surfacing it as a harness failure keeps it from
        # being silently scored as a bad test suite.
        return Status.SANDBOX_ERROR, "pytest usage error - malformed command"

    if exit_code in (PytestExitCode.INTERRUPTED, PytestExitCode.INTERNAL_ERROR):
        combined = f"{stdout}\n{stderr}"
        for marker in _SYNTAX_MARKERS:
            if marker in combined:
                return Status.SYNTAX_ERROR, f"{marker} raised during collection"
        return Status.COLLECTION_ERROR, "tests could not be collected"

    if exit_code in (SIGKILL_EXIT_CODE, SIGTERM_EXIT_CODE):
        # Killed by a signal with no OOM flag and no timeout: most often a
        # fork bomb hitting the pids limit.
        return Status.RESOURCE_EXCEEDED, f"terminated by signal (exit {exit_code})"

    # The interpreter itself died - segfault, abort, os._exit with a custom
    # code. Attributed to the generated code rather than the harness, so it
    # scores zero instead of invalidating the measurement.
    return Status.COLLECTION_ERROR, f"unexpected exit code {exit_code}"
