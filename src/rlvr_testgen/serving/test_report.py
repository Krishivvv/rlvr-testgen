"""What each generated test did when it ran, for people to read.

The reward keeps only counts, because it runs thousands of times in training. A person
watching a demo wants to see each test and why it failed, so the page asks for this one
extra run in the same sandbox, after scoring. It cannot change the score, and if it
fails the page simply goes without it.
"""

from __future__ import annotations

import logging
from typing import Any, Final

from rlvr_testgen.metrics.harness import MARKER, TEST_MODULE, build_files, parse_payload
from rlvr_testgen.sandbox.base import Executor

logger = logging.getLogger(__name__)

RUNNER_FILE: Final = "_report_tests.py"
TIMEOUT_S: Final = 30

REPORT_RUNNER: Final = f'''
import json, sys
import pytest

MAX_TESTS = 40
MAX_LINES = 8
MAX_WIDTH = 200


def explain(report):
    # The failing source line is indented; pytest's explanation starts with E.
    lines = []
    for line in report.longreprtext.splitlines():
        if line.startswith("    "):
            lines.append(line.strip())
        elif line[:1] in (">", "E"):
            lines.append(line[1:].strip())
    # The bare ^^^^ lines only make sense under a monospaced source line with its indent.
    return [line[:MAX_WIDTH] for line in lines if line.strip("^~ ")][:MAX_LINES]


class Recorder:
    def __init__(self):
        self.rows = []

    def add(self, name, outcome, report):
        if len(self.rows) < MAX_TESTS:
            self.rows.append({{"name": name, "outcome": outcome, "message": explain(report)}})

    def pytest_collectreport(self, report):
        if report.failed:
            self.add("(could not load the tests)", "error", report)

    def pytest_runtest_logreport(self, report):
        name = report.nodeid.split("::", 1)[-1]
        if report.when == "call":
            self.add(name, report.outcome, report)
        elif report.outcome == "failed":
            self.add(name, "error", report)


recorder = Recorder()
pytest.main(
    ["-p", "no:cacheprovider", "--tb=short", "-q", "{TEST_MODULE}.py"],
    plugins=[recorder],
)
sys.stdout.write("{MARKER}" + json.dumps({{"tests": recorder.rows}}))
'''


def run_report(
    test_code: str, function_code: str, function_name: str, executor: Executor
) -> list[dict[str, Any]] | None:
    """Each test's name, outcome and failure lines, or None if that could not be found out."""
    try:
        files = build_files(function_code, test_code, function_name)
        files[RUNNER_FILE] = REPORT_RUNNER
        result = executor.execute(
            files, ["python", RUNNER_FILE], timeout=TIMEOUT_S, expect_marker=MARKER
        )
        payload = parse_payload(result.stdout)
    except Exception as exc:
        logger.warning("no test report: %s", exc)
        return None
    tests = payload.get("tests") if payload else None
    return tests if isinstance(tests, list) else None
