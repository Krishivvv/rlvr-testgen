"""Shared execution scaffolding for the metric modules.

Not a metric itself. The metrics are required to stay independent of one
another, so the file layout and the in-container runner scripts live here
rather than inside any one of them.
"""

from __future__ import annotations

import json
from typing import Any, Final

TARGET_MODULE: Final = "target"
TEST_MODULE: Final = "test_suite"

#: Runners emit their JSON payload after this marker so it can be recovered
#: from stdout without needing to extract a file from the container.
MARKER: Final = "###METRICS###"


def build_files(
    function_code: str,
    test_code: str,
    function_name: str | None = None,
) -> dict[str, str]:
    """Lay the function and its tests out as two modules, not one.

    Day 3 concatenated them into a single file, which is correct for checking
    that a reference solution executes. It is wrong for coverage: the test
    functions' own lines would sit in the same file and count as covered, so
    any suite would score well simply by existing. Splitting them lets coverage
    be pointed at ``target.py`` alone, making the scoping exact.

    ``import *`` skips names beginning with an underscore, so the target is
    also imported explicitly when its name is known. Nothing imported here can
    be collected as a test, because the schema rejects function names starting
    with "test".
    """
    header = [f"from {TARGET_MODULE} import *  # noqa: F403"]
    if function_name:
        header.append(f"from {TARGET_MODULE} import {function_name}  # noqa: F401")

    return {
        f"{TARGET_MODULE}.py": function_code.rstrip() + "\n",
        f"{TEST_MODULE}.py": "\n".join(header) + "\n\n" + test_code.strip() + "\n",
    }


def parse_payload(stdout: str) -> dict[str, Any] | None:
    """Recover a runner's JSON payload from stdout."""
    index = stdout.rfind(MARKER)
    if index < 0:
        return None
    try:
        payload = json.loads(stdout[index + len(MARKER) :].strip())
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


# Runs the suite and reports per-outcome counts. Counts come from pytest's own
# report hooks rather than from scraping terminal output, which changes between
# releases and between verbosity settings.
EXECUTION_RUNNER: Final = f'''
import json, sys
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
            # A failure in setup or teardown is an error, not a test failure.
            self.errored += 1
            self.failing.append(report.nodeid)


recorder = Recorder()
code = pytest.main(
    ["-p", "no:cacheprovider", "--tb=no", "-q", "{TEST_MODULE}.py"],
    plugins=[recorder],
)

sys.stdout.write("{MARKER}" + json.dumps({{
    "exit_code": int(code),
    "collected": recorder.collected,
    "passed": recorder.passed,
    "failed": recorder.failed,
    "errored": recorder.errored,
    "skipped": recorder.skipped,
    "collect_errors": recorder.collect_errors,
    "failing": recorder.failing[:20],
}}))
'''


# Same run, under coverage, scoped to the target module only.
COVERAGE_RUNNER: Final = f'''
import json, os, sys, tempfile
import coverage
import pytest

cov = coverage.Coverage(
    branch=True,
    source=["{TARGET_MODULE}"],
    data_file=os.path.join(tempfile.gettempdir(), ".coverage"),
)
cov.start()
try:
    code = pytest.main(["-p", "no:cacheprovider", "--tb=no", "-q", "{TEST_MODULE}.py"])
finally:
    cov.stop()
    cov.save()

payload = {{"exit_code": int(code)}}
try:
    cov_json = os.path.join(tempfile.gettempdir(), "cov.json")
    cov.json_report(outfile=cov_json)
    with open(cov_json) as handle:
        report = json.load(handle)
    files = report.get("files", {{}})
    entry = files.get("{TARGET_MODULE}.py")
    if entry is None and files:
        entry = next(iter(files.values()))
    entry = entry or {{}}
    payload["summary"] = entry.get("summary", {{}})
    payload["missing_lines"] = entry.get("missing_lines", [])
except Exception as exc:
    payload["error"] = "{{}}: {{}}".format(type(exc).__name__, exc)

sys.stdout.write("{MARKER}" + json.dumps(payload))
'''
