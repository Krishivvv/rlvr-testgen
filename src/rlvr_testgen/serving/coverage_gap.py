"""The coverage-versus-mutation demonstration: same coverage, different fault detection.

No language model is involved. Two hand-written suites for one function run in
the sandbox, and each is measured for coverage and for how many planted bugs it
catches. ``scripts/demo_coverage_gap.py`` and the web app share this data.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from rlvr_testgen.metrics.coverage import measure_coverage
from rlvr_testgen.metrics.mutation import MutationEngine
from rlvr_testgen.sandbox.base import Executor
from rlvr_testgen.serving.pipeline import mutant_changes

FUNCTION = """
def classify(n):
    if n < 0:
        return "negative"
    if n == 0:
        return "zero"
    return "positive"
"""

THOROUGH = """
def test_negative():
    assert classify(-5) == "negative"


def test_zero():
    assert classify(0) == "zero"


def test_positive():
    assert classify(7) == "positive"
"""

HOLLOW = """
def test_it_runs():
    classify(7)


def test_it_runs_again():
    classify(-1)
    classify(0)
"""

SUITES = [("Thorough suite", THOROUGH), ("Hollow suite (no assertions)", HOLLOW)]


def run_live(
    executor: Executor,
    progress: Callable[[str, str, str | None], None],
    catalogue_version: str = "1",
) -> dict[str, Any]:
    """Measure both suites in the sandbox; the same shape as the stored evidence."""
    engine = MutationEngine(catalogue_version=catalogue_version)
    mutants = engine.generate_mutants(FUNCTION)
    executor.ensure_image()
    suites = []
    for step, (name, code) in zip(("thorough", "hollow"), SUITES, strict=True):
        progress(step, "running", "Measuring coverage, then every planted bug")
        started = time.perf_counter()
        coverage = measure_coverage(code, FUNCTION, executor=executor, function_name="classify")
        coverage_seconds = time.perf_counter() - started
        started = time.perf_counter()
        mutation = engine.compute_mutation_score(
            code, FUNCTION, executor=executor, function_name="classify"
        )
        mutation_seconds = time.perf_counter() - started
        suites.append(
            {
                "name": name,
                "code": code,
                "statement_coverage": coverage.statement_coverage,
                "branch_coverage": coverage.branch_coverage,
                "covered_branches": coverage.covered_branches,
                "total_branches": coverage.total_branches,
                "covered_statements": coverage.covered_statements,
                "total_statements": coverage.total_statements,
                "mutation": mutation.to_dict(),
                "coverage_seconds": coverage_seconds,
                "mutation_seconds": mutation_seconds,
            }
        )
        progress(step, "completed", f"{mutation.killed} of {mutation.scored} bugs caught")
    return {
        "catalogue_version": catalogue_version,
        "function": FUNCTION,
        "mutants": mutant_changes(FUNCTION, mutants),
        "suites": suites,
        "sandbox_backend": executor.backend,
    }
