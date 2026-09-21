"""Demonstrate the gap between coverage and mutation score.

This is the motivating experiment for the whole project: a test suite that
asserts nothing reaches most of a function, so coverage rates it highly, while
mutation score rates it at zero.

    uv run python scripts/demo_coverage_gap.py

Also reports wall-clock timing, because mutation scoring sits inside the reward
loop and its latency decides whether training is feasible at all.
"""

from __future__ import annotations

import sys
import time

from rlvr_testgen.metrics.coverage import measure_coverage
from rlvr_testgen.metrics.mutation import MutationEngine
from rlvr_testgen.sandbox.executor import SandboxExecutor, daemon_available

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


def main() -> int:
    if not daemon_available():
        print("Docker daemon not reachable.", file=sys.stderr)
        return 1

    engine = MutationEngine()
    mutants = engine.generate_mutants(FUNCTION)
    print(f"Generated {len(mutants)} single-change mutants:\n")
    for mutant in mutants:
        print(f"  {mutant.id}  {mutant.operator:<12} line {mutant.line}")

    rows = []
    with SandboxExecutor() as executor:
        executor.reap_orphans()
        executor.ensure_image()

        for name, suite in SUITES:
            started = time.perf_counter()
            cov = measure_coverage(suite, FUNCTION, executor=executor, function_name="classify")
            cov_s = time.perf_counter() - started

            started = time.perf_counter()
            mut = engine.compute_mutation_score(
                suite, FUNCTION, executor=executor, function_name="classify"
            )
            mut_s = time.perf_counter() - started

            rows.append((name, cov, mut, cov_s, mut_s))

        leftover = len(executor.client.containers.list(all=True))

    print(f"\n{'':<32} {'statement':>10} {'branch':>8} {'mutation':>9} {'killed':>8}")
    print("-" * 72)
    for name, cov, mut, _, _ in rows:
        print(
            f"{name:<32} {cov.statement_coverage:>9.0%} {cov.branch_coverage:>8.0%} "
            f"{mut.score:>9.2f} {mut.killed:>4}/{mut.scored:<3}"
        )

    print("\nTiming")
    print("-" * 72)
    for name, _, mut, cov_s, mut_s in rows:
        per_mutant = mut_s / mut.total_generated if mut.total_generated else 0.0
        print(
            f"{name:<32} coverage {cov_s:>5.2f}s   mutation {mut_s:>5.2f}s "
            f"({per_mutant * 1000:.0f} ms per mutant)"
        )

    print(f"\nLeftover containers: {leftover}")

    hollow = rows[-1]
    print(
        "\nThe point: the hollow suite reaches "
        f"{hollow[1].statement_coverage:.0%} of the function by the industry "
        f"metric, and detects {hollow[2].score:.0%} of the planted bugs."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
