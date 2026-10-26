"""Demonstrate the gap between coverage and mutation score.

This is the motivating experiment for the whole project: a test suite that
asserts nothing reaches most of a function, so coverage rates it highly, while
mutation score rates it at zero.

    uv run python scripts/demo_coverage_gap.py
    uv run python scripts/demo_coverage_gap.py --catalogue 0     # pre-reconciliation operators
    uv run python scripts/demo_coverage_gap.py --json out.json   # machine-readable record

Also reports wall-clock timing, because mutation scoring sits inside the reward
loop and its latency decides whether training is feasible at all.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalogue", default="1", help="mutation catalogue version (1 or 0)")
    parser.add_argument("--json", type=Path, help="write the full record to this path")
    args = parser.parse_args(argv)

    if not daemon_available():
        print("Docker daemon not reachable.", file=sys.stderr)
        return 1

    engine = MutationEngine(catalogue_version=args.catalogue)
    print(f"Mutation catalogue version {args.catalogue}")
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

    print("\nSurviving mutants")
    print("-" * 72)
    for name, _, mut, _, _ in rows:
        survivors = ", ".join(f"{m.id} (line {m.line})" for m in mut.surviving) or "none"
        print(f"{name:<32} {survivors}")

    print(f"\nLeftover containers: {leftover}")

    if args.json:
        record = {
            "catalogue_version": args.catalogue,
            "function": FUNCTION,
            "mutants": [
                {"id": m.id, "operator": m.operator, "line": m.line, "source": m.source}
                for m in mutants
            ],
            "suites": [
                {
                    "name": name,
                    "code": code,
                    "statement_coverage": cov.statement_coverage,
                    "branch_coverage": cov.branch_coverage,
                    "covered_branches": cov.covered_branches,
                    "total_branches": cov.total_branches,
                    "covered_statements": cov.covered_statements,
                    "total_statements": cov.total_statements,
                    "mutation": mut.to_dict(),
                    "coverage_seconds": cov_s,
                    "mutation_seconds": mut_s,
                }
                for (name, cov, mut, cov_s, mut_s), (_, code) in zip(rows, SUITES, strict=True)
            ],
            "leftover_containers": leftover,
        }
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(record, indent=2), encoding="utf-8")

    hollow = rows[-1]
    print(
        "\nThe point: the hollow suite reaches "
        f"{hollow[1].statement_coverage:.0%} of the function by the industry "
        f"metric, and detects {hollow[2].score:.0%} of the planted bugs."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
