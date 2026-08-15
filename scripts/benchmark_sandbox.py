"""Measure sandbox invocation latency.

The number that matters is steady-state warm latency. GRPO performs roughly
10,000 reward computations per training run, and each one needs at least one
sandbox invocation, so this figure sets an upper bound on how much training is
feasible on free-tier compute. Day 8 profiles the full reward; this isolates
the container overhead underneath it.

    uv run python scripts/benchmark_sandbox.py -n 30

Prints a report; --out writes it to a file. Note that
docs/sandbox_performance.md is hand-maintained and carries analysis this script
does not produce, so do not point --out at it.
"""

from __future__ import annotations

import argparse
import platform
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from rlvr_testgen.sandbox.executor import (
    LABEL_KEY,
    SandboxExecutor,
    daemon_available,
    pytest_command,
)
from rlvr_testgen.sandbox.result import Status

# Deliberately trivial: this measures container overhead, not test execution.
TRIVIAL_SUITE = {"test_bench.py": "def test_ok():\n    assert True\n"}

# GRPO rollouts per training run, used for the projection.
PROJECTED_CALLS = 10_000


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = min(int(fraction * len(ordered)), len(ordered) - 1)
    return ordered[index]


def _render(
    *,
    built: bool,
    build_s: float,
    first_s: float,
    steady: list[float],
    orphans: int,
) -> str:
    mean_s = statistics.fmean(steady)
    median_s = statistics.median(steady)
    p95_s = _percentile(steady, 0.95)
    projected_h = mean_s * PROJECTED_CALLS / 3600

    return "\n".join(
        [
            "# Sandbox performance",
            "",
            f"Measured {datetime.now(UTC).isoformat(timespec='seconds')} "
            f"on {platform.system()} {platform.release()}, Python {platform.python_version()}.",
            "",
            "| Path | Latency |",
            "| ---- | ------- |",
            f"| Image build (cold, one-time) | {build_s:.1f} s "
            f"{'(built now)' if built else '(cached, not rebuilt)'} |",
            f"| First invocation after build | {first_s * 1000:.0f} ms |",
            f"| Warm mean (n={len(steady)}) | {mean_s * 1000:.0f} ms |",
            f"| Warm median | {median_s * 1000:.0f} ms |",
            f"| Warm p95 | {p95_s * 1000:.0f} ms |",
            "",
            f"Orphaned containers after the run: **{orphans}**",
            "",
            "## Projection",
            "",
            f"At the warm mean, {PROJECTED_CALLS:,} sequential invocations take "
            f"**{projected_h:.1f} hours** of pure container overhead.",
            "",
            "This is the floor, not the estimate: it excludes the test execution",
            "itself and excludes mutation scoring, which multiplies invocations by",
            "the mutant count unless they are batched into a single call. That",
            "batching is why `execute()` takes a file set rather than one file.",
            "",
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark sandbox invocation latency.")
    parser.add_argument("-n", "--iterations", type=int, default=20)
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="force an image rebuild so the cold path is timed rather than skipped",
    )
    parser.add_argument("--out", type=Path, default=None, help="write the report to this path")
    args = parser.parse_args()

    if not daemon_available():
        print("Docker daemon not reachable.", file=sys.stderr)
        return 1

    with SandboxExecutor() as executor:
        executor.reap_orphans()

        build_started = time.perf_counter()
        built = executor.ensure_image(force_rebuild=args.rebuild)
        build_s = time.perf_counter() - build_started

        samples: list[float] = []
        for index in range(args.iterations):
            started = time.perf_counter()
            result = executor.execute(TRIVIAL_SUITE, pytest_command(), timeout=30)
            samples.append(time.perf_counter() - started)
            if result.status is not Status.SUCCESS:
                print(
                    f"iteration {index} returned {result.status.value}: {result.detail}",
                    file=sys.stderr,
                )
                return 1

        orphans = len(executor.client.containers.list(all=True, filters={"label": LABEL_KEY}))

    # The first invocation pays one-off costs the steady state does not.
    first_s, steady = samples[0], (samples[1:] or samples)
    report = _render(built=built, build_s=build_s, first_s=first_s, steady=steady, orphans=orphans)

    print(report)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report, encoding="utf-8")
        print(f"written to {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
