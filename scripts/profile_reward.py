"""Measure composite-reward latency (SRS FR-RW-08, NFR-PF-01, NFR-PF-02, NFR-PF-05).

    uv run python scripts/profile_reward.py --tasks 200 --json docs/evidence/reward_latency.json

Method:

* Tasks: a seeded selection of training-split (MBPP) tasks, the population the
  reward sees during optimisation (FR-RW-08 requires >= 100; NFR-PF-01 >= 200).
* Candidate: each task's own reference suite. It passes on the reference, so
  every computation goes through the full path - structural analysis, one
  container, the reference run under coverage, and every mutant. That is the
  slowest path a training completion can take, so it bounds the cost.
* Pass 1 runs with a cold mutant cache, pass 2 repeats the first ``--warm``
  tasks with the cache warm (FR-MU-07), so the cache's effect is measured
  rather than assumed.
* Mutant-set derivation is timed separately, cold and cached (NFR-PF-02).

The projection to 10,000 computations is arithmetic on the measured median
and p95, for a single sequential worker, and is labelled as a projection.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

from rlvr_testgen.data.loaders import read_parquet
from rlvr_testgen.eval.harness import select_tasks
from rlvr_testgen.metrics.mutation import MutantCache, MutationEngine
from rlvr_testgen.rewards.composite import CompositeReward
from rlvr_testgen.rewards.config import RewardConfig
from rlvr_testgen.sandbox.factory import backend_available, default_backend, make_executor

REPO = Path(__file__).resolve().parent.parent


def pct(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    index = min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))
    return ordered[index]


def describe(values: list[float]) -> dict[str, float]:
    return {
        "n": len(values),
        "mean": statistics.fmean(values) if values else 0.0,
        "median": statistics.median(values) if values else 0.0,
        "p95": pct(values, 0.95),
        "max": max(values) if values else 0.0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=int, default=200)
    parser.add_argument("--warm", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20261026)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args(argv)
    if not backend_available():
        print(f"sandbox backend {default_backend()!r} not available.", file=sys.stderr)
        return 1

    config = RewardConfig.default()
    tasks = select_tasks(read_parquet(REPO / "data/processed/mbpp.parquet"), args.tasks, args.seed)
    tasks = [t for t in tasks if t.reference_tests]

    # NFR-PF-02: derivation cold vs cached, independent of the sandbox.
    engine = MutationEngine(max_mutants=config.max_mutants, cache=MutantCache())
    cold, cached = [], []
    for task in tasks:
        started = time.perf_counter()
        engine.derive(task.reference_solution)
        cold.append(time.perf_counter() - started)
        started = time.perf_counter()
        engine.derive(task.reference_solution)
        cached.append(time.perf_counter() - started)

    rows: list[dict[str, float | int | str | None]] = []
    executor = make_executor()
    sandbox = executor.isolation_report()
    with tempfile.TemporaryDirectory() as cache_dir:
        executor.reap_orphans()
        executor.ensure_image()
        reward = CompositeReward(config, executor=executor, cache_dir=cache_dir)
        for phase, subset in (("cold", tasks), ("warm", tasks[: args.warm])):
            for index, task in enumerate(subset, start=1):
                started = time.perf_counter()
                result = reward.score(
                    task.reference_tests or "",
                    function_code=task.reference_solution,
                    function_name=task.function_name,
                    extract=False,
                )
                total = time.perf_counter() - started
                t = result.timings_s
                rows.append(
                    {
                        "phase": phase,
                        "task": task.id,
                        "total_s": total,
                        "static_s": t.get("static_s", 0.0),
                        "mutant_set_s": t.get("mutant_set_s", 0.0),
                        "container_s": t.get("container_s", 0.0),
                        "reference_run_s": t.get("reference_run_s", 0.0),
                        "mutants_run_s": t.get("mutants_run_s", 0.0),
                        "mutants": result.mutation.get("total_generated", 0),
                        "stage": result.short_circuit_stage,
                        "reward": result.reward,
                    }
                )
                if index % 25 == 0:
                    print(f"{phase} {index}/{len(subset)}", flush=True)
    executor.close()

    def column(phase: str, key: str) -> list[float]:
        return [float(r[key]) for r in rows if r["phase"] == phase and r[key] is not None]  # type: ignore[arg-type]

    summary = {
        phase: {
            key: describe(column(phase, key))
            for key in (
                "total_s",
                "static_s",
                "mutant_set_s",
                "container_s",
                "reference_run_s",
                "mutants_run_s",
            )
        }
        for phase in ("cold", "warm")
    }
    cold_total = summary["cold"]["total_s"]
    record = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "config_digest": config.digest,
        "config_name": config.name,
        "sandbox": sandbox,
        "tasks": len(tasks),
        "warm_tasks": min(args.warm, len(tasks)),
        "max_mutants": config.max_mutants,
        "mutants_per_task": describe([float(r["mutants"]) for r in rows if r["phase"] == "cold"]),  # type: ignore[arg-type]
        "full_path_rate": sum(1 for r in rows if r["phase"] == "cold" and r["stage"] is None)
        / max(1, len(tasks)),
        "derivation_s": {"uncached": describe(cold), "cached": describe(cached)},
        "summary": summary,
        "projection_10000_sequential_hours": {
            "method": "measured value x 10,000 / 3600, one sequential worker, full path every time",
            "at_median": cold_total["median"] * 10_000 / 3600,
            "at_mean": cold_total["mean"] * 10_000 / 3600,
            "at_p95": cold_total["p95"] * 10_000 / 3600,
        },
        "rows": rows,
    }
    print(json.dumps({k: v for k, v in record.items() if k != "rows"}, indent=2))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
