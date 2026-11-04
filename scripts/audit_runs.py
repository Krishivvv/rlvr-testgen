"""Recheck every recorded run from its raw records and write the run ledger.

    uv run python scripts/audit_runs.py DIR [DIR ...] [--training FILE ...]

For each evaluation run directory (nothing is re-run, nothing is modified):

* every planned task and sample is present, exactly once (FR-EV-10);
* the stored summary equals one recomputed from the records (FR-EV-08);
* every reward equals its own terms: the weighted components minus the weighted
  penalties, clamped to [0, 1] (FR-RW-05);
* measurement failures are counted, and the run's identity is recorded: config
  digests, model file or adapter hashes, sandbox and commit (FR-EV-09).

Training results are checked for final step, measurement failures and final KL.
Writes docs/evidence/run_audit.json. Exits non-zero if any check fails.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from rlvr_testgen.data.loaders import read_parquet
from rlvr_testgen.eval.harness import EvalConfig, _load_records, select_tasks, summarise

REPO = Path(__file__).resolve().parent.parent
PROCESSED = REPO / "data" / "processed"
TOLERANCE = 1e-9


def planned_tasks(manifest: dict[str, Any], config: EvalConfig) -> set[tuple[str, str]]:
    exclude = frozenset(manifest.get("exemplars") or [])
    planned: list[tuple[str, str]] = []
    for split in config.splits:
        pool = read_parquet(PROCESSED / f"{split}.parquet")
        chosen = select_tasks(pool, config.tasks_per_split, config.selection_seed, exclude)
        planned += [(split, task.id) for task in chosen]
    shard = manifest.get("shard")
    if shard:
        planned = planned[shard[0] :: shard[1]]
    return set(planned)


def reward_is_consistent(reward: dict[str, Any]) -> bool:
    """A record's total must follow from its own stored terms."""
    if not reward.get("components"):
        return True
    gain = sum(float(c["weighted"]) for c in reward["components"])
    loss = sum(float(p["weighted"]) for p in reward.get("penalties") or [])
    return abs(max(0.0, min(1.0, gain - loss)) - float(reward["reward"])) < 1e-6


def same_numbers(a: Any, b: Any) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same_numbers(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same_numbers(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, int | float) and isinstance(b, int | float):
        return abs(float(a) - float(b)) < TOLERANCE
    return bool(a == b)


def audit_eval(run: Path) -> dict[str, Any]:
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    summary_path = run / "summary.json"
    records = _load_records(run / "records.jsonl")
    config = EvalConfig.from_dict(manifest["eval_config"])

    keys = [(r["split"], r["task_id"], r["sample"]) for r in records]
    duplicates = len(keys) - len(set(keys))
    planned = planned_tasks(manifest, config) if not manifest.get("merged_from") else None
    if manifest.get("merged_from"):
        exemplar_free = dict(manifest)
        exemplar_free["shard"] = None
        planned = planned_tasks(exemplar_free, config)
    seen = Counter((r["split"], r["task_id"]) for r in records)
    missing_tasks = sorted(set(planned) - set(seen))
    extra_tasks = sorted(set(seen) - set(planned))
    wrong_sample_count = [k for k, n in seen.items() if n != config.samples_per_task]

    summary_matches: bool | None = None
    if summary_path.is_file():
        stored = json.loads(summary_path.read_text(encoding="utf-8"))
        again = summarise(records, config, manifest)
        summary_matches = same_numbers(stored["splits"], again["splits"])

    inconsistent = sum(not reward_is_consistent(r["reward"]) for r in records)
    failures = sum(bool(r["reward"].get("measurement_failed")) for r in records)
    generator = manifest.get("generator") or {}
    sessions = [
        s
        for m in [manifest, *[x["manifest"] for x in manifest.get("merged_from") or []]]
        for s in m.get("scoring_sessions") or []
    ]
    sandboxes = sorted({str((s.get("sandbox") or {}).get("backend")) for s in sessions}) or [
        str((manifest.get("sandbox") or {}).get("backend"))
    ]
    pythons = sorted({str((s.get("sandbox") or {}).get("python")) for s in sessions})
    recorded = Counter(str(r["reward"].get("sandbox_backend", "not recorded")) for r in records)
    checks = {
        "complete": not missing_tasks and not extra_tasks and not wrong_sample_count,
        "no_duplicates": duplicates == 0,
        "summary_matches_records": summary_matches is not False,
        "rewards_consistent": inconsistent == 0,
    }
    return {
        "run": run.name,
        "kind": "evaluation",
        "baseline": config.baseline,
        "shard": manifest.get("shard"),
        "tasks": len(seen),
        "records": len(records),
        "expected_records": len(planned) * config.samples_per_task,
        "splits": dict(Counter(r["split"] for r in records)),
        "missing_tasks": len(missing_tasks),
        "extra_tasks": len(extra_tasks),
        "duplicates": duplicates,
        "summary_matches": summary_matches,
        "inconsistent_rewards": inconsistent,
        "measurement_failures": failures,
        "reward_digest": str(manifest.get("reward_config_digest"))[:12],
        "eval_digest": str(manifest.get("eval_config_digest"))[:12],
        "prompt_digest": str(manifest.get("prompt_digest"))[:12],
        "generator": generator.get("backend"),
        "model": generator.get("model") or generator.get("model_path"),
        "model_sha256": str(generator.get("model_sha256"))[:12],
        "dtype": generator.get("dtype"),
        "adapters": [Path(a).parent.name for a in generator.get("adapters") or []],
        "adapters_sha256": [str(a)[:12] for a in generator.get("adapters_sha256") or []],
        "sandboxes": sandboxes,
        "sandbox_python": pythons,
        "sandbox_recorded_on_records": dict(recorded),
        "commit": str(manifest.get("git_commit"))[:7],
        "merged_from": [x["directory"] for x in manifest.get("merged_from") or []],
        "checks": checks,
        "passed": all(checks.values()),
    }


def audit_training(path: Path) -> dict[str, Any]:
    result = json.loads(path.read_text(encoding="utf-8"))
    steps = [row for row in result["log_history"] if "loss" in row]
    tail = steps[-100:]
    batches = result.get("reward_batches") or []
    checks = {
        "has_steps": bool(steps),
        "no_measurement_failures": result.get("measurement_failures", 0) == 0,
        "one_batch_per_step": not batches or len(batches) == len(steps),
    }
    return {
        "run": path.parent.name,
        "kind": "training",
        "final_step": result["global_step"],
        "rewards_scored": result.get("rewards_scored"),
        "measurement_failures": result.get("measurement_failures"),
        "reward_first_100": statistics.fmean(float(r.get("reward", 0.0)) for r in steps[:100]),
        "reward_last_100": statistics.fmean(float(r.get("reward", 0.0)) for r in tail),
        "kl_last_100": statistics.fmean(float(r.get("kl", 0.0)) for r in tail),
        "mutation_first_100": statistics.fmean(b["mutation_mean"] for b in batches[:100])
        if batches
        else None,
        "mutation_last_100": statistics.fmean(b["mutation_mean"] for b in batches[-100:])
        if batches
        else None,
        "sandbox": (result.get("sandbox") or {}).get("backend"),
        "checks": checks,
        "passed": all(checks.values()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*", type=Path)
    parser.add_argument("--training", nargs="*", type=Path, default=[])
    parser.add_argument("--json", type=Path, default=REPO / "docs/evidence/run_audit.json")
    args = parser.parse_args(argv)
    rows = [audit_eval(run) for run in args.runs] + [audit_training(p) for p in args.training]
    args.json.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    for row in rows:
        mark = "PASS" if row["passed"] else "FAIL"
        if row["kind"] == "evaluation":
            print(
                f"{mark} {row['run'][:48]:48s} {row['records']:5d}/{row['expected_records']:5d} "
                f"dup {row['duplicates']} sumOK {row['summary_matches']} "
                f"badR {row['inconsistent_rewards']} mf {row['measurement_failures']} "
                f"{','.join(row['sandboxes'])}"
            )
        else:
            print(
                f"{mark} {row['run'][:48]:48s} step {row['final_step']} mf "
                f"{row['measurement_failures']} reward {row['reward_first_100']:.3f}->"
                f"{row['reward_last_100']:.3f} kl {row['kl_last_100']:.1e}"
            )
    failed = [r["run"] for r in rows if not r["passed"]]
    print(f"{len(rows) - len(failed)} of {len(rows)} passed; failed: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
