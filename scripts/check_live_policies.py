"""How do the live policies behave on the laptop? A sanity check, not a research result.

    uv run python scripts/check_live_policies.py --tasks 6

Runs each policy the web page offers through the page's own pipeline, on a seeded random
sample of held-out tasks, one output per task. Needs the model server with its adapters,
and the sandbox. The sample is small, and the build differs from the evaluated one
(ADR-009), so these numbers must not be compared with docs/results_training.md.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from typing import Any

from rlvr_testgen.data.loaders import read_parquet
from rlvr_testgen.serving.pipeline import DemoSettings, PipelineError, run

OUTPUT = Path(__file__).resolve().parent.parent / "docs/evidence/webapp/live_policy_check.json"
PARTIAL = OUTPUT.with_suffix(".partial.jsonl")
SELECTION_SEED = 20261105


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=int, default=6, help="at most 12")
    args = parser.parse_args()

    settings = DemoSettings.load()
    root = OUTPUT.parent.parent.parent.parent / "data" / "processed"
    pool = sorted(read_parquet(root / "humaneval.parquet"), key=lambda task: task.id)
    tasks = random.Random(SELECTION_SEED).sample(pool, 12)[: args.tasks]
    wanted = {task.id for task in tasks}

    PARTIAL.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = (
        [json.loads(line) for line in PARTIAL.read_text(encoding="utf-8").splitlines()]
        if PARTIAL.is_file()
        else []
    )
    rows = [row for row in rows if row["task"] in wanted]
    done = {(row["policy"], row["task"]) for row in rows}
    for key in settings.policies:
        current = settings.for_policy(key)
        for task in tasks:
            if (key, task.id) in done:
                continue
            try:
                result = run(
                    task.function_code,
                    task.function_name,
                    settings=current,
                    progress=lambda *_: None,
                )
            except PipelineError as exc:
                print(f"{key} {task.id}: {exc}", file=sys.stderr)
                return 1
            reward = result["reward"]
            rows.append(
                {
                    "policy": key,
                    "task": task.id,
                    "reward": reward["reward"],
                    "stage": reward["short_circuit_stage"],
                    "mutation_score": reward["mutation"].get("score"),
                    "branch_coverage": reward["coverage"].get("branch_coverage"),
                    "finish_reason": result["generation"]["finish_reason"],
                    "completion_tokens": result["generation"]["completion_tokens"],
                }
            )
            with PARTIAL.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(rows[-1]) + "\n")
            print(f"{key:8} {task.id:16} reward {reward['reward']:.3f}", flush=True)

    summary = {}
    for key in settings.policies:
        mine = [row for row in rows if row["policy"] == key]
        passed = [row for row in mine if row["stage"] is None]
        summary[key] = {
            "tasks": len(mine),
            "mean_reward": mean(row["reward"] for row in mine),
            "mean_mutation_score": mean(row["mutation_score"] or 0.0 for row in mine),
            "suites_passing_on_correct": len(passed),
            "cut_off_by_token_limit": sum(row["finish_reason"] == "length" for row in mine),
        }
    OUTPUT.write_text(
        json.dumps(
            {
                "note": "Sanity check of the live demo. Not a research result (ADR-009).",
                "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "selection_seed": SELECTION_SEED,
                "summary": summary,
                "rows": rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    PARTIAL.unlink()
    for key, row in summary.items():
        print(
            f"{key:8} reward {row['mean_reward']:.3f}  mutation {row['mean_mutation_score']:.3f}  "
            f"pass on correct {row['suites_passing_on_correct']}/{row['tasks']}  "
            f"token limit {row['cut_off_by_token_limit']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
