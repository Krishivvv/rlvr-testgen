"""Build the quality-filtered supervised dataset for B2 (SRS M11, FR-SF-02).

    uv run python scripts/build_sft_dataset.py --smoke          # 20 tasks
    uv run python scripts/build_sft_dataset.py                  # every MBPP training task

Each MBPP training task's reference suite is scored with the composite reward.
Only suites at or above ``min_reward`` become (prompt -> tests) pairs, because
the quality ceiling of the dataset becomes the ceiling of the model trained on
it: reference suites were written to demonstrate a solution, not to detect
defects. Output: data/sft/sft_dataset.jsonl (gitignored) and a statistics file.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import yaml

from rlvr_testgen.data.loaders import read_parquet
from rlvr_testgen.eval.batch import ScoringPool
from rlvr_testgen.eval.prompts import PromptTemplate
from rlvr_testgen.rewards.composite import CompositeReward
from rlvr_testgen.rewards.config import RewardConfig

REPO = Path(__file__).resolve().parent.parent


def histogram(scores: list[float]) -> dict[str, int]:
    bins = {f"{b / 10:.1f}-{(b + 1) / 10:.1f}": 0 for b in range(10)}
    for score in scores:
        index = min(9, int(score * 10))
        bins[f"{index / 10:.1f}-{(index + 1) / 10:.1f}"] += 1
    return bins


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO / "configs/training/sft_b2.yaml")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=1, help="parallel scoring processes")
    parser.add_argument("--out", type=Path, default=REPO / "data/sft/sft_dataset.jsonl")
    parser.add_argument("--stats", type=Path, default=REPO / "docs/evidence/sft_dataset_stats.json")
    args = parser.parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))["sft"]
    prompt = PromptTemplate.from_yaml(REPO / cfg["prompt"])
    reward_config = RewardConfig.from_yaml(REPO / cfg["reward"])
    tasks = [t for t in read_parquet(REPO / "data/processed/mbpp.parquet") if t.reference_tests]
    if args.smoke:
        tasks = tasks[: int(cfg["smoke"]["examples"])]

    scores: list[float] = []
    kept = 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    jobs = [(t.reference_tests or "", t.reference_solution, t.function_name, False) for t in tasks]
    if args.workers > 1:
        with ScoringPool(str(REPO / cfg["reward"]), args.workers) as pool:
            results = pool.score(jobs)
    else:
        with CompositeReward(reward_config) as reward:
            results = [
                reward.score(text, function_code=code, function_name=name, extract=False)
                for text, code, name, _ in jobs
            ]
    with args.out.open("w", encoding="utf-8") as sink:
        for task, result in zip(tasks, results, strict=True):
            tests = task.reference_tests or ""
            scores.append(result.reward)
            if result.reward >= float(cfg["min_reward"]) and not result.measurement_failed:
                kept += 1
                messages = prompt.messages(task)
                messages.append(
                    {"role": "assistant", "content": f"```python\n{tests.strip()}\n```"}
                )
                record = {"id": task.id, "messages": messages, "reward": result.reward}
                sink.write(json.dumps(record) + "\n")

    stats = {
        "tasks_scored": len(scores),
        "kept": kept,
        "min_reward": cfg["min_reward"],
        "reward_config_digest": reward_config.digest,
        "smoke": args.smoke,
        "reward_mean": statistics.fmean(scores) if scores else 0.0,
        "reward_median": statistics.median(scores) if scores else 0.0,
        "histogram": histogram(scores),
    }
    args.stats.parent.mkdir(parents=True, exist_ok=True)
    args.stats.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
