"""Compare B0-B4 on the held-out splits (FR-EV-03 to FR-EV-06, RQ1-RQ3).

    uv run python scripts/make_training_results.py \\
        --run B0=DIR --run B1=DIR --run B2=DIR \\
        --run B3=DIR --run B3=DIR --run B3=DIR \\
        --run B4=DIR --run B4=DIR --run B4=DIR \\
        --training B3=train_result.json ... --training B4=...

Each DIR is an evaluation run directory (manifest, records, summary). A
configuration with several runs is several seeds: every seed is reported and
the summary is the mean with the standard deviation across seeds, never the
best run (FR-EV-05, FR-EV-06). Tokens are reported with every comparison
(FR-EV-04). No training is re-run; this only reads stored records.

The B3-vs-B4 comparison (RQ1, FR-EV-03) is also given as a paired bootstrap
over tasks: seeds are averaged per task, tasks are resampled, and the 95%
interval of the mean difference is reported per split.

Writes docs/results_training.md and docs/evidence/training_comparison.json.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from rlvr_testgen.analysis.hacking import CATEGORIES, incidence_from_run
from rlvr_testgen.eval.harness import _load_records, candidate_metrics

REPO = Path(__file__).resolve().parent.parent
EVIDENCE = REPO / "docs" / "evidence"
SPLITS = ("humaneval", "real")
METRICS = (
    ("mutation_score", "Mutation"),
    ("pass@1", "pass@1"),
    ("pass@5", "pass@5"),
    ("branch_coverage", "Branch cov."),
    ("pass_rate", "Pass rate"),
    ("validity_rate", "Validity"),
    ("reward", "Reward"),
)
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20261104


def per_task_scores(run: Path, metric: str) -> dict[str, dict[str, float]]:
    """split -> task -> mean of ``metric`` over the task's samples."""
    grouped: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for record in _load_records(run / "records.jsonl"):
        grouped[record["split"]][record["task_id"]].append(
            float(candidate_metrics(record["reward"])[metric])
        )
    return {
        split: {task: statistics.fmean(values) for task, values in tasks.items()}
        for split, tasks in grouped.items()
    }


def mean_over_seeds(runs: Sequence[Path], metric: str) -> dict[str, dict[str, float]]:
    """Per task, the mean across seeds. Only tasks present in every seed."""
    per_seed = [per_task_scores(run, metric) for run in runs]
    out: dict[str, dict[str, float]] = {}
    for split in per_seed[0]:
        tasks = set.intersection(*(set(seed.get(split, {})) for seed in per_seed))
        out[split] = {t: statistics.fmean(seed[split][t] for seed in per_seed) for t in tasks}
    return out


def paired_bootstrap(
    a: Mapping[str, float],
    b: Mapping[str, float],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, float]:
    """Mean of (a - b) over shared tasks, with a percentile 95% interval."""
    tasks = sorted(set(a) & set(b))
    if not tasks:
        raise ValueError("no shared tasks")
    differences = [a[t] - b[t] for t in tasks]
    rng = random.Random(seed)
    means = sorted(
        statistics.fmean(rng.choices(differences, k=len(differences))) for _ in range(resamples)
    )
    return {
        "tasks": len(tasks),
        "mean_difference": statistics.fmean(differences),
        "ci95_low": means[int(0.025 * resamples)],
        "ci95_high": means[int(0.975 * resamples) - 1],
    }


def across_seeds(values: Sequence[float]) -> dict[str, float | int]:
    return {
        "mean": statistics.fmean(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "seeds": len(values),
    }


def rolling(values: Sequence[float], window: int) -> list[float]:
    out = []
    for i in range(len(values)):
        chunk = values[max(0, i - window + 1) : i + 1]
        out.append(statistics.fmean(chunk))
    return out


def fmt(value: float) -> str:
    return f"{value:.3f}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", default=[], help="CONFIG=DIR (repeat per seed)")
    parser.add_argument("--training", action="append", default=[], help="CONFIG=train_result.json")
    parser.add_argument("--out", type=Path, default=REPO / "docs" / "results_training.md")
    args = parser.parse_args(argv)

    runs: dict[str, list[Path]] = defaultdict(list)
    for item in args.run:
        name, _, path = item.partition("=")
        runs[name].append(Path(path))
    trainings: dict[str, list[Path]] = defaultdict(list)
    for item in args.training:
        name, _, path = item.partition("=")
        trainings[name].append(Path(path))

    table: dict[str, Any] = {}
    incidence: dict[str, Any] = {}
    run_ids: dict[str, list[str]] = {}
    for config, directories in runs.items():
        summaries = [json.loads((d / "summary.json").read_text("utf-8")) for d in directories]
        run_ids[config] = [s["run_id"] for s in summaries]
        for directory, summary in zip(directories, summaries, strict=True):
            target = EVIDENCE / "runs" / summary["run_id"]
            target.mkdir(parents=True, exist_ok=True)
            shutil.copy2(directory / "summary.json", target / "summary.json")
            shutil.copy2(directory / "manifest.json", target / "manifest.json")
        table[config] = {}
        for split in SPLITS:
            blocks = [s["splits"][split] for s in summaries]
            metrics = {
                key: {
                    "per_seed": [b["metrics"][key]["mean"] for b in blocks],
                    **across_seeds([b["metrics"][key]["mean"] for b in blocks]),
                }
                for key, _ in METRICS
            }
            table[config][split] = {
                "tasks": blocks[0]["tasks"],
                "candidates": blocks[0]["candidates"],
                "completion_tokens": statistics.fmean(b["completion_tokens"] for b in blocks),
                "measurement_failed": sum(b["measurement_failed"] for b in blocks),
                "metrics": metrics,
            }
        found = [incidence_from_run(d)["all"]["proportions"] for d in directories]
        incidence[config] = {c: statistics.fmean(f[c] for f in found) for c in CATEGORIES}

    comparisons: dict[str, Any] = {}
    pairs = [
        ("B3", "B4"),
        ("B3", "B2"),
        ("B4", "B2"),
        ("B2", "B0"),
        ("B2", "B1"),
        ("B1", "B0"),
        ("B3+", "B4+"),
        ("B3+", "B2"),
        ("B4+", "B2"),
    ]
    for a, b in pairs:
        if a not in runs or b not in runs:
            continue
        for metric in ("mutation_score", "branch_coverage"):
            left, right = mean_over_seeds(runs[a], metric), mean_over_seeds(runs[b], metric)
            comparisons.setdefault(f"{a} - {b}", {})[metric] = {
                split: paired_bootstrap(left[split], right[split]) for split in SPLITS
            }

    curves: dict[str, Any] = {}
    for config, paths in trainings.items():
        seeds = []
        for path in paths:
            result = json.loads(path.read_text("utf-8"))
            steps = [r for r in result["log_history"] if "loss" in r]
            seeds.append(
                {
                    "steps": [int(r["step"]) for r in steps],
                    "reward": [float(r.get("reward", 0.0)) for r in steps],
                    "kl": [float(r.get("kl", 0.0)) for r in steps],
                    "mutation": [float(b["mutation_mean"]) for b in result["reward_batches"]],
                    "measurement_failures": result["measurement_failures"],
                    "final_step": result["global_step"],
                }
            )
        curves[config] = seeds

    payload = {
        "runs": run_ids,
        "table": table,
        "comparisons": comparisons,
        "incidence": incidence,
        "curves": curves,
    }
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    (EVIDENCE / "training_comparison.json").write_text(
        json.dumps(payload, indent=1), encoding="utf-8"
    )

    lines = [
        "# Results: B0 to B4 on the held-out splits",
        "",
        "Generated by `scripts/make_training_results.py` from stored run records; do not edit by",
        "hand. All configurations here are the 1.5B model at fp16 on a free Kaggle T4, so they are",
        "compared on one model build. B3 and B4 are warm-started from B2 and differ only in the",
        "reward file (FR-EV-03). B3+ and B4+ are the same experiment at a 10x learning rate (5e-5),",
        "a post-hoc change made because at 5e-6 the policy barely moved (KL about 8e-5). Each cell is",
        "the mean over tasks; with several seeds, the mean across seeds ± their standard deviation,",
        "with every seed listed below (FR-EV-05, FR-EV-06).",
        "",
    ]
    for split in SPLITS:
        lines += [f"## {split}", ""]
        header = " | ".join(label for _, label in METRICS)
        lines += [
            f"| Config | Seeds | Tasks | {header} | Tokens out |",
            "| " + " | ".join(["---"] * (len(METRICS) + 4)) + " |",
        ]
        for config in sorted(table):
            block = table[config][split]
            cells = [
                f"{block['metrics'][key]['mean']:.3f} ± {block['metrics'][key]['std']:.3f}"
                if block["metrics"][key]["seeds"] > 1
                else fmt(block["metrics"][key]["mean"])
                for key, _ in METRICS
            ]
            seeds = block["metrics"]["reward"]["seeds"]
            lines.append(
                f"| {config} | {seeds} | {block['tasks']} | "
                + " | ".join(cells)
                + f" | {block['completion_tokens']:.0f} |"
            )
        lines.append("")
    lines += ["## Per-seed mutation score", ""]
    lines += ["| Config | Split | Per seed |", "| --- | --- | --- |"]
    for config in sorted(table):
        for split in SPLITS:
            values = table[config][split]["metrics"]["mutation_score"]["per_seed"]
            lines.append(f"| {config} | {split} | " + ", ".join(fmt(v) for v in values) + " |")
    lines += ["", "## Paired differences (bootstrap over tasks, 95% interval)", ""]
    lines += ["| Comparison | Metric | Split | Tasks | Mean difference | 95% interval |"]
    lines += ["| --- | --- | --- | ---: | ---: | --- |"]
    for name, metrics in comparisons.items():
        for metric, splits in metrics.items():
            for split, r in splits.items():
                lines.append(
                    f"| {name} | {metric} | {split} | {r['tasks']} | {r['mean_difference']:+.3f} | "
                    f"[{r['ci95_low']:+.3f}, {r['ci95_high']:+.3f}] |"
                )
    lines += ["", "## Exploitation-pattern incidence (RQ3)", ""]
    configs = sorted(incidence)
    lines += ["| Category | " + " | ".join(configs) + " |"]
    lines += ["| --- | " + " | ".join("---:" for _ in configs) + " |"]
    for category in CATEGORIES:
        if any(incidence[c][category] for c in configs):
            cells = [f"{incidence[c][category]:.0%}" for c in configs]
            lines.append(f"| {category} | " + " | ".join(cells) + " |")
    lines += ["", "## Runs", ""]
    for config in sorted(run_ids):
        lines.append(f"- **{config}**: " + ", ".join(f"`{r}`" for r in run_ids[config]))
    lines += [
        "",
        "## Qualifications",
        "",
        "- **Sandbox:** scored by the process sandbox on Kaggle (degraded isolation, ADR-007).",
        "- **mbpp is excluded here** because it is the training split.",
        "- **Real split:** AI-selected, pending student review (docs/limitations.md).",
        "- **Mutation score** measures detection of the six catalogue-v1 defect families only.",
        "- **Reward weights are provisional** and were not tuned against these results.",
        "",
    ]
    args.out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
