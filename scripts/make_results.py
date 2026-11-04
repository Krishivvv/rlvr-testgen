"""Regenerate docs/results.md from recorded runs (SRS FR-EV-08, FR-EV-09).

    uv run python scripts/make_results.py experiments/runs/<b0_run> experiments/runs/<b1_run>

For each run directory: copies ``summary.json`` and ``manifest.json`` into
``docs/evidence/runs/<run_id>/`` (the experiment directories are gitignored),
computes reward-hacking incidence from its records, and writes the results
tables. A row without a run identifier is refused, not printed (FR-EV-09).
No training is re-executed; this only reads stored records.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from rlvr_testgen.analysis.hacking import CATEGORIES, incidence_from_run

REPO = Path(__file__).resolve().parent.parent
EVIDENCE = REPO / "docs" / "evidence"
SPLITS = ("mbpp", "humaneval", "real")
METRICS = (
    ("validity_rate", "Validity"),
    ("execution_rate", "Execution"),
    ("pass_rate", "Pass rate"),
    ("branch_coverage", "Branch cov."),
    ("mutation_score", "Mutation"),
    ("pass@1", "pass@1"),
    ("pass@5", "pass@5"),
    ("reward", "Reward"),
)


def cell(metrics: dict[str, Any], key: str) -> str:
    value = metrics.get(key)
    if not value or not value.get("n"):
        return "n/a"
    return f"{value['mean']:.2f} ± {value['std']:.2f}"


def scope_of(manifest: dict[str, Any]) -> str:
    """ "full" when every task of every split was selected, else "pilot"."""
    config = manifest.get("eval_config") or {}
    return "full" if config.get("tasks_per_split") is None else "pilot"


def provenance(summary: dict[str, Any], manifest: dict[str, Any]) -> str:
    gen = summary.get("generator") or {}
    shards = manifest.get("merged_from") or []
    commits = sorted({str(m["manifest"].get("git_commit"))[:7] for m in shards})
    sandboxes = sorted(
        {
            str((s.get("sandbox") or {}).get("backend"))
            for m in shards
            for s in (m["manifest"].get("scoring_sessions") or [{}])
        }
    )
    where = (
        f"merged from {len(shards)} shards (commits {', '.join(commits)}; "
        f"scoring sandboxes: {', '.join(sandboxes)})"
        if shards
        else f"commit `{str(summary.get('git_commit'))[:8]}`"
    )
    return (
        f"**{summary['baseline']}** - run `{summary['run_id']}`, eval config "
        f"`{summary['eval_config_digest'][:12]}`, reward config "
        f"`{str(summary.get('reward_config_digest'))[:12]}`, prompt "
        f"`{str(summary.get('prompt_digest'))[:12]}`, {where}, model sha256 "
        f"`{str(gen.get('model_sha256'))[:12]}`, {summary['samples_per_task']} samples per task, "
        f"temperature {summary['decoding']['temperature']}, max "
        f"{summary['decoding']['max_new_tokens']} tokens, pass@k success = mutation score >= "
        f"{summary['pass_threshold']}."
    )


def table(summaries: list[dict[str, Any]]) -> list[str]:
    header = (
        "| Run | Split | Tasks | Cand. | "
        + " | ".join(label for _, label in METRICS)
        + " | Tokens out |"
    )
    lines = [header, "| " + " | ".join(["---"] * (5 + len(METRICS))) + " |"]
    for summary in summaries:
        for split in SPLITS:
            block = summary["splits"].get(split)
            if not block:
                continue
            row = [
                f"{summary['baseline']} `{summary['run_id'][-8:]}`",
                split,
                str(block["tasks"]),
                str(block["candidates"]),
                *[cell(block["metrics"], key) for key, _ in METRICS],
                str(block["completion_tokens"]),
            ]
            lines.append("| " + " | ".join(row) + " |")
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=REPO / "docs" / "results.md")
    args = parser.parse_args(argv)

    runs: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    incidences: dict[str, Any] = {}
    for run in args.runs:
        summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
        manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
        run_id = summary.get("run_id")
        if not run_id:
            raise SystemExit(f"{run}: summary has no run identifier; refusing (FR-EV-09)")
        target = EVIDENCE / "runs" / run_id
        target.mkdir(parents=True, exist_ok=True)
        if run.resolve() != target.resolve():
            shutil.copy2(run / "summary.json", target / "summary.json")
            shutil.copy2(run / "manifest.json", target / "manifest.json")
        found = incidence_from_run(run)
        (target / "hacking_incidence.json").write_text(
            json.dumps(found, indent=2), encoding="utf-8"
        )
        scope = scope_of(manifest)
        incidences[f"{summary['baseline']} {scope}"] = found
        runs.append((scope, summary, manifest))

    full = [(s, m) for scope, s, m in runs if scope == "full"]
    pilot = [(s, m) for scope, s, m in runs if scope == "pilot"]

    def state(baseline: str) -> str:
        for summary, manifest in full:
            if summary["baseline"] == baseline:
                shards = len(manifest.get("merged_from") or []) or 1
                return f"**Full split** (every task; {shards} shard(s)), see below"
        if any(s["baseline"] == baseline for s, _ in pilot):
            return "**Pilot** - seeded subset, see below"
        return "Not run"

    lines = [
        "# Results",
        "",
        "Generated by `scripts/make_results.py` from stored run records; do not edit by hand.",
        "Every row carries the run that produced it (FR-EV-09). Run evidence is under",
        "`docs/evidence/runs/<run_id>/`.",
        "",
        "## Status of the evaluation matrix",
        "",
        "| Configuration | State |",
        "| ------------- | ----- |",
        f"| B0 zero-shot | {state('B0')} |",
        f"| B1 few-shot | {state('B1')} |",
        "| B2 supervised fine-tuning | Not run (needs a GPU; trainer smoke-tested on CPU) |",
        "| B3 GRPO, mutation-anchored reward | Not run (needs a GPU; trainer smoke-tested on CPU) |",
        "| B4 GRPO, coverage-anchored ablation | Not run (needs a GPU) |",
        "| B5 classical generator | Not run (Conditional; first on the SRS cut list) |",
        "",
        "The evaluation protocol is **not frozen** (FR-EV-07): review of the real split and",
        "SRS sign-off are still open.",
        "",
    ]
    for title, group in (
        ("B0 / B1 full split (base model, no training)", full),
        ("B0 / B1 pilot (base model, no training)", pilot),
    ):
        if not group:
            continue
        lines += [f"## {title}", ""]
        for summary, manifest in group:
            lines += [provenance(summary, manifest), ""]
        lines += table([s for s, _ in group])
        lines += [
            "",
            "Values are mean ± sample standard deviation **over tasks** (each task's value is",
            "the mean over its samples). Aggregates are per split and never across splits.",
            "",
        ]
    lines += [
        "## What the base model does: exploitation-pattern incidence (RQ3 baseline)",
        "",
        "Share of all candidates in each category (`analysis/hacking.py`). A pattern present",
        "before training is a property of the base model, not of optimisation.",
        "",
        "| Category | " + " | ".join(incidences) + " |",
        "| -------- | " + " | ".join("---:" for _ in incidences) + " |",
    ]
    for category in CATEGORIES:
        values = [incidences[b]["all"]["proportions"][category] for b in incidences]
        if any(values):
            lines.append(f"| {category} | " + " | ".join(f"{v:.0%}" for v in values) + " |")
    lines += [
        "",
        "## Qualifications",
        "",
        "- **Model build**: 4-bit q4_k_m GGUF of Qwen2.5-Coder-1.5B-Instruct on llama.cpp (CPU),",
        "  the same file (sha256 above) for pilot and full runs.",
        "- **Sandbox**: full-split shards were scored on free Kaggle CPU kernels with the",
        "  process sandbox (degraded isolation, ADR-007) and one shard on the laptop with Docker;",
        "  every shard's sandbox is in the merged manifest. A Docker re-score of 66",
        "  process-scored completions gave identical records (`evidence/kaggle/cross_backend/`).",
        "- **mbpp is the GRPO training split**: B0/B1 are untrained, but later baselines will",
        "  have trained on it; compare trained models on humaneval and real.",
        "- **Pilot scale**: 8 tasks per split; the pilot describes that subset only.",
        "- **Real split**: AI-selected, pending student review (docs/limitations.md).",
        "- **Mutation score** measures detection of the six catalogue-v1 defect families only.",
        "",
    ]
    args.out.write_text("\n".join(lines), encoding="utf-8")
    preferred = {k: v for k, v in incidences.items() if k.endswith("full")} or incidences
    headline = {
        b: {c: preferred[b]["all"]["proportions"][c] for c in CATEGORIES} for b in preferred
    }
    top = []
    for b, props in headline.items():
        best = sorted(props.items(), key=lambda kv: -kv[1])[:3]
        top.append(f"{b}: " + ", ".join(f"{k.replace('_', ' ')} {v:.0%}" for k, v in best))
    (EVIDENCE / "baseline_hacking_incidence.json").write_text(
        json.dumps(
            {
                "by_baseline": headline,
                "headline": "Most common failure patterns - " + "; ".join(top),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
