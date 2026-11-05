"""Write docs/RUN_LEDGER.md: every run of the project, including the failed attempts.

    uv run python scripts/make_run_ledger.py

The recheck table comes from docs/evidence/run_audit.json (scripts/audit_runs.py).
The attempts below record what happened to each try, including those that failed
or were stopped, because a ledger of only the successes would hide how the results
were reached.
"""

from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
EVIDENCE = REPO / "docs" / "evidence"

# (where, run, outcome, what it showed or why it failed)
ATTEMPTS = [
    ("Stage I, laptop", None, None, None),
    (
        "Laptop, Docker",
        "B0 and B1 pilots (8 tasks per split, 5 samples)",
        "Done",
        "First baseline numbers, 26-27 Oct.",
    ),
    (
        "Laptop, Docker",
        "Adversarial reward audit (15 attacks)",
        "Done",
        "11 mitigated or baseline; 4 still partly or fully effective, and reported.",
    ),
    (
        "Laptop, Docker",
        "Reward latency (200 tasks)",
        "Done",
        "Median 3.87 s; misses the 2 s target on this laptop.",
    ),
    ("Process sandbox", None, None, None),
    (
        "Linux container",
        "Sandbox suites as root, default capabilities",
        "Done",
        "210 passed, 2 skipped (network namespace refused, recorded).",
    ),
    (
        "Linux container",
        "Same, with CAP_SYS_ADMIN",
        "Done",
        "211 passed, 1 skipped; network isolation enforced.",
    ),
    (
        "Kaggle CPU",
        "rlvr-sandbox-check, first version",
        "Done",
        "214 passed, 3 skipped, but median reward 9.23 s: the host Python's size.",
    ),
    (
        "Kaggle CPU",
        "rlvr-sandbox-check, clean venv",
        "Done",
        "230 passed, 3 skipped; median reward 0.92 s.",
    ),
    ("Getting Kaggle working", None, None, None),
    (
        "Kaggle GPU",
        "rlvr-baselines-smoke (27 Oct and 4 Nov)",
        "Refused",
        "0 GPUs: the account was not phone-verified. Refused to generate on CPU, as designed.",
    ),
    (
        "Kaggle GPU",
        "rlvr-diag",
        "Deleted",
        "Confirmed no GPU and no internet. Its log printed short-lived session tokens, so the kernel and local copy were deleted.",
    ),
    (
        "Kaggle CPU",
        "rlvr-cpu-smoke, first version",
        "Failed",
        "Kaggle unpacks archives and flattened llama.cpp's library symlinks. Fixed.",
    ),
    (
        "Kaggle CPU",
        "rlvr-cpu-smoke, second version",
        "Done",
        "End-to-end llama.cpp plus scoring; 6 of 6 records identical under Docker.",
    ),
    ("Full-split baselines, CPU", None, None, None),
    (
        "Kaggle CPU x8, laptop x1",
        "B0 (4 shards), B1 (5 shards)",
        "Done",
        "11,715 completions, 0 measurement failures. Early shards used the host interpreter because Kaggle's Python lacks ensurepip; later ones the venv. Each manifest records which.",
    ),
    ("Laptop, Docker", "Re-score of 60 B1 records", "Done", "60 of 60 identical to Kaggle."),
    ("Training machinery", None, None, None),
    (
        "Laptop CPU",
        "GRPO smoke, 0.5B model",
        "Done",
        "First execution of train(); resume verified in a fresh process.",
    ),
    (
        "Laptop CPU",
        "SFT smoke, 0.5B model",
        "Done",
        "First execution of train_sft(); adapters saved.",
    ),
    (
        "Laptop CPU",
        "GRPO warm-started from SFT, 0.5B model",
        "Done",
        "The B2-to-B3 chain works; resume verified.",
    ),
    (
        "Laptop CPU",
        "One-step pilot config check",
        "Abandoned",
        "Stalled past 78 minutes and exited without a result. Likely causes: an unguarded test script under spawn, and RAM. Not investigated further; Kaggle ran the real path instead.",
    ),
    (
        "Kaggle CPU",
        "0.5B pilot B3 and B4, seeds 1 and 2, first version",
        "Failed",
        "PEFT refuses to build LoRA layers next to the image's torchao 0.10. Fixed by uninstalling it.",
    ),
    (
        "Kaggle CPU",
        "0.5B pilot B3 and B4, seeds 1 and 2, second version",
        "See note",
        "Started before GPU access existed. Superseded by the real runs; not used for any reported result.",
    ),
    ("Real runs, GPU (1.5B model, T4)", None, None, None),
    (
        "Kaggle GPU",
        "rlvr-grpo-smoke, first version",
        "Failed",
        "Crashed: is_bf16_supported() counts emulation, and bf16 fails on a T4. Fixed: fp16.",
    ),
    (
        "Kaggle GPU",
        "rlvr-grpo-smoke, second version",
        "Done",
        "Resume verified on the real model; about 20 s per step.",
    ),
    ("Kaggle GPU", "rlvr-sft-b2, first version", "Failed", "The same bf16 bug."),
    (
        "Kaggle GPU",
        "rlvr-sft-b2, second version",
        "Done",
        "B2: 892 of 962 suites kept, 112 steps, loss 0.74 to 0.45.",
    ),
    (
        "Kaggle GPU",
        "rlvr-eval-b0b1-gpu, first attempt",
        "Deleted",
        "Inference ran on emulated bf16, which would not match the other runs. Deleted and rerun at fp16.",
    ),
    ("Kaggle GPU", "rlvr-eval-b0b1-gpu, rerun", "Done", "B0 and B1 on the common build."),
    ("Kaggle GPU", "rlvr-eval-b2-gpu", "Done", "B2 on held-out splits."),
    (
        "Kaggle GPU",
        "rlvr-b3b4-seed1, first attempt",
        "Deleted",
        "Restarted within minutes to add live logging.",
    ),
    (
        "Kaggle GPU",
        "rlvr-b3b4-seed1, second attempt",
        "Deleted",
        "B3 crashed at start: B3 and B4 raced to copy the same adapters. Fixed: the parent copies once.",
    ),
    (
        "Kaggle GPU",
        "rlvr-b3b4-seed1, third attempt",
        "Done",
        "500 steps each. Policy barely moved (KL about 8e-5).",
    ),
    (
        "Kaggle GPU",
        "rlvr-eval-b3b4-s1",
        "Done",
        "B3 and B4 within 0.02 of B2 on every held-out mutation score.",
    ),
    (
        "Kaggle GPU",
        "rlvr-b3b4-seed2",
        "Done",
        "Second seed at 5e-6. A 75-minute delay: the laptop slept on battery and paused the queue.",
    ),
    (
        "Kaggle GPU",
        "rlvr-b3b4-seed3",
        "Cancelled",
        "Deleted seconds after starting. A third seed at a setting that barely moves the policy was a poor use of quota.",
    ),
    (
        "Kaggle GPU",
        "rlvr-b3b4-lr5e5-s1",
        "Done",
        "B3 and B4 at 10x the learning rate, 500 steps each. KL about 1e-2; the policy moved. Post-hoc, disclosed.",
    ),
    (
        "Kaggle GPU",
        "rlvr-eval-b3b4-s2",
        "Done",
        "Seed 2 at 5e-6 on held-out splits: again indistinguishable from B2 and from each other.",
    ),
    (
        "Kaggle GPU",
        "rlvr-eval-lr5e5-s1",
        "Done",
        "B3+ 0.610 and B4+ 0.606 on HumanEval, against B2 0.556. B3+ vs B4+ not separated.",
    ),
    (
        "Kaggle GPU",
        "rlvr-b3b4-lr5e5-s2",
        "Done",
        "B3+ and B4+ at 5e-5, seed 2, 500 steps each.",
    ),
    (
        "Kaggle GPU",
        "rlvr-eval-lr5e5-s2",
        "Done",
        "Second seed. Reported: B3+ and B4+ now average two seeds; see results_training.md.",
    ),
    ("Recheck", None, None, None),
    ("Laptop", "scripts/audit_runs.py over all evaluation runs", "Done", "See the table below."),
    (
        "Laptop, Docker",
        "Docker re-score of GPU-run samples",
        "Done",
        "See docs/evidence/kaggle/cross_backend/. Differences in the first pass were caused by the checks themselves: concurrently running tests clean up 'orphaned' containers, which killed live ones.",
    ),
]


def main() -> int:
    rows = json.loads((EVIDENCE / "run_audit.json").read_text(encoding="utf-8"))
    evals = [r for r in rows if r["kind"] == "evaluation"]
    trainings = [r for r in rows if r["kind"] == "training"]
    total = sum(r["records"] for r in evals if not r["merged_from"])
    passed = sum(r["passed"] for r in rows)
    lines = [
        "# Run ledger",
        "",
        "Every run of the project, including the attempts that failed. Generated by",
        "`scripts/make_run_ledger.py`; the recheck table comes from `scripts/audit_runs.py`, which",
        "recomputes each result from its raw records and modifies nothing.",
        "",
        f"**Recheck result: {passed} of {len(rows)} runs passed.**",
        "",
        "## Recheck of evaluation runs",
        "",
        "Each run is checked for: every planned record present exactly once; stored summary equal to",
        "one recomputed from the records; each reward equal to its own weighted terms; and measurement",
        "failures counted.",
        "",
        "| Run | Records | Expected | Duplicates | Summary matches | Bad rewards | Failures | Sandbox | Commit | Result |",
        "| --- | ---: | ---: | ---: | --- | ---: | ---: | --- | --- | --- |",
    ]
    for r in evals:
        sandbox = (
            ", ".join(s for s in r["sandboxes"] if s != "None") or "docker (pre-dates the field)"
        )
        lines.append(
            f"| `{r['run']}` | {r['records']} | {r['expected_records']} | {r['duplicates']} | "
            f"{'yes' if r['summary_matches'] else 'NO'} | {r['inconsistent_rewards']} | "
            f"{r['measurement_failures']} | {sandbox} | `{r['commit']}` | "
            f"{'PASS' if r['passed'] else 'FAIL'} |"
        )
    lines += [
        "",
        f"Distinct scored completions, not counting merged copies: **{total:,}**.",
        "",
        "## Recheck of training runs",
        "",
        "| Run | Final step | Rewards scored | Failures | Reward, first to last 100 steps | Mutation on samples, first to last 100 | KL, last 100 | Result |",
        "| --- | ---: | ---: | ---: | --- | --- | ---: | --- |",
    ]
    for r in trainings:
        lines.append(
            f"| `{r['run']}` | {r['final_step']} | {r['rewards_scored']} | "
            f"{r['measurement_failures']} | {r['reward_first_100']:.3f} to {r['reward_last_100']:.3f} | "
            f"{r['mutation_first_100']:.3f} to {r['mutation_last_100']:.3f} | {r['kl_last_100']:.1e} | "
            f"{'PASS' if r['passed'] else 'FAIL'} |"
        )
    lines += [
        "",
        "Each run's reward uses its own definition, so B3 and B4 rewards are not comparable with each other.",
        "",
        "## Every attempt, in order",
        "",
    ]
    open_table = False
    for where, run, outcome, note in ATTEMPTS:
        if run is None:
            lines += [
                "",
                f"### {where}",
                "",
                "| Where | Run | Outcome | What it showed |",
                "| --- | --- | --- | --- |",
            ]
            open_table = True
            continue
        assert open_table
        lines.append(f"| {where} | {run} | {outcome} | {note} |")
    lines += [
        "",
        "## Where the data is",
        "",
        "- **Summaries and manifests:** `docs/evidence/runs/<run_id>/`.",
        "- **Raw full-split records (45 MB):** the private Kaggle dataset `krishivvv/rlvr-baseline-runs`.",
        "- **Trained adapters and GPU run records:** the private Kaggle kernel outputs named above.",
        "",
    ]
    (REPO / "docs" / "RUN_LEDGER.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote docs/RUN_LEDGER.md: {passed} of {len(rows)} passed, {total:,} completions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
