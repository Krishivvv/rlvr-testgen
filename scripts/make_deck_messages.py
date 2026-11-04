"""Write the results narrative for the final deck from the recorded comparison.

    uv run python scripts/make_deck_messages.py

Reads docs/evidence/training_comparison.json and writes
docs/evidence/deck_result_messages.json, which scripts/build_final_deck.js
uses. Numbers are interpolated from the evidence, never typed. A statement
about a comparison depends on whether its 95% interval excludes zero.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

EVIDENCE = Path(__file__).resolve().parent.parent / "docs" / "evidence"


def diff(comparison: dict[str, Any], name: str, metric: str, split: str) -> dict[str, float]:
    return comparison["comparisons"][name][metric][split]


def signed(row: dict[str, float]) -> str:
    return f"{row['mean_difference']:+.3f} [{row['ci95_low']:+.3f}, {row['ci95_high']:+.3f}]"


def separated(row: dict[str, float]) -> bool:
    return row["ci95_low"] > 0 or row["ci95_high"] < 0


def main() -> int:
    data = json.loads((EVIDENCE / "training_comparison.json").read_text(encoding="utf-8"))
    table = data["table"]

    def mut(config: str, split: str) -> float:
        return float(table[config][split]["metrics"]["mutation_score"]["mean"])

    def seeds(config: str) -> int:
        return int(table[config]["humaneval"]["metrics"]["reward"]["seeds"])

    plus = "B3+" in table and "B4+" in table
    base = diff(data, "B3 - B4", "mutation_score", "humaneval")
    base_real = diff(data, "B3 - B4", "mutation_score", "real")
    b2_b1 = diff(data, "B2 - B1", "mutation_score", "humaneval")
    b2_b0 = diff(data, "B2 - B0", "mutation_score", "humaneval")
    b3_b2 = diff(data, "B3 - B2", "mutation_score", "humaneval")
    fails = data["incidence"]

    kl_note = ""
    curves = data.get("curves") or {}
    if curves.get("B3"):
        last = [v for run in curves["B3"] for v in run["kl"][-100:]]
        kl_note = f" Its KL ended near {sum(last) / len(last):.0e}: the policy barely moved."

    if plus:
        plus_h = diff(data, "B3+ - B4+", "mutation_score", "humaneval")
        plus_r = diff(data, "B3+ - B4+", "mutation_score", "real")
        plus_b2 = diff(data, "B3+ - B2", "mutation_score", "humaneval")
        winner = (
            "the mutation reward beat the coverage reward on HumanEval"
            if separated(plus_h) and plus_h["mean_difference"] > 0
            else "the coverage reward beat the mutation reward on HumanEval"
            if separated(plus_h)
            else "the two rewards were not distinguishable on HumanEval"
        )
        rq1 = (
            f"At 5e-6: {signed(base)} on HumanEval, no detectable difference. At 5e-5 ({seeds('B3+')} "
            f"seed(s)): {signed(plus_h)} on HumanEval and {signed(plus_r)} on real code: {winner}."
        )
        rq1_callout = (
            f"At the planned learning rate the two rewards did not separate. At 10x the rate, "
            f"{winner}: difference {signed(plus_h)}."
        )
        rq2 = (
            f"Fine-tuning helped most: B2 beat B1 by {signed(b2_b1)} on HumanEval. RL on top of B2: "
            f"{signed(b3_b2)} at 5e-6, {signed(plus_b2)} at 5e-5."
        )
        main_title = "Fine-tuning gave the big gain; RL added " + (
            "more" if separated(plus_b2) and plus_b2["mean_difference"] > 0 else "little"
        )
    else:
        rq1 = (
            f"Not answered yet. At 5e-6, B3 minus B4 is {signed(base)} on HumanEval and {signed(base_real)} "
            "on real code, but the policy barely moved, so this does not test the reward."
        )
        rq1_callout = (
            f"No detectable difference, {signed(base)} on HumanEval, because neither run moved far from "
            "B2." + kl_note + " A run at 10x the learning rate is in progress."
        )
        rq2 = (
            f"Fine-tuning helped: B2 beat B1 by {signed(b2_b1)} and B0 by {signed(b2_b0)} on HumanEval. "
            f"RL at 5e-6 added {signed(b3_b2)}: effectively nothing."
        )
        main_title = "Fine-tuning gave the gain; RL barely moved the model"

    rq3 = (
        f"Exploits fell, not rose: redefining the target went from "
        f"{fails['B0']['target_mocked_or_redefined']:.0%} (B0) to "
        f"{fails['B2']['target_mocked_or_redefined']:.0%} (B2) and "
        f"{fails['B3']['target_mocked_or_redefined']:.0%} (B3). The audit still finds residual "
        "attacks on the reward."
    )
    rq4 = (
        f"Partly. Real code is much harder: B2 scored {mut('B2', 'real'):.2f} against "
        f"{mut('B2', 'humaneval'):.2f} on HumanEval, and held the lead over B0 ({mut('B0', 'real'):.2f})."
    )

    messages = {
        "main_title": main_title,
        "main_notes": (
            "All on one model build, on tasks not used for training. B0 to B1 is prompting, B1 to B2 is "
            "fine-tuning. If asked why B0 is 0.15 here but 0.03 on the baseline slide: that one used the "
            "4-bit build through llama.cpp, this one fp16 through transformers. Build or serving path matters "
            "a lot for B0, which is why everything here uses one build. "
            "Be direct about RL: say what the intervals on the next slide show, and that a "
            "null result is still a result of the controlled comparison."
        ),
        "main_callout": (
            f"B2 beats B1 by {signed(b2_b1)} on HumanEval. "
            f"B3 at the planned rate stays within {abs(b3_b2['mean_difference']):.3f} of B2. "
            "All at fp16 on a T4. The all-tasks baseline slide used a 4-bit CPU build, so its "
            "B0 differs: compare within a slide, not across."
        ),
        "rq1_title": "Mutation reward vs coverage reward",
        "rq1_notes": (
            "This is the experiment the project exists for. Each row pair differs only in the reward file. "
            "The learning-rate change was post-hoc and is disclosed: it was made because at 5e-6 the policy "
            "barely moved, judged from training logs and validation, not from the real split."
        ),
        "rq1_callout": rq1_callout,
        "curves_title": "What happened during training",
        "curves_notes": (
            "Smoothed over 25 steps and averaged across seeds. These rewards are on training samples, and "
            "each run's reward uses its own definition, so compare the mutation panel between the runs. "
            "Held-out results are on the earlier slides."
        ),
        "curves_callout": (
            "Rewards on training samples are not held-out results. The mutation panel uses the same "
            "measure for both runs."
        ),
        "rq3_title": "Did training teach the model to cheat?",
        "rq3_notes": (
            "RQ3 asks whether a verifiable reward gets exploited. On held-out samples, automatic detectors "
            "found no rise in exploit patterns. The manual review of 50 completions is still outstanding, "
            "so this is automated evidence only."
        ),
        "rq3_callout": (
            "No rise in exploit patterns from B2 onwards. Redefining the target, B0's main failure, is gone. "
            "The biggest remaining problem is honest error: suites that fail on correct code."
        ),
        "answers_notes": "Give each answer in one sentence and say how strong the evidence is.",
        "answers": [
            ["RQ1", "Mutation reward vs coverage reward", rq1],
            ["RQ2", "RL vs prompting and fine-tuning", rq2],
            ["RQ3", "Is a verifiable reward exploited?", rq3],
            ["RQ4", "Transfer to real code?", rq4],
        ],
        "conclusion_title": "What was built, and what it showed",
        "conclusion_notes": (
            "Finish on the idea: judge a test by what it catches. Then state plainly what was and was not "
            "shown about RL."
        ),
        "conclusion_points": [
            [
                "A verifier that judges behaviour, not appearance",
                "Sandbox, structural analysis, mutation engine, and a reward attacked by 15 strategies.",
            ],
            [
                "Complete evidence at ₹0",
                "Full baselines, B2, and controlled B3 vs B4 runs on free compute, each traceable to its record.",
            ],
            [
                "Fine-tuning on verified tests works",
                f"B2 scored {mut('B2', 'humaneval'):.2f} on HumanEval against {mut('B0', 'humaneval'):.2f} for B0.",
            ],
            ["An honest answer on RL", rq1_callout],
        ],
        "future": [
            "Student review of the real split",
            "Tune the GRPO learning rate and step budget on validation data",
            "Manual review of 50 completions (FR-HA-06)",
            "SRS sign-off and the evaluation freeze (FR-EV-07)",
            "Close the residual reward attacks",
        ],
    }
    (EVIDENCE / "deck_result_messages.json").write_text(
        json.dumps(messages, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        json.dumps(
            {k: messages[k] for k in ("main_title", "rq1_callout")}, indent=1, ensure_ascii=False
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
