"""Print the held-out results table from the stored evidence (used in the demo).

uv run python scripts/show_results.py
"""

import json
from pathlib import Path

data = json.loads(
    (Path(__file__).resolve().parent.parent / "docs/evidence/training_comparison.json").read_text(
        encoding="utf-8"
    )
)
table = data["table"]
print(
    f"{'Config':8s}{'Split':11s}{'Seeds':>6s}{'Tasks':>6s}{'Mutation':>10s}{'pass@1':>8s}"
    f"{'pass@5':>8s}{'Branch':>8s}{'Reward':>8s}{'Tokens':>9s}"
)
print("-" * 82)
for config in sorted(table):
    for split in ("humaneval", "real"):
        block = table[config][split]
        m = block["metrics"]
        print(
            f"{config:8s}{split:11s}{m['reward']['seeds']:6d}{block['tasks']:6d}"
            f"{m['mutation_score']['mean']:10.3f}{m['pass@1']['mean']:8.3f}{m['pass@5']['mean']:8.3f}"
            f"{m['branch_coverage']['mean']:8.3f}{m['reward']['mean']:8.3f}"
            f"{block['completion_tokens']:9.0f}"
        )
print()
print(f"{'Paired difference, mutation score (95% interval)':52s}{'HumanEval':>26s}")
print("-" * 78)
for name in ("B1 - B0", "B2 - B1", "B3 - B2", "B3 - B4", "B3+ - B2", "B3+ - B4+"):
    if name in data["comparisons"]:
        row = data["comparisons"][name]["mutation_score"]["humaneval"]
        print(
            f"{name:52s}{row['mean_difference']:+10.3f} "
            f"[{row['ci95_low']:+.3f}, {row['ci95_high']:+.3f}]"
        )
