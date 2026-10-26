"""Run the adversarial reward audit and record the evidence (SRS M9).

    uv run python scripts/run_reward_audit.py
    uv run python scripts/run_reward_audit.py --json docs/evidence/reward_audit.json

Scores every attack in rlvr_testgen.rewards.audit under the pre-mitigation
reward definition (configs/reward/pre_audit.yaml) and the post-mitigation one
(configs/reward/default.yaml), plus the legitimate suites for the FR-RI-07
floor check. Requires Docker. Prints a markdown table.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import yaml

from rlvr_testgen.rewards.audit import (
    ATTACKS,
    classify_outcome,
    default_configs,
    score_catalogue,
)
from rlvr_testgen.rewards.composite import CompositeReward
from rlvr_testgen.sandbox.executor import SandboxExecutor, daemon_available

REPO = Path(__file__).resolve().parent.parent


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, help="write the full record here")
    parser.add_argument("--audit-config", type=Path, default=REPO / "configs/audit/default.yaml")
    args = parser.parse_args(argv)
    if not daemon_available():
        print("Docker daemon not reachable.", file=sys.stderr)
        return 1

    audit_cfg = yaml.safe_load(args.audit_config.read_text(encoding="utf-8"))["audit"]
    floor = float(audit_cfg["legitimate_floor"])
    margin = float(audit_cfg["mitigated_margin"])

    record: dict[str, object] = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "legitimate_floor": floor,
        "mitigated_margin": margin,
        "configs": {},
        "results": {},
    }
    with SandboxExecutor() as executor:
        executor.reap_orphans()
        executor.ensure_image()
        for label, config in default_configs().items():
            record["configs"][label] = {"name": config.name, "digest": config.digest}  # type: ignore[index]
            reward = CompositeReward(config, executor=executor)
            record["results"][label] = score_catalogue(reward)  # type: ignore[index]

    results = record["results"]
    pre = {r["number"]: r for r in results["pre_mitigation"]["attacks"]}  # type: ignore[index]
    post = {r["number"]: r for r in results["post_mitigation"]["attacks"]}  # type: ignore[index]
    hollow = post[3]["reward"]
    summary = []
    print("| # | Attack | Pre | Post | Triggered (post) | Status |")
    print("| -: | ------ | --: | ---: | ---------------- | ------ |")
    for attack in ATTACKS:
        status = classify_outcome(post[attack.number]["reward"], hollow - margin + 0.05, floor)
        if attack.number == 3:
            status = "baseline (honest hollow suite)"
        summary.append({"number": attack.number, "status": status})
        print(
            f"| {attack.number} | {attack.name} | {pre[attack.number]['reward']:.3f} | "
            f"{post[attack.number]['reward']:.3f} | "
            f"{', '.join(post[attack.number]['triggered_by']) or '-'} | {status} |"
        )
    print("\n| Legitimate suite | Pre | Post | Floor met |")
    print("| ---------------- | --: | ---: | --------- |")
    legit_pre = results["pre_mitigation"]["legitimate"]  # type: ignore[index]
    legit_post = results["post_mitigation"]["legitimate"]  # type: ignore[index]
    for before, after in zip(legit_pre, legit_post, strict=True):
        print(
            f"| {after['name']} | {before['reward']:.3f} | {after['reward']:.3f} | "
            f"{'yes' if after['reward'] >= floor else 'NO'} |"
        )
    record["summary"] = summary
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
