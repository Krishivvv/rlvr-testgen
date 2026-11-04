"""Kaggle task: a full GRPO run (B3 or B4) on a free GPU, resumable across sessions.

    python kaggle/tasks/grpo_train.py grpo_b3 [--seed 1] [--smoke]

- Warm start (FR-GR-05): the config's ``warm_start`` (experiments/b2_sft/
  adapters) is taken from an attached B2 kernel output if it is not in the
  code snapshot.
- Resume (FR-CK-07): if an attached kernel output holds checkpoints of THIS
  run (same config and seed), they are copied in and training resumes.
- Deadline: training stops itself, with a checkpoint, before Kaggle's 12-hour
  limit; re-push with the previous output attached to continue.
- Monitor (SRS M14): the predicates are evaluated over the logged history
  and saved with the run (alerts.json).

Refuses to train without a GPU. Outputs: /kaggle/working/<run>/
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

from common import OUT, REPO, log, save_environment, setup

SESSION_BUDGET_S = 10.5 * 3600  # leaves time to save and upload before 12 h
INPUT = Path("/kaggle/input")


def find_input(pattern: str) -> Path | None:
    matches = sorted(INPUT.glob(pattern)) if INPUT.is_dir() else []
    return matches[0] if matches else None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", help="grpo_b3 or grpo_b4")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--smoke", action="store_true", help="keep the config's smoke subset")
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="run without a GPU (reduced-scale pilot configs only)",
    )
    parser.add_argument("--max-steps", type=int, help="override for a timing run")
    parser.add_argument("--hours", type=float, default=SESSION_BUDGET_S / 3600)
    args = parser.parse_args()
    setup(["trl", "peft"])
    save_environment()
    import torch
    import yaml

    if not torch.cuda.is_available() and not args.allow_cpu:
        log("NO GPU: refusing to run GRPO on CPU here (pass --allow-cpu for a pilot config)")
        return 2
    from rlvr_testgen.training.grpo import train
    from rlvr_testgen.training.monitor import MonitorConfig, StepMetrics, evaluate

    config = yaml.safe_load((REPO / "configs" / "training" / f"{args.config}.yaml").read_text())
    config["smoke"] = bool(args.smoke)
    seed = args.seed if args.seed is not None else int(config["grpo"]["seed"])
    run_name = (
        f"{Path(config['grpo']['output_dir']).name}-seed{seed}{'-smoke' if args.smoke else ''}"
    )
    run_dir = OUT / run_name

    warm_start = str(config["model"]["warm_start"])
    warm = REPO / warm_start
    # Only a repository path (B2's adapters) is fetched from an attached output;
    # a Hub id is resolved by RLVR_MODEL_OVERRIDES (models/resolve.py).
    if warm_start.startswith("experiments/") and not warm.exists():
        attached = find_input("**/b2_sft/adapters/adapter_config.json")
        if attached is None:
            log("B2 adapters not attached: attach the rlvr-sft-b2 kernel output")
            return 3
        shutil.copytree(attached.parent, warm)
        log(f"warm start from {attached.parent}")

    resume: bool | None = None
    if not any(run_dir.glob("checkpoint-*")):
        previous = find_input(f"**/{run_name}/checkpoint-*")
        if previous is not None:
            shutil.copytree(previous.parent, run_dir, dirs_exist_ok=True)
            log(f"resuming from {previous.parent}")
    if any(run_dir.glob("checkpoint-*")):
        resume = True

    os.chdir(REPO)
    result = train(
        config,
        output_dir=str(run_dir),
        resume_from_checkpoint=resume,
        seed=seed,
        max_steps=args.max_steps,
        time_budget_s=args.hours * 3600,
    )
    (run_dir / "train_result.json").write_text(json.dumps(result, indent=2, default=str))

    monitor = MonitorConfig.from_yaml(REPO / str(config["monitor"]))
    # One reward call per optimiser step (steps_per_generation = 1); the KL is
    # TRL's per-step log. Batches from earlier sessions are in their outputs.
    kl = {int(r["step"]): r.get("kl") for r in result["log_history"] if "loss" in r}
    # After a resume the batches cover only this session's steps.
    first = int(result["global_step"]) - len(result["reward_batches"]) + 1
    history = [
        StepMetrics.from_mapping({"step": i, "kl": kl.get(i), **row})
        for i, row in enumerate(result["reward_batches"], start=first)
    ]
    alerts = [
        {"kind": a.kind, "action": a.action, "step": a.step, "detail": a.detail}
        for a in evaluate(history, monitor)
    ]
    (run_dir / "alerts.json").write_text(json.dumps(alerts, indent=2, default=str))
    target = int(config["grpo"]["max_steps"])
    log(f"{run_name}: step {result['global_step']} of {target}; {len(alerts)} monitor alert(s)")
    if result["global_step"] < target:
        log("NOT FINISHED: re-push with this kernel's output attached to resume")
    return 0


if __name__ == "__main__":
    sys.exit(main())
