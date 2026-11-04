"""Kaggle task: evaluate a reduced-scale pilot policy on a free CPU kernel.

    python kaggle/tasks/pilot_eval.py pilot05_b3

Generates with transformers on the CPU (the 0.5B model, fp32) through the
batched evaluation path, then scores every completion with the process
sandbox. A trained policy's adapters (the config's ``generator.adapters``)
are taken from an attached training-kernel output. The same harness and
records as every other baseline; resumable.

Outputs: /kaggle/working/runs/<config name>/
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

from common import OUT, REPO, log, save_environment, setup, sh

SESSION_SECONDS = 11 * 3600
SCORING_RESERVE = 60 * 60
STARTED = time.monotonic()
INPUT = Path("/kaggle/input")


def remaining() -> float:
    return SESSION_SECONDS - (time.monotonic() - STARTED)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", help="pilot05_b0, pilot05_b3 or pilot05_b4")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    env = setup(["peft"])
    save_environment()
    import yaml

    config_path = REPO / "configs" / "eval" / f"{args.config}.yaml"
    spec = yaml.safe_load(config_path.read_text(encoding="utf-8"))["eval"]
    adapters = spec["generator"].get("adapters")
    if adapters:
        target = REPO / adapters
        run_name = Path(adapters).parent.name  # e.g. pilot05_b3-seed1
        found = sorted(INPUT.glob(f"**/{run_name}/adapters/adapter_config.json"))
        if not found:
            log(f"adapters for {run_name} not attached: attach its training kernel output")
            return 3
        shutil.copytree(found[0].parent, target, dirs_exist_ok=True)
        log(f"adapters from {found[0].parent}")

    run_dir = OUT / "runs" / f"{spec['name']}{'-smoke' if args.smoke else ''}"
    previous = sorted(INPUT.glob(f"**/runs/{run_dir.name}/manifest.json"))
    if previous and not run_dir.exists():
        shutil.copytree(previous[0].parent, run_dir)
        log(f"resuming from {previous[0].parent}")
    script = [sys.executable, str(REPO / "scripts" / "run_eval_batch.py"), str(config_path)]
    common = [str(run_dir), *(["--smoke"] if args.smoke else [])]
    sh(
        [*script, *common, "--phase", "generate", "--batch-size", str(args.batch_size)],
        check=False,
        timeout=max(300.0, remaining() - SCORING_RESERVE),
        cwd=REPO,
        env=env,
    )
    sh(
        [*script, *common, "--phase", "score", "--workers", str(os.cpu_count() or 4)],
        check=False,
        timeout=max(300.0, remaining() - 300),
        cwd=REPO,
        env=env,
    )
    log(
        f"{run_dir.name}: summary {'written' if (run_dir / 'summary.json').is_file() else 'MISSING'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
