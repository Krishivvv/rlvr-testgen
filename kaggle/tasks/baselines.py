"""Kaggle task: full-split B0 and B1 baselines (FR-BL-01) on the free T4 GPUs.

    python kaggle/tasks/baselines.py [--smoke] [--configs b0_full b1_full]

Phase 1 generates on the GPU - B0 and B1 in parallel when two GPUs are
present, one process per GPU. Phase 2 scores every completion with the
process sandbox on all CPU cores. Both phases append and resume, and every
step runs under a deadline well inside Kaggle's 12-hour limit, so a session
that runs out of time still saves what it finished. A later session resumes
from the previous version's output (attach it as a kernel source).

Outputs: /kaggle/working/runs/<run_id>/{manifest,generations,records,summary}.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from common import OUT, REPO, fetch_adapters, log, save_environment, setup, sh

SESSION_SECONDS = 11 * 3600  # Kaggle stops a session at 12 h
STARTED = time.monotonic()


def remaining() -> float:
    return SESSION_SECONDS - (time.monotonic() - STARTED)


def run_dir_for(config_path: Path, smoke: bool) -> Path:
    """Resume a previous session's run for this config if one was attached."""
    from rlvr_testgen.eval.harness import EvalConfig, run_identifier

    config = EvalConfig.from_yaml(config_path)
    if smoke:
        config = config.smoke()
    runs = OUT / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    for existing in sorted(runs.glob(f"{config.name}-*")):
        return existing
    for manifest in sorted(Path("/kaggle/input").glob(f"**/runs/{config.name}-*/manifest.json")):
        target = runs / manifest.parent.name
        shutil.copytree(manifest.parent, target)
        log(f"resuming {target.name} from {manifest.parent}")
        return target
    return runs / run_identifier(config)


def gpu_count() -> int:
    try:
        import torch

        return int(torch.cuda.device_count())
    except ImportError:
        return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--configs", nargs="+", default=["b0_full", "b1_full"])
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    env = setup(["peft"])
    save_environment()
    configs = [REPO / "configs" / "eval" / f"{name}.yaml" for name in args.configs]
    for config in configs:
        if not fetch_adapters(config):
            return 3
    run_dirs = [run_dir_for(path, args.smoke) for path in configs]
    smoke = ["--smoke"] if args.smoke else []
    script = str(REPO / "scripts" / "run_eval_batch.py")

    gpus = gpu_count()
    log(f"{gpus} GPU(s); generating {len(configs)} configuration(s)")
    if gpus == 0:
        log("NO GPU: refusing to generate on CPU here (use the local llama.cpp path)")
        return 2
    # Phase 1: one generation process per GPU.
    pending = list(zip(configs, run_dirs, strict=True))
    while pending:
        wave, pending = pending[:gpus], pending[gpus:]
        procs = []
        for device, (config, run_dir) in enumerate(wave):
            command = [sys.executable, script, str(config), str(run_dir), "--phase", "generate"]
            command += [*smoke, "--batch-size", str(args.batch_size)]
            log(f"GPU {device}: {' '.join(command)}")
            log_file = (OUT / f"generate_{run_dir.name}.log").open("a", encoding="utf-8")
            procs.append(
                (
                    subprocess.Popen(
                        command,
                        cwd=REPO,
                        env={**env, "CUDA_VISIBLE_DEVICES": str(device)},
                        stdout=log_file,
                        stderr=subprocess.STDOUT,
                    ),
                    log_file,
                    run_dir,
                )
            )
        for proc, log_file, run_dir in procs:
            try:
                proc.wait(timeout=max(60.0, remaining() - 3 * 3600))
            except subprocess.TimeoutExpired:
                proc.kill()
                log(f"generation for {run_dir.name} stopped at the deadline (resumable)")
            log_file.close()
            log(f"generation {run_dir.name}: exit {proc.returncode}")
            print((OUT / f"generate_{run_dir.name}.log").read_text(encoding="utf-8")[-3000:])

    # Phase 2: scoring on every core, one configuration at a time.
    workers = max(1, (os.cpu_count() or 2))
    for config, run_dir in zip(configs, run_dirs, strict=True):
        budget = remaining() - 600
        if budget < 600:
            log(f"no time left to score {run_dir.name}; resume in the next session")
            continue
        sh(
            [
                *(sys.executable, script, str(config), str(run_dir)),
                *("--phase", "score", *smoke, "--workers", str(workers)),
            ],
            check=False,
            timeout=budget,
            cwd=REPO,
            env=env,
        )
    for run_dir in run_dirs:
        summary = run_dir / "summary.json"
        log(f"{run_dir.name}: summary {'written' if summary.is_file() else 'MISSING'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
