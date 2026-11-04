"""Kaggle task: two GRPO runs in one session, one per T4 (e.g. B3 and B4, same seed).

    python kaggle/tasks/grpo_pair.py grpo_b3 grpo_b4 --seed 1

A free Kaggle GPU session has two T4s, and each run fits on one. Each run is
an ordinary ``grpo_train.py`` process with its own GPU and its own sandbox users,
so neither run's sandbox sweep can reach the other's measurements. Each run's
output goes to /kaggle/working/<config>-seed<N>.log and the live kernel log; see
grpo_train.py for the run's warm start, resume, deadline and monitor behaviour.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import threading
from pathlib import Path

from common import OUT, REPO, fetch_warm_start, log, save_environment, setup


def _tee(process: subprocess.Popen[str], path: Path, prefix: str) -> None:
    """Each run's output to its own file AND, prefixed, to the live kernel log, so
    a run that dies is visible at once instead of when the session ends."""
    assert process.stdout is not None
    with path.open("a", encoding="utf-8") as sink:
        for line in process.stdout:
            sink.write(line)
            sink.flush()
            print(prefix + line, end="", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("configs", nargs=2)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--hours", type=float, default=10.5)
    parser.add_argument("--max-steps", type=int)
    args = parser.parse_args()
    env = setup(["trl", "peft"])
    save_environment()
    import yaml

    for config in args.configs:
        spec = yaml.safe_load((REPO / "configs" / "training" / f"{config}.yaml").read_text())
        if not fetch_warm_start(str(spec["model"]["warm_start"])):
            return 3
    script = str(Path(__file__).with_name("grpo_train.py"))
    runs = []
    for device, config in enumerate(args.configs):
        command = [sys.executable, script, config, "--seed", str(args.seed)]
        command += ["--hours", str(args.hours)]
        if args.max_steps:
            command += ["--max-steps", str(args.max_steps)]
        path = OUT / f"{config}-seed{args.seed}.log"
        log(f"GPU {device}: {config} seed {args.seed} -> {path.name}")
        process = subprocess.Popen(
            command,
            env={
                **env,
                "CUDA_VISIBLE_DEVICES": str(device),
                "RLVR_SANDBOX_USER_PREFIX": f"rlvr{device}sb",
                "PYTHONUNBUFFERED": "1",
            },
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        tee = threading.Thread(target=_tee, args=(process, path, f"[{config}] "), daemon=True)
        tee.start()
        runs.append((config, process, tee))
    status = 0
    for config, process, tee in runs:
        code = process.wait()
        tee.join(timeout=30)
        log(f"{config}: exit {code}")
        status = status or code
    return status


if __name__ == "__main__":
    raise SystemExit(main())
