"""Kaggle task: B2 supervised fine-tuning on a free GPU (SRS M11).

    python kaggle/tasks/sft_b2.py [--smoke]

1. Builds the quality-filtered SFT dataset: every MBPP training task's
   reference suite scored by the composite reward in the process sandbox.
2. Trains LoRA adapters with ``configs/training/sft_b2.yaml``.

Refuses to train without a GPU. Outputs (/kaggle/working): sft/ (dataset and
statistics), b2_sft/adapters, b2_sft/train_log.json. Attach this kernel's
output to the GRPO kernels: B3 and B4 warm-start from b2_sft/adapters.
"""

from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

from common import OUT, REPO, log, save_environment, setup, sh


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    env = setup(["trl", "peft"])
    env["CUDA_VISIBLE_DEVICES"] = "0"
    save_environment()
    import torch

    if not torch.cuda.is_available():
        log("NO GPU: refusing to train B2 on CPU here")
        return 2
    smoke = ["--smoke"] if args.smoke else []
    dataset = OUT / "sft" / "sft_dataset.jsonl"
    sh(
        [
            *(sys.executable, "scripts/build_sft_dataset.py", *smoke),
            *("--out", str(dataset), "--stats", str(OUT / "sft" / "stats.json")),
            *("--workers", str(os.cpu_count() or 4)),
        ],
        cwd=REPO,
        env=env,
    )
    sh(
        [
            *(sys.executable, "scripts/train_sft.py", *smoke),
            *("--dataset", str(dataset), "--out", str(OUT / "b2_sft")),
        ],
        cwd=REPO,
        env=env,
    )
    log("B2 adapters: " + str(OUT / "b2_sft" / "adapters"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
