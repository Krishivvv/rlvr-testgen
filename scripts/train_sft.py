"""Train the B2 supervised adapters (needs the train stack: torch, transformers, trl, peft).

    python scripts/train_sft.py --smoke                                   # smoke first
    python scripts/train_sft.py --config configs/training/sft_b2.yaml     # full run

Build the dataset first: ``uv run python scripts/build_sft_dataset.py``.
Writes adapters to ``<out>/adapters`` and the trainer log to ``<out>/train_log.json``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from rlvr_testgen.training.sft import train_sft

REPO = Path(__file__).resolve().parent.parent


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO / "configs/training/sft_b2.yaml")
    parser.add_argument("--dataset", type=Path, default=REPO / "data/sft/sft_dataset.jsonl")
    parser.add_argument("--out", type=Path, default=REPO / "experiments/b2_sft")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true", help="resume from the last checkpoint")
    args = parser.parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))["sft"]
    args.out.mkdir(parents=True, exist_ok=True)
    result = train_sft(
        config,
        args.dataset,
        output_dir=str(args.out),
        smoke=args.smoke,
        resume_from_checkpoint=True if args.resume else None,
    )
    (args.out / "train_log.json").write_text(json.dumps(result, indent=2, default=str))
    print(json.dumps({k: v for k, v in result.items() if k != "log_history"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
