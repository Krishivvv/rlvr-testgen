"""Batched evaluation for a free hosted GPU (Kaggle / Colab), in two resumable phases.

    # on the GPU host (RLVR_SANDBOX_BACKEND=process when there is no Docker):
    python scripts/run_eval_batch.py configs/eval/b0_full.yaml RUN_DIR --phase generate
    python scripts/run_eval_batch.py configs/eval/b0_full.yaml RUN_DIR --phase score --workers 4
    # or both at once:
    python scripts/run_eval_batch.py configs/eval/b0_full.yaml RUN_DIR

Generation and scoring can run on different hosts: copy RUN_DIR (manifest.json
and generations.jsonl) and run ``--phase score`` where Docker is available.
Records have the same format as scripts/run_eval.py, so make_results.py reads
both. Re-running a phase skips everything already written.
"""

from __future__ import annotations

import argparse
import json

from rlvr_testgen.eval.runner import run_batch


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("run_dir")
    parser.add_argument("--phase", choices=["generate", "score", "all"], default="all")
    parser.add_argument("--smoke", action="store_true", help="1 task per split, 2 samples")
    parser.add_argument("--batch-size", type=int, default=16, help="prompts per GPU batch")
    parser.add_argument("--workers", type=int, default=2, help="parallel scoring workers")
    parser.add_argument("--shard", help="K/N: this host's share of the tasks (merge_shards.py)")
    args = parser.parse_args(argv)
    phases = ("generate", "score") if args.phase == "all" else (args.phase,)
    summary = run_batch(
        args.config,
        args.run_dir,
        phases=phases,
        smoke=args.smoke,
        batch_size=args.batch_size,
        workers=args.workers,
        shard=tuple(int(x) for x in args.shard.split("/")) if args.shard else None,  # type: ignore[arg-type]
    )
    if summary is not None:
        print(json.dumps({k: v for k, v in summary.items() if k != "generator"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
