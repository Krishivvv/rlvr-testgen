"""Evaluate a configuration on the splits it names (SRS M15).

    uv run python scripts/run_eval.py configs/eval/b0_pilot.yaml --smoke
    uv run python scripts/run_eval.py configs/eval/b0_pilot.yaml
    uv run python scripts/run_eval.py configs/eval/b0_pilot.yaml --resume experiments/runs/<run_id>

Requires Docker (scoring) and, for the llama.cpp backend, a running
llama-server (see docs/training_runbook.md, "Local CPU inference").
"""

from __future__ import annotations

import argparse
import json

from rlvr_testgen.eval.runner import run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--smoke", action="store_true", help="1 task per split, 2 samples")
    parser.add_argument("--resume", help="existing run directory to continue")
    args = parser.parse_args(argv)
    summary = run(args.config, smoke=args.smoke, resume=args.resume)
    print(json.dumps({k: v for k, v in summary.items() if k != "generator"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
