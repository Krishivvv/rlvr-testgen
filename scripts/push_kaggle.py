"""Build (and optionally push) the private Kaggle kernels that run kaggle/tasks/.

    python scripts/push_kaggle.py sandbox-check            # writes dist/kaggle/kernels/...
    python scripts/push_kaggle.py sandbox-check --push     # and runs it on Kaggle
    kaggle kernels status krishivvv/rlvr-sandbox-check
    kaggle kernels output krishivvv/rlvr-sandbox-check -p <dir>

Every kernel is private, attaches the private code dataset and uses only the
free Kaggle quota (GPU kernels draw on the weekly free GPU hours; check
``kaggle quota`` first). Nothing here can incur a charge.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OWNER = "krishivvv"
DATASET = f"{OWNER}/rlvr-testgen-code"

KERNELS: dict[str, dict[str, object]] = {
    "sandbox-check": {"task": "sandbox_check", "args": [], "gpu": False},
    "baselines-smoke": {"task": "baselines", "args": ["--smoke"], "gpu": True},
    "baselines-full": {"task": "baselines", "args": [], "gpu": True},
    "grpo-smoke": {"task": "grpo_smoke", "args": [], "gpu": True},
}


def build(name: str, out: Path, kernel_sources: list[str]) -> Path:
    spec = KERNELS[name]
    slug = f"rlvr-{name}"
    directory = out / slug
    directory.mkdir(parents=True, exist_ok=True)
    launcher = (REPO / "kaggle" / "launch.py").read_text(encoding="utf-8")
    launcher = launcher.replace('TASK = "__TASK__"', f"TASK = {spec['task']!r}")
    launcher = launcher.replace(
        "ARGS: list[str] = []  # __ARGS__", f"ARGS: list[str] = {spec['args']!r}"
    )
    (directory / "launch.py").write_text(launcher, encoding="utf-8")
    metadata: dict[str, object] = {
        "id": f"{OWNER}/{slug}",
        "title": slug,
        "code_file": "launch.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": bool(spec["gpu"]),
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [DATASET],
        "kernel_sources": kernel_sources,
        "competition_sources": [],
        "model_sources": [],
    }
    if spec["gpu"]:
        metadata["machine_shape"] = "NvidiaTeslaT4"
    (directory / "kernel-metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return directory


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kernel", choices=sorted(KERNELS))
    parser.add_argument("--out", type=Path, default=REPO / "dist" / "kaggle" / "kernels")
    parser.add_argument(
        "--resume-from", nargs="*", default=[], help="kernel(s) whose output to attach"
    )
    parser.add_argument("--push", action="store_true")
    args = parser.parse_args(argv)
    directory = build(args.kernel, args.out, args.resume_from)
    print(directory)
    if args.push:
        return subprocess.call(["kaggle", "kernels", "push", "-p", str(directory)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
