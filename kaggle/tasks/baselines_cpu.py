"""Kaggle task: one SHARD of a full-split baseline on a free 4-core CPU kernel.

    python kaggle/tasks/baselines_cpu.py b0_full_cpu 0/4 [--smoke]

Needs neither a GPU nor internet: llama.cpp (Linux CPU build) and the q4_k_m
GGUF come from the private ``rlvr-llamacpp-cpu`` dataset. Generation runs
until a deadline that leaves time to score; then the server is stopped and
every core scores (process sandbox). Both phases append and resume: attach this
kernel's previous output (``--resume-from``) to continue in a new session.

Outputs: /kaggle/working/runs/<config name>-shard<k>of<n>/
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

from common import OUT, REPO, log, save_environment, setup, sh

SESSION_SECONDS = 11 * 3600  # Kaggle stops a session at 12 h
SCORING_RESERVE = 75 * 60  # seconds kept back for the scoring phase
STARTED = time.monotonic()
INPUT = Path("/kaggle/input")
PORT = 8089


def remaining() -> float:
    return SESSION_SECONDS - (time.monotonic() - STARTED)


def find_llama() -> tuple[Path, Path]:
    """The llama-server binary (unpacked to /tmp, executable) and the GGUF."""
    models = sorted(INPUT.rglob("qwen2.5-coder-1.5b-instruct-q4_k_m.gguf"))
    if not models:
        raise SystemExit("rlvr-llamacpp-cpu dataset not attached: no GGUF under /kaggle/input")
    target = Path("/tmp/llama")
    if not target.exists():
        archives = sorted(INPUT.rglob("llama-*-bin-ubuntu-x64.tar.gz"))
        if archives:
            with tarfile.open(archives[0]) as tar:
                tar.extractall(target, filter="data")
        else:  # Kaggle unpacked the archive itself; copy it out of the read-only mount
            servers = sorted(INPUT.rglob("llama-server"))
            if not servers:
                raise SystemExit("no llama.cpp build under /kaggle/input")
            shutil.copytree(servers[0].parent, target / servers[0].parent.name)
    server = next(target.rglob("llama-server"))
    _repair_symlinks(server.parent)
    for path in server.parent.iterdir():
        path.chmod(0o755)
    return server, models[0]


def _repair_symlinks(directory: Path) -> None:
    """Kaggle unpacks uploaded archives itself and turns the library symlinks
    (libX.so.0 -> libX.so.0.7.0) into tiny stub files ("file too short").
    Re-point every stub at the largest real library sharing its name prefix."""
    libraries = [p for p in directory.iterdir() if ".so" in p.name and not p.is_symlink()]
    for stub in libraries:
        if stub.stat().st_size >= 4096:
            continue
        stem = stub.name.split(".so")[0] + ".so"
        real = [p for p in libraries if p.name.startswith(stem) and p.stat().st_size >= 4096]
        if real:
            target = max(real, key=lambda p: p.stat().st_size)
            stub.unlink()
            stub.symlink_to(target.name)
            log(f"relinked {stub.name} -> {target.name}")


def start_server(server: Path, model: Path, parallel: int) -> subprocess.Popen[bytes]:
    command = [
        str(server),
        *("--model", str(model), "--host", "127.0.0.1", "--port", str(PORT)),
        *("--ctx-size", str(4096 * parallel), "--parallel", str(parallel)),
        *("--threads", str(os.cpu_count() or 4), "--no-webui"),
    ]
    log("$ " + " ".join(command))
    log_file = (OUT / "llama_server.log").open("ab")
    process = subprocess.Popen(
        command,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        env={**os.environ, "LD_LIBRARY_PATH": str(server.parent)},
    )
    for _ in range(300):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5) as r:
                if json.loads(r.read()).get("status") == "ok":
                    log("llama-server ready")
                    return process
        except (OSError, ValueError):
            pass
        if process.poll() is not None:
            break
        time.sleep(2)
    print((OUT / "llama_server.log").read_text(errors="replace")[-3000:])
    raise SystemExit("llama-server did not become ready")


def run_dir_for(config_name: str, shard: str, smoke: bool) -> Path:
    k, n = shard.split("/")
    name = f"{config_name}{'-smoke' if smoke else ''}-shard{k}of{n}"
    runs = OUT / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    target = runs / name
    if not target.exists():
        for manifest in sorted(INPUT.glob(f"**/runs/{name}/manifest.json")):
            shutil.copytree(manifest.parent, target)
            log(f"resuming {name} from {manifest.parent}")
            break
    return target


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("shard", help="K/N")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--parallel", type=int, default=4)
    args = parser.parse_args()

    env = setup()
    save_environment()
    server, model = find_llama()
    config_path = REPO / "configs" / "eval" / f"{args.config}.yaml"
    sys.path.insert(0, str(REPO / "src"))
    from rlvr_testgen.eval.harness import EvalConfig

    run_dir = run_dir_for(EvalConfig.from_yaml(config_path).name, args.shard, args.smoke)
    env |= {
        "RLVR_LLAMA_URL": f"http://127.0.0.1:{PORT}",
        "RLVR_LLAMA_MODEL": str(model),
        "RLVR_LLAMA_PARALLEL": str(args.parallel),
    }
    script = [sys.executable, str(REPO / "scripts" / "run_eval_batch.py"), str(config_path)]
    common = [str(run_dir), "--shard", args.shard, *(["--smoke"] if args.smoke else [])]

    process = start_server(server, model, args.parallel)
    try:
        sh(
            [*script, *common, "--phase", "generate", "--batch-size", str(args.parallel)],
            check=False,
            timeout=max(300.0, remaining() - SCORING_RESERVE),
            cwd=REPO,
            env=env,
        )
    finally:
        process.terminate()
        process.wait(timeout=60)
    sh(
        [*script, *common, "--phase", "score", "--workers", str(os.cpu_count() or 4)],
        check=False,
        timeout=max(300.0, remaining() - 300),
        cwd=REPO,
        env=env,
    )
    generations = run_dir / "generations.jsonl"
    records = run_dir / "records.jsonl"
    count = {
        p.name: sum(1 for line in p.open() if line.strip()) if p.is_file() else 0
        for p in (generations, records)
    }
    log(f"{run_dir.name}: {json.dumps(count)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
