"""Shared set-up for the Kaggle kernel tasks (runs ON Kaggle, not locally).

Each kernel is a small launcher (kaggle/kernels/*/launch.py) that unpacks the
private code dataset into /tmp/rlvr-testgen and runs one task file from here,
so the task logic is versioned with the code it drives.

Kaggle has no Docker, so every task scores with the process sandbox
(``RLVR_SANDBOX_BACKEND=process``, SRS A1 degraded isolation) and saves its
isolation report next to its results.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get("RLVR_KAGGLE_OUT", "/kaggle/working"))
SANDBOX_TOOLS = ("pytest==9.1.1", "coverage[toml]==7.13.1", "docker")


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def sh(
    command: Sequence[str], *, check: bool = True, timeout: float | None = None, **kwargs: object
) -> int:
    """Run a command, streaming its output into the kernel log."""
    log("$ " + shlex.join(command))
    try:
        completed = subprocess.run(list(command), timeout=timeout, check=False, **kwargs)  # type: ignore[call-overload]
    except subprocess.TimeoutExpired:
        log(f"timed out after {timeout}s (output written so far is kept)")
        return 124
    if check and completed.returncode != 0:
        msg = f"command failed with exit status {completed.returncode}"
        raise SystemExit(msg)
    return int(completed.returncode)


def setup(extra_packages: Sequence[str] = ()) -> dict[str, str]:
    """Install the sandbox tools, put src/ on the path, select the process backend."""
    wheels = REPO / "_wheels"
    pins = ["pytest==9.1.1", "coverage==7.13.1", "docker"]
    if wheels.is_dir():
        offline = [sys.executable, "-m", "pip", "install", "-q", "--no-index"]
        status = sh([*offline, "--find-links", str(wheels), *pins], check=False)
        if status != 0:
            sh([sys.executable, "-m", "pip", "install", "-q", *SANDBOX_TOOLS])
    else:
        sh([sys.executable, "-m", "pip", "install", "-q", *SANDBOX_TOOLS])
    missing = [name for name in extra_packages if not _importable(name)]
    if missing:
        install_packages(missing)
    if "peft" in extra_packages:
        remove_incompatible_torchao()
    env = {
        **os.environ,
        "PYTHONPATH": str(REPO / "src") + os.pathsep + os.environ.get("PYTHONPATH", ""),
        "RLVR_SANDBOX_BACKEND": "process",
    }
    models = offline_models()
    if models:
        env["RLVR_MODEL_OVERRIDES"] = ";".join(f"{k}={v}" for k, v in models.items())
        env["HF_HUB_OFFLINE"] = "1"
        log(f"offline models: {models}")
    sandbox_python = sandbox_venv(wheels)
    if sandbox_python:
        env["RLVR_SANDBOX_PYTHON"] = sandbox_python
    os.environ.update(env)
    sys.path.insert(0, str(REPO / "src"))
    OUT.mkdir(parents=True, exist_ok=True)
    revision = REPO / "SOURCE_REVISION.json"
    if revision.is_file():
        log("code revision: " + revision.read_text(encoding="utf-8"))
    return env


INPUT = Path("/kaggle/input")
# Private datasets holding Hub models for kernels without internet.
OFFLINE_MODELS = {"rlvr-qwen-coder-05b": "Qwen/Qwen2.5-Coder-0.5B-Instruct"}


def _importable(name: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(name) is not None


def install_packages(names: Sequence[str]) -> None:
    """From wheels in attached datasets when present (no internet), else from PyPI."""
    wheels = sorted({w.parent for w in INPUT.rglob("*.whl")}) if INPUT.is_dir() else []
    for name in names:
        local = [str(d) for d in wheels if any(d.glob(f"{name}-*.whl"))]
        if local:
            find = [arg for d in local for arg in ("--find-links", d)]
            sh([sys.executable, "-m", "pip", "install", "-q", "--no-deps", *find, name])
        else:
            sh([sys.executable, "-m", "pip", "install", "-q", name])


def remove_incompatible_torchao(minimum: tuple[int, int] = (0, 16)) -> None:
    """Kaggle's image ships torchao 0.10, and PEFT refuses to create LoRA layers
    while an older torchao than it supports is installed - even though nothing
    here uses torchao. Uninstall it in that case (this session only)."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        installed = version("torchao")
    except PackageNotFoundError:
        return
    parts = tuple(int(p) for p in installed.split(".")[:2] if p.isdigit())
    if parts < minimum:
        log(f"torchao {installed} is older than PEFT supports; uninstalling it")
        sh([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)


def offline_models() -> dict[str, str]:
    """Hub id -> directory, for every attached model dataset."""
    found: dict[str, str] = {}
    if not INPUT.is_dir():
        return found
    for config in INPUT.rglob("config.json"):
        for dataset, model_id in OFFLINE_MODELS.items():
            if dataset in config.parts and (config.parent / "model.safetensors").is_file():
                found[model_id] = str(config.parent)
    return found


def fetch_adapters(config_path: Path) -> bool:
    """Copy a config's ``generator.adapters`` from attached kernel outputs."""
    import yaml

    spec = yaml.safe_load(config_path.read_text(encoding="utf-8"))["eval"]["generator"]
    raw = spec.get("adapters") or []
    for adapters in [raw] if isinstance(raw, str) else raw:
        target = REPO / adapters
        run_name = Path(adapters).parent.name  # e.g. b3_grpo-seed1
        found = sorted(INPUT.glob(f"**/{run_name}/adapters/adapter_config.json"))
        if not found:
            log(f"adapters for {run_name} not attached: attach its training kernel output")
            return False
        shutil.copytree(found[0].parent, target, dirs_exist_ok=True)
        log(f"adapters from {found[0].parent}")
    return True


def fetch_warm_start(warm_start: str) -> bool:
    """Copy a repository-path warm start (B2's adapters) from an attached output.

    A Hub id needs nothing (models/resolve.py). Two runs in one session share the
    copy, so the parent does it once, before either run starts.
    """
    target = REPO / warm_start
    if not warm_start.startswith("experiments/") or target.exists():
        return True
    attached = sorted(INPUT.glob(f"**/{target.parent.name}/adapters/adapter_config.json"))
    if not attached:
        log(f"{warm_start} not attached: attach the kernel output that produced it")
        return False
    shutil.copytree(attached[0].parent, target)
    log(f"warm start from {attached[0].parent}")
    return True


def sandbox_venv(wheels: Path) -> str | None:
    """A clean venv holding only pytest + coverage, like the Docker image.

    The host interpreter carries hundreds of packages (and pytest plugins);
    sandboxed runs should see none of them. Returns its python, or None (the
    sandbox then falls back to the host interpreter, which the report records).
    """
    venv = Path("/tmp/rlvr-sandbox-venv")
    python = venv / "bin" / "python"
    if not python.exists():
        # Kaggle's system python has no ensurepip, so the venv is created
        # without pip and the host's pip installs into it (pip --python).
        if sh([sys.executable, "-m", "venv", "--without-pip", str(venv)], check=False) != 0:
            return None
        source = ["--no-index", "--find-links", str(wheels)] if wheels.is_dir() else []
        pins = ["pytest==9.1.1", "coverage==7.13.1"]
        pip = [sys.executable, "-m", "pip", "--python", str(python), "install", "-q"]
        if sh([*pip, *source, *pins], check=False) != 0:
            shutil.rmtree(venv, ignore_errors=True)
            return None
    return str(python)


def save_environment(name: str = "environment.json") -> dict[str, object]:
    """Host facts and the sandbox isolation report, saved with every result."""
    from rlvr_testgen.sandbox.process import ProcessExecutor

    report: dict[str, object] = {
        "python": sys.version,
        "sandbox": ProcessExecutor().isolation_report(),
        "cpu_count": os.cpu_count(),
        "euid": os.geteuid(),  # type: ignore[attr-defined,unused-ignore]
    }
    try:
        report["nvidia_smi"] = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
    except OSError:
        report["nvidia_smi"] = None
    (OUT / name).write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(json.dumps(report, indent=2))
    return report
