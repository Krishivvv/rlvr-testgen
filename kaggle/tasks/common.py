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
    if extra_packages:
        sh([sys.executable, "-m", "pip", "install", "-q", *extra_packages])
    env = {
        **os.environ,
        "PYTHONPATH": str(REPO / "src") + os.pathsep + os.environ.get("PYTHONPATH", ""),
        "RLVR_SANDBOX_BACKEND": "process",
    }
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
