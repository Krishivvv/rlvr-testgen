"""Kaggle kernel launcher (pushed as the kernel's code file; runs ON Kaggle).

Unpacks the private code dataset (scripts/package_kaggle.py) into
/tmp/rlvr-testgen and runs one task from kaggle/tasks/. TASK and ARGS are
filled in per kernel by scripts/push_kaggle.py.
"""

import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

TASK = "__TASK__"
ARGS: list[str] = []  # __ARGS__
DEST = Path("/tmp/rlvr-testgen")


def unpack() -> Path:
    if DEST.exists():
        shutil.rmtree(DEST)
    archives = sorted(Path("/kaggle/input").rglob("rlvr-testgen-src.tar.gz"))
    if archives:
        with tarfile.open(archives[0]) as tar:
            try:
                tar.extractall(DEST.parent, filter="data")
            except TypeError:  # Python without extraction filters; our own archive
                tar.extractall(DEST.parent)
        return DEST
    # Kaggle sometimes unpacks archives itself.
    stamps = sorted(Path("/kaggle/input").rglob("rlvr-testgen/SOURCE_REVISION.json"))
    if stamps:
        shutil.copytree(stamps[0].parent, DEST)
        return DEST
    raise SystemExit("code dataset not attached: no rlvr-testgen-src.tar.gz under /kaggle/input")


repo = unpack()
print(f"unpacked to {repo}; running kaggle/tasks/{TASK}.py {' '.join(ARGS)}", flush=True)
task = repo / "kaggle" / "tasks" / f"{TASK}.py"
raise SystemExit(subprocess.call([sys.executable, str(task), *ARGS], cwd=task.parent))
