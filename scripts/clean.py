"""Remove build artefacts and tooling caches.

Exists as a script rather than a `rm -rf` recipe in the Makefile because this
project moves between Windows (dev) and Linux (Docker sandbox, Kaggle), and
`make clean` should behave the same in both.
"""

from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Cache and build directories, removed wherever they appear.
CACHE_DIR_NAMES = frozenset(
    {
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        ".hypothesis",
        "htmlcov",
    }
)

# Top-level build output directories.
BUILD_DIRS = ("build", "dist")

# Loose files worth clearing.
FILE_GLOBS = ("**/*.pyc", "**/*.pyo", ".coverage", "coverage.xml")

# Never descend into these while scanning.
PRUNE = frozenset({".git", ".venv", "experiments", "data"})


def _iter_cache_dirs(root: Path) -> list[Path]:
    """Collect cache directories, skipping pruned subtrees."""
    found: list[Path] = []
    stack = [root]
    while stack:
        current = stack.pop()
        try:
            entries = list(current.iterdir())
        except (PermissionError, OSError):
            continue
        for entry in entries:
            if not entry.is_dir():
                continue
            if entry.name in CACHE_DIR_NAMES:
                found.append(entry)
            elif entry.name not in PRUNE:
                stack.append(entry)
    return found


def main() -> None:
    removed = 0

    for target in _iter_cache_dirs(ROOT):
        shutil.rmtree(target, ignore_errors=True)
        removed += 1

    for name in BUILD_DIRS:
        target = ROOT / name
        if target.is_dir():
            shutil.rmtree(target, ignore_errors=True)
            removed += 1

    for pattern in FILE_GLOBS:
        for path in ROOT.glob(pattern):
            if path.is_file():
                path.unlink(missing_ok=True)
                removed += 1

    print(f"clean: removed {removed} item(s)")


if __name__ == "__main__":
    main()
