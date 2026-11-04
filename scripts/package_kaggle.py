"""Package the repository as a PRIVATE Kaggle dataset for the hosted-GPU kernels.

    python scripts/package_kaggle.py   # stdlib only; needs a python WITH pip (not the uv venv)
    kaggle datasets create -p dist/kaggle/dataset      # first time (private by default)
    kaggle datasets version -p dist/kaggle/dataset -m "<commit>"   # afterwards

Kaggle kernels cannot clone the private GitHub repository, so the code travels
as a dataset: every git-tracked file, the processed splits (which are
generated, not tracked) and ``SOURCE_REVISION.json`` - the commit it was built
from, which the evaluation manifest records in place of ``git rev-parse``
(there is no .git on Kaggle). A dirty working tree is recorded as dirty.

Nothing secret is packaged: only tracked files and data/processed/*.parquet.
"""

from __future__ import annotations

import argparse
import io
import json
import subprocess
import sys
import tarfile
from datetime import UTC, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ARCHIVE = "rlvr-testgen-src.tar.gz"


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=REPO, capture_output=True, text=True, check=True
    ).stdout


# The sandbox's in-process tools, pinned exactly as in docker/sandbox.Dockerfile, as
# pure-Python wheels so a kernel without internet can still install them.
WHEELS = (
    "pytest==9.1.1",
    "coverage==7.13.1",
    "pluggy",
    "iniconfig",
    "pygments",
    "packaging",
    "docker",
)


def _download_wheels(dest: Path) -> list[Path]:
    subprocess.run(
        [
            sys.executable, "-m", "pip", "download", "--no-deps", "--only-binary=:all:",
            "--platform", "any", "--implementation", "py", "--python-version", "3.11",
            "--abi", "none", "-d", str(dest), *WHEELS,
        ],
        check=True,
    )  # fmt: skip
    return sorted(dest.glob("*.whl"))


def package(out: Path, owner: str, slug: str) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    # A local cache (gitignored, under dist/) so packaging does not depend on
    # PyPI being reachable; delete it to refresh the pinned wheels.
    cache = REPO / "dist" / "kaggle" / "wheels"
    have = {w.name.split("-")[0].lower() for w in cache.glob("*.whl")}
    wanted = {r.split("==")[0].lower() for r in WHEELS}
    if wanted <= have:
        wheels = sorted(cache.glob("*.whl"))
    else:
        cache.mkdir(parents=True, exist_ok=True)
        wheels = _download_wheels(cache)
    files = [f for f in _git("ls-files", "-z").split("\0") if f]
    files += sorted(
        str(p.relative_to(REPO)).replace("\\", "/")
        for p in (REPO / "data" / "processed").glob("*.parquet")
    )
    revision = {
        "git_commit": _git("rev-parse", "HEAD").strip(),
        "git_dirty": bool(_git("status", "--porcelain").strip()),
        "packaged_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "files": len(files),
        "wheels": [w.name for w in wheels],
    }
    with tarfile.open(out / ARCHIVE, "w:gz") as tar:
        for name in files:
            path = REPO / name
            if path.is_file():
                tar.add(path, arcname=f"rlvr-testgen/{name}")
        for wheel in wheels:
            tar.add(wheel, arcname=f"rlvr-testgen/_wheels/{wheel.name}")
        blob = json.dumps(revision, indent=2).encode()
        info = tarfile.TarInfo("rlvr-testgen/SOURCE_REVISION.json")
        info.size = len(blob)
        tar.addfile(info, io.BytesIO(blob))
    (out / "dataset-metadata.json").write_text(
        json.dumps(
            {
                "title": "rlvr-testgen-code",
                "id": f"{owner}/{slug}",
                "licenses": [{"name": "other"}],
                "description": "Private code snapshot for the RLVR-TestGen Kaggle kernels.",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(revision, indent=2))
    return out / ARCHIVE


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=REPO / "dist" / "kaggle" / "dataset")
    parser.add_argument("--owner", default="krishivvv")
    parser.add_argument("--slug", default="rlvr-testgen-code")
    args = parser.parse_args(argv)
    archive = package(args.out, args.owner, args.slug)
    print(f"{archive} ({archive.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
