"""Checkpointing and exact resumption (SRS M13, FR-CK-01 to FR-CK-07).

Free-tier GPU sessions end without warning (constraint C7), so a run longer
than one session exists only if it can resume *exactly*. A checkpoint here is a
directory written atomically (to a temporary name, then renamed) containing:

* ``state.json`` - step, configuration digest, timestamp, and the state of
  every random-number generator in use (Python, NumPy and PyTorch when
  present), so sampling continues as if the session had never ended;
* whatever the trainer saves through the ``save_artifacts`` callback - LoRA
  adapters, optimiser and scheduler state (FR-CK-01 lists them individually
  because partial checkpoints fail silently).

Resumption refuses a checkpoint written under a different configuration digest
(FR-CK-05): a run resumed under a changed reward is two experiments reported as
one.

This module has no hard dependency on PyTorch, so its guarantees are tested on
the CPU-only development machine.
"""

from __future__ import annotations

import base64
import json
import pickle
import random
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

STATE_FILE = "state.json"
_PREFIX = "step-"


class CheckpointMismatchError(RuntimeError):
    """The checkpoint was written under a different configuration."""


def _encode(obj: object) -> str:
    return base64.b64encode(pickle.dumps(obj)).decode("ascii")


def _decode(text: str) -> Any:
    # Only ever decodes data this module wrote into its own checkpoint dir.
    return pickle.loads(base64.b64decode(text.encode("ascii")))


def capture_rng_state() -> dict[str, str]:
    """Serialisable state of every RNG that is importable."""
    state = {"python": _encode(random.getstate())}
    try:
        import numpy as np

        state["numpy"] = _encode(np.random.get_state())
    except ImportError:
        pass
    try:
        import torch  # type: ignore[import-not-found]

        state["torch"] = _encode(torch.get_rng_state())
        if torch.cuda.is_available():
            state["torch_cuda"] = _encode(torch.cuda.get_rng_state_all())
    except ImportError:
        pass
    return state


def restore_rng_state(state: dict[str, str]) -> None:
    random.setstate(_decode(state["python"]))
    if "numpy" in state:
        import numpy as np

        np.random.set_state(_decode(state["numpy"]))
    if "torch" in state:
        import torch

        torch.set_rng_state(_decode(state["torch"]))
        if "torch_cuda" in state and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(_decode(state["torch_cuda"]))


@dataclass(frozen=True, slots=True)
class Checkpoint:
    path: Path
    step: int
    config_digest: str
    saved_at: str
    extra: dict[str, Any]
    rng: dict[str, str]


class CheckpointManager:
    """Atomic, retained, digest-checked checkpoints in ``directory``.

    ``directory`` must be storage that outlives the session (Kaggle
    ``/kaggle/working`` synced to a dataset, or a mounted drive): a checkpoint
    inside the session shares its lifetime (SRS §4.8).
    """

    def __init__(self, directory: str | Path, *, keep_last: int = 3) -> None:
        self.directory = Path(directory)
        self.keep_last = keep_last

    def save(
        self,
        step: int,
        config_digest: str,
        *,
        save_artifacts: Callable[[Path], None] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> Path:
        started = time.perf_counter()
        self.directory.mkdir(parents=True, exist_ok=True)
        final = self.directory / f"{_PREFIX}{step:08d}"
        tmp = self.directory / f".tmp-{_PREFIX}{step:08d}-{int(time.time() * 1000)}"
        tmp.mkdir()
        try:
            if save_artifacts is not None:
                save_artifacts(tmp)
            state = {
                "step": step,
                "config_digest": config_digest,
                "saved_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "rng": capture_rng_state(),
                "extra": extra or {},
            }
            (tmp / STATE_FILE).write_text(json.dumps(state), encoding="utf-8")
            if final.exists():
                shutil.rmtree(final)
            tmp.rename(final)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        self._retain()
        state_seconds = time.perf_counter() - started
        (final / "write_seconds.txt").write_text(f"{state_seconds:.3f}\n", encoding="utf-8")
        return final

    def checkpoints(self) -> list[Path]:
        if not self.directory.is_dir():
            return []
        return sorted(
            p
            for p in self.directory.iterdir()
            if p.is_dir() and p.name.startswith(_PREFIX) and (p / STATE_FILE).is_file()
        )

    def latest(self) -> Checkpoint | None:
        found = self.checkpoints()
        return self.read(found[-1]) if found else None

    @staticmethod
    def read(path: Path) -> Checkpoint:
        state = json.loads((path / STATE_FILE).read_text(encoding="utf-8"))
        return Checkpoint(
            path=path,
            step=int(state["step"]),
            config_digest=str(state["config_digest"]),
            saved_at=str(state["saved_at"]),
            extra=dict(state.get("extra") or {}),
            rng=dict(state["rng"]),
        )

    def resume(self, config_digest: str, *, restore_rng: bool = True) -> Checkpoint | None:
        """Latest checkpoint for this configuration, with RNG restored.

        Raises :class:`CheckpointMismatchError` if the latest checkpoint was written
        under a different configuration (FR-CK-05).
        """
        latest = self.latest()
        if latest is None:
            return None
        if latest.config_digest != config_digest:
            msg = (
                f"checkpoint {latest.path.name} was written under configuration "
                f"{latest.config_digest[:12]}, not {config_digest[:12]}; an amended "
                "configuration is a new run, not a continuation"
            )
            raise CheckpointMismatchError(msg)
        if restore_rng:
            restore_rng_state(latest.rng)
        return latest

    def _retain(self) -> None:
        for old in self.checkpoints()[: -self.keep_last]:
            shutil.rmtree(old, ignore_errors=True)
