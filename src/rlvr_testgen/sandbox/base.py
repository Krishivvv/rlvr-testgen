"""The executor interface every sandbox backend implements.

Two backends exist:

``docker`` (``executor.SandboxExecutor``)
    The default and the one every reported result so far was produced with:
    a disposable, network-less, read-only, resource-capped container.
``process`` (``process.ProcessExecutor``)
    For hosts that cannot run Docker - free hosted GPU notebooks (Colab,
    Kaggle) in particular. Process-level limits only: SRS assumption A1 admits
    it as *degraded* isolation, provided the degradation is recorded against
    every result obtained under it (``isolation_report``).

Everything that runs code (metrics, reward, verification) depends only on
this protocol, so the backend is a configuration choice.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from rlvr_testgen.sandbox.result import ExecutionResult


class Executor(Protocol):
    """Runs untrusted code and returns a structured result; never raises for code behaviour."""

    @property
    def backend(self) -> str: ...

    def execute(
        self,
        source_files: Mapping[str, str],
        command: Sequence[str],
        timeout: int = 30,
        *,
        expect_marker: str | None = None,
    ) -> ExecutionResult: ...

    def isolation_report(self) -> dict[str, Any]: ...

    def ensure_image(self) -> bool: ...

    def reap_orphans(self) -> int: ...

    def close(self) -> None: ...
