"""Choose a sandbox backend by name: configuration, not code.

``RLVR_SANDBOX_BACKEND`` selects the default (``docker`` unless set). A run's
manifest records the backend and its isolation report, so a result obtained
under the degraded process backend can never be mistaken for a Docker one.
"""

from __future__ import annotations

import os
from typing import Final

from rlvr_testgen.sandbox.base import Executor

BACKENDS: Final = ("docker", "process")


def default_backend() -> str:
    backend = os.environ.get("RLVR_SANDBOX_BACKEND", "docker").strip().lower()
    if backend not in BACKENDS:
        msg = f"RLVR_SANDBOX_BACKEND={backend!r}; expected one of {BACKENDS}"
        raise ValueError(msg)
    return backend


def make_executor(backend: str | None = None) -> Executor:
    chosen = backend or default_backend()
    if chosen == "docker":
        from rlvr_testgen.sandbox.executor import SandboxExecutor

        return SandboxExecutor()
    if chosen == "process":
        from rlvr_testgen.sandbox.process import ProcessExecutor

        return ProcessExecutor()
    msg = f"unknown sandbox backend {chosen!r}; expected one of {BACKENDS}"
    raise ValueError(msg)


def backend_available(backend: str | None = None) -> bool:
    chosen = backend or default_backend()
    if chosen == "docker":
        from rlvr_testgen.sandbox.executor import daemon_available

        return daemon_available()
    return os.name == "posix"
