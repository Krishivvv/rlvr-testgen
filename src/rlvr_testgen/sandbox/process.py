"""Process-level sandbox for hosts without Docker (SRS assumption A1, NFR-PT-04).

Free hosted GPU notebooks (Colab, Kaggle) cannot run Docker, yet GRPO must
compute the reward in the same session as training. This backend gives the
strongest isolation available there and REPORTS what it could not provide;
results obtained under it are degraded-isolation results by definition.

Per invocation, on Linux:

* a private directory: the sources are written read-only, and a separate
  scratch directory becomes ``TMPDIR`` and ``HOME``;
* when started as root (as on Colab), the code runs as an unprivileged user
  (``nobody`` by default), so it cannot write outside its scratch directory,
  cannot read root-only files, and is subject to the process-count limit;
* resource limits: address space, processes, open files, file size, CPU
  seconds, no core dumps;
* a new session, so the whole process group can be killed;
* a private network namespace when the kernel permits it - probed once and
  recorded; when it is refused, networking is NOT isolated and the report
  says so;
* after the run, every process of the sandbox user is killed and the
  directory removed.

What it cannot give, recorded in ``isolation_report``: a read-only view of the
rest of the filesystem (world-readable files remain readable), kernel-level
memory accounting (a memory bomb is stopped by ``RLIMIT_AS`` as a
``MemoryError`` rather than by an OOM kill), and - when not root - user
separation and process-count limits.

Windows has no ``resource`` module and no ``fork``: there, every call returns
a SANDBOX_ERROR rather than running code without a boundary (constraint C2).
"""

from __future__ import annotations

import contextlib
import ctypes
import ctypes.util
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Final

from rlvr_testgen.sandbox.result import ExecutionResult

_CLONE_NEWNET: Final = 0x40000000
_IS_POSIX: Final = os.name == "posix"


@dataclass(frozen=True, slots=True)
class ProcessSandboxConfig:
    """Limits for the process backend. Every field is a security control."""

    memory_limit_mb: int = 1024
    pids_limit: int = 64
    nofile_limit: int = 256
    fsize_limit_mb: int = 64
    output_limit_bytes: int = 1 << 20
    run_as_user: str = "nobody"
    isolate_network: bool = True
    # A clean interpreter (e.g. a venv holding only pytest + coverage, like the
    # Docker image) keeps the host's packages - and their pytest plugins - out.
    python: str = field(
        default_factory=lambda: os.environ.get("RLVR_SANDBOX_PYTHON", sys.executable)
    )
    kill_grace_seconds: int = 2


def _libc() -> Any:
    name = ctypes.util.find_library("c") or "libc.so.6"
    return ctypes.CDLL(name, use_errno=True)


def _unshare_net() -> bool:
    """Enter a fresh network namespace. True on success."""
    try:
        return int(_libc().unshare(_CLONE_NEWNET)) == 0
    except (OSError, AttributeError):
        return False


class ProcessExecutor:
    """Runs untrusted code under process-level limits. Linux only."""

    backend: Final = "process"

    def __init__(self, config: ProcessSandboxConfig | None = None) -> None:
        self.config = config or ProcessSandboxConfig()
        self._uid: int | None = None
        self._gid: int | None = None
        self._network: bool | None = None
        self._uid, self._gid = _unprivileged_identity(self.config.run_as_user)

    # -- capability probing ---------------------------------------------------

    @property
    def drops_privileges(self) -> bool:
        return self._uid is not None

    def network_isolated(self) -> bool:
        """Probe once whether a private network namespace can be created."""
        if self._network is None:
            if not (_IS_POSIX and self.config.isolate_network):
                self._network = False
            else:
                probe = subprocess.run(
                    [self.config.python, "-c", "import socket; socket.gethostname()"],
                    preexec_fn=lambda: os._exit(0 if _unshare_net() else 3),
                    capture_output=True,
                    timeout=30,
                    check=False,
                )
                self._network = probe.returncode == 0
        return self._network

    def isolation_report(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "degraded": True,
            "platform": sys.platform,
            "network_isolated": self.network_isolated() if _IS_POSIX else False,
            "runs_as_unprivileged_user": self.drops_privileges,
            "user": self.config.run_as_user if self.drops_privileges else "same as host process",
            "process_limit_enforced": self.drops_privileges,
            "memory_limit_mb": self.config.memory_limit_mb,
            "nofile_limit": self.config.nofile_limit,
            "filesystem": (
                "private scratch dir; world-readable host files remain readable"
                + ("; writes outside scratch blocked" if self.drops_privileges else "")
            ),
            "kill_scope": "uid" if self.drops_privileges else "process group",
            "python": self.config.python,
        }

    # -- compatibility with the Docker backend's lifecycle ----------------------

    def ensure_image(self) -> bool:
        return False

    def reap_orphans(self) -> int:
        return self._kill_user_processes() if self.drops_privileges else 0

    def close(self) -> None:
        return None

    def __enter__(self) -> ProcessExecutor:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- execution --------------------------------------------------------------

    def execute(
        self,
        source_files: Mapping[str, str],
        command: Sequence[str],
        timeout: int = 30,
        *,
        expect_marker: str | None = None,
    ) -> ExecutionResult:
        started = time.perf_counter()
        if not _IS_POSIX:
            return ExecutionResult.sandbox_error(
                "the process sandbox needs Linux (resource limits and fork); "
                "refusing to run untrusted code without a boundary"
            )
        if timeout <= 0:
            return ExecutionResult.sandbox_error(f"timeout must be positive, got {timeout}")
        root = Path(tempfile.mkdtemp(prefix="rlvr-sbx-"))
        try:
            workdir, scratch = self._prepare(root, source_files)
            argv = [self.config.python if part == "python" else part for part in command]
            stdout_path, stderr_path = root / "stdout", root / "stderr"
            with stdout_path.open("wb") as out, stderr_path.open("wb") as err:
                process = subprocess.Popen(
                    argv,
                    cwd=workdir,
                    env=self._environment(scratch),
                    stdin=subprocess.DEVNULL,
                    stdout=out,
                    stderr=err,
                    preexec_fn=self._preexec(timeout),
                    close_fds=True,
                )
                timed_out = False
                try:
                    process.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    self._kill(process.pid)
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        process.wait(timeout=self.config.kill_grace_seconds + 5)
            self._kill(process.pid)
            code = process.returncode
            exit_code = None if code is None else (128 - code if code < 0 else code)
            result = ExecutionResult.from_container(
                exit_code=None if timed_out else exit_code,
                stdout=_tail(stdout_path, self.config.output_limit_bytes),
                stderr=_tail(stderr_path, self.config.output_limit_bytes),
                duration_s=time.perf_counter() - started,
                timed_out=timed_out,
            )
            if expect_marker is not None and result.ok and expect_marker not in result.stdout:
                return result.premature_exit()
            return result
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            return ExecutionResult.sandbox_error(
                f"{type(exc).__name__}: {exc}", duration_s=time.perf_counter() - started
            )
        finally:
            _remove(root)

    # -- helpers ----------------------------------------------------------------

    def _prepare(self, root: Path, files: Mapping[str, str]) -> tuple[Path, Path]:
        if not files:
            msg = "no source files supplied"
            raise ValueError(msg)
        workdir = root / "sandbox"
        scratch = root / "scratch"
        workdir.mkdir()
        scratch.mkdir()
        for name, content in sorted(files.items()):
            path = PurePosixPath(name)
            if not name or name.strip() != name or path.is_absolute() or ".." in path.parts:
                msg = f"unsafe source file path: {name!r}"
                raise ValueError(msg)
            target = workdir / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            target.chmod(0o444)
        workdir.chmod(0o555)
        root.chmod(0o711)
        if self._uid is not None and self._gid is not None:
            _chown(scratch, self._uid, self._gid)
        scratch.chmod(0o700)
        return workdir, scratch

    def _environment(self, scratch: Path) -> dict[str, str]:
        return {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(scratch),
            "TMPDIR": str(scratch),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1",
            "PYTHONNOUSERSITE": "1",
            "RLVR_SANDBOX_KILL_SCOPE": "uid" if self.drops_privileges else "group",
            # Only pytest's built-ins, as in the Docker image: a host with many
            # pytest plugins installed would otherwise load them in every run.
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            "LANG": "C.UTF-8",
        }

    def _preexec(self, timeout: int) -> Callable[[], None]:
        config = self.config
        uid, gid = self._uid, self._gid
        isolate = self.network_isolated()

        def setup() -> None:
            _child_setup(config, uid, gid, isolate, timeout)

        return setup

    def _kill(self, pid: int) -> None:
        _kill_group(pid)
        if self.drops_privileges:
            self._kill_user_processes()

    def _kill_user_processes(self) -> int:
        """SIGKILL every process owned by the sandbox user (escapes via setsid included)."""
        if self._uid is None:
            return 0
        killed = 0
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            try:
                status = (entry / "status").read_text()
            except OSError:
                continue
            for line in status.splitlines():
                if line.startswith("Uid:") and int(line.split()[1]) == self._uid:
                    if _kill_pid(int(entry.name)):
                        killed += 1
                    break
        return killed


if sys.platform != "win32":

    def _child_setup(
        config: ProcessSandboxConfig, uid: int | None, gid: int | None, isolate: bool, timeout: int
    ) -> None:
        """Runs in the child between fork and exec: limits, namespace, identity."""
        import resource

        os.setsid()
        if isolate:
            _unshare_net()
        mb = 1024 * 1024
        limits = [
            (resource.RLIMIT_AS, config.memory_limit_mb * mb),
            (resource.RLIMIT_NOFILE, config.nofile_limit),
            (resource.RLIMIT_FSIZE, config.fsize_limit_mb * mb),
            (resource.RLIMIT_CORE, 0),
            (resource.RLIMIT_CPU, timeout + 5),
        ]
        if uid is not None:
            limits.append((resource.RLIMIT_NPROC, config.pids_limit))
        for kind, value in limits:
            with contextlib.suppress(ValueError, OSError):
                resource.setrlimit(kind, (value, value))
        if uid is not None and gid is not None:
            os.setgroups([])
            os.setgid(gid)
            os.setuid(uid)

    def _kill_group(pid: int) -> None:
        with contextlib.suppress(OSError):
            os.killpg(pid, signal.SIGKILL)

    def _unprivileged_identity(name: str) -> tuple[int | None, int | None]:
        """(uid, gid) to drop to, when running as root and the user exists."""
        if os.geteuid() != 0:
            return None, None
        import pwd

        try:
            entry = pwd.getpwnam(name)
        except KeyError:
            return None, None
        return entry.pw_uid, entry.pw_gid

    def _chown(path: Path, uid: int, gid: int) -> None:
        os.chown(path, uid, gid)

    def _kill_pid(pid: int) -> bool:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            return False
        return True

else:

    def _child_setup(
        config: ProcessSandboxConfig, uid: int | None, gid: int | None, isolate: bool, timeout: int
    ) -> None:
        msg = "process sandbox requires Linux"
        raise OSError(msg)

    def _kill_group(pid: int) -> None:
        return None

    def _unprivileged_identity(name: str) -> tuple[int | None, int | None]:
        return None, None

    def _chown(path: Path, uid: int, gid: int) -> None:
        return None

    def _kill_pid(pid: int) -> bool:
        return False


def _tail(path: Path, limit: int) -> str:
    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            if size > limit:
                handle.seek(size - limit)
            return handle.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


def _remove(root: Path) -> None:
    for directory in (root, root / "sandbox", root / "scratch"):
        with contextlib.suppress(OSError):
            directory.chmod(0o755)
    shutil.rmtree(root, ignore_errors=True)
