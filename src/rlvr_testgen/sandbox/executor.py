"""Hardened Docker execution of untrusted, model-generated code.

Every call into docker-py is confined to this module. docker-py ships no type
information, so `Any` enters here and stops here - the rest of the codebase
sees only the fully-typed `ExecutionResult`.
"""

from __future__ import annotations

import contextlib
import io
import logging
import tarfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import TracebackType
from typing import Any, Final

import requests.exceptions as requests_exc

# Imported from the module that defines them rather than via docker/__init__.py:
# those are implicit re-exports, which mypy strict (no_implicit_reexport)
# correctly refuses to see through.
from docker.client import DockerClient
from docker.errors import DockerException, ImageNotFound
from docker.types import Mount, Ulimit

from rlvr_testgen.sandbox.result import ExecutionResult

logger = logging.getLogger(__name__)

# Stamped on every container so orphans from a crashed run can be swept.
LABEL_KEY: Final = "com.rlvr-testgen.sandbox"

DEFAULT_IMAGE_TAG: Final = "rlvr-testgen-sandbox:latest"
DOCKERFILE_NAME: Final = "sandbox.Dockerfile"

# src/rlvr_testgen/sandbox/executor.py -> repository root
_REPO_ROOT: Final = Path(__file__).resolve().parents[3]
DEFAULT_DOCKERFILE_DIR: Final = _REPO_ROOT / "docker"


@dataclass(frozen=True, slots=True)
class SandboxConfig:
    """Resource and isolation limits. Every field is a security control."""

    image: str = DEFAULT_IMAGE_TAG
    memory_limit: str = "512m"
    pids_limit: int = 64
    # Open file descriptors (RLIMIT_NOFILE), SRS FR-SX-03 and Appendix B. A
    # descriptor leak is otherwise bounded only by the kernel-wide limit.
    nofile_limit: int = 256
    cpus: float = 1.0
    tmpfs_size: str = "64m"
    workdir: str = "/sandbox"
    user: str = "sandbox"

    # Cap log reads: a runaway print loop should not be able to exhaust host
    # memory through the log pipe.
    log_tail: int = 2000

    # Grace given to in-container `timeout` before it escalates TERM to KILL.
    kill_grace_seconds: int = 5

    # Extra slack on the client-side wait, which is only a backstop.
    client_grace_seconds: int = 10


class SandboxExecutor:
    """Runs untrusted code in a locked-down, disposable container.

    The daemon connection is established lazily, so importing this module and
    constructing an executor never require Docker to be running.
    """

    backend: Final = "docker"

    def __init__(
        self,
        config: SandboxConfig | None = None,
        client: Any | None = None,
    ) -> None:
        self.config = config or SandboxConfig()
        self._client: Any | None = client

    # -- lifecycle ---------------------------------------------------------

    @property
    def client(self) -> Any:
        if self._client is None:
            self._client = DockerClient.from_env()
        return self._client

    def close(self) -> None:
        if self._client is not None:
            with contextlib.suppress(DockerException, OSError):
                self._client.close()
            self._client = None

    def __enter__(self) -> SandboxExecutor:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def isolation_report(self) -> dict[str, Any]:
        """What this backend isolates; recorded against every result."""
        return {
            "backend": self.backend,
            "degraded": False,
            "network_isolated": True,
            "filesystem": "read-only root, tmpfs /tmp, per-container volume",
            "memory_limit": self.config.memory_limit,
            "pids_limit": self.config.pids_limit,
            "nofile_limit": self.config.nofile_limit,
            "user": self.config.user,
        }

    # -- image -------------------------------------------------------------

    def ensure_image(
        self,
        *,
        force_rebuild: bool = False,
        dockerfile_dir: Path | None = None,
    ) -> bool:
        """Build the sandbox image if it is missing. True if a build ran.

        Never called per execution: rebuilding for every invocation is the
        single biggest throughput mistake available in this component.
        """
        if not force_rebuild:
            try:
                self.client.images.get(self.config.image)
                return False
            except ImageNotFound:
                pass

        directory = dockerfile_dir or DEFAULT_DOCKERFILE_DIR
        if not (directory / DOCKERFILE_NAME).is_file():
            msg = f"{DOCKERFILE_NAME} not found in {directory}"
            raise FileNotFoundError(msg)

        logger.info("building sandbox image %s from %s", self.config.image, directory)
        self.client.images.build(
            path=str(directory),
            dockerfile=DOCKERFILE_NAME,
            tag=self.config.image,
            rm=True,
            forcerm=True,
        )
        return True

    # -- execution ---------------------------------------------------------

    def execute(
        self,
        source_files: Mapping[str, str],
        command: Sequence[str],
        timeout: int = 30,
        *,
        expect_marker: str | None = None,
    ) -> ExecutionResult:
        """Write `source_files` into a fresh container and run `command`.

        Returns a structured result for every outcome. The only way this raises
        is a bug in this method itself; malformed input, hostile code, daemon
        failures and timeouts all come back as an ExecutionResult.

        ``expect_marker`` closes the "immediate interpreter exit" hole (SRS
        FR-SX-10). Generated code can call ``os._exit(0)`` and make the process
        exit cleanly before anything was measured; exit status 0 alone would
        then read as SUCCESS. When a runner promises to print a marker on
        completion, a zero exit without that marker is reclassified as a
        collection error rather than trusted.
        """
        started = time.perf_counter()
        container: Any | None = None
        try:
            archive = _tar_bytes(source_files)
            wrapped = self._wrap_with_timeout(command, timeout)

            container = self.client.containers.create(
                self.config.image,
                command=wrapped,
                **self._host_config(),
            )
            # Written while the container is created but not started, so the
            # read-only root filesystem does not block the copy.
            container.put_archive(self.config.workdir, archive)
            container.start()

            exit_code, timed_out = self._await_exit(container, timeout)
            # Logs and state must be read before the finally block removes the
            # container - afterwards they are gone.
            stdout, stderr = self._read_logs(container)
            oom_killed = self._oom_killed(container)

            result = ExecutionResult.from_container(
                exit_code=exit_code,
                stdout=stdout,
                stderr=stderr,
                duration_s=time.perf_counter() - started,
                timed_out=timed_out,
                oom_killed=oom_killed,
            )
            if expect_marker is not None and result.ok and expect_marker not in stdout:
                return result.premature_exit()
            return result
        except (DockerException, requests_exc.RequestException, OSError, ValueError) as exc:
            return ExecutionResult.sandbox_error(
                f"{type(exc).__name__}: {exc}",
                duration_s=time.perf_counter() - started,
            )
        finally:
            if container is not None:
                _destroy(container)

    def _await_exit(self, container: Any, timeout: int) -> tuple[int | None, bool]:
        """Wait for exit. Returns (exit_code, client_side_timeout).

        The in-container `timeout` should always fire first and yield exit 124.
        This client-side deadline exists only for a wedged or unreachable
        daemon, and when it fires the container must be killed explicitly -
        docker-py's wait timeout does not stop anything by itself.
        """
        deadline = timeout + self.config.kill_grace_seconds + self.config.client_grace_seconds
        try:
            payload = container.wait(timeout=deadline)
        except (requests_exc.ReadTimeout, requests_exc.ConnectionError):
            _safe_kill(container)
            return None, True

        code = payload.get("StatusCode") if isinstance(payload, dict) else None
        return (int(code) if code is not None else None), False

    def _read_logs(self, container: Any) -> tuple[str, str]:
        try:
            out = container.logs(stdout=True, stderr=False, tail=self.config.log_tail)
            err = container.logs(stdout=False, stderr=True, tail=self.config.log_tail)
        except (DockerException, requests_exc.RequestException, OSError):
            return "", ""
        return _decode(out), _decode(err)

    def _oom_killed(self, container: Any) -> bool:
        """Read the OOMKilled flag.

        Exit code 137 alone cannot distinguish an OOM kill from our own kill;
        only container state can.
        """
        try:
            container.reload()
        except (DockerException, requests_exc.RequestException, OSError):
            return False
        state = container.attrs.get("State") or {}
        return bool(state.get("OOMKilled", False))

    def _wrap_with_timeout(self, command: Sequence[str], timeout: int) -> list[str]:
        """Enforce the timeout inside the container.

        GNU timeout exits 124 on expiry, which is unambiguous and race-free.
        --kill-after escalates to SIGKILL for code that traps SIGTERM. This
        also survives the host process being killed mid-run, which no
        client-side timeout can.
        """
        if timeout <= 0:
            msg = f"timeout must be positive, got {timeout}"
            raise ValueError(msg)
        return [
            "timeout",
            "--signal=TERM",
            f"--kill-after={self.config.kill_grace_seconds}s",
            f"{timeout}s",
            *command,
        ]

    def _host_config(self) -> dict[str, Any]:
        return {
            "detach": True,
            # No DNS, no sockets, no exfiltration.
            "network_mode": "none",
            "read_only": True,
            "tmpfs": {"/tmp": f"rw,noexec,nosuid,size={self.config.tmpfs_size}"},
            # Sources land in a per-container anonymous volume, NOT the rootfs.
            #
            # Verified empirically against Docker 29.3.1: the daemon's archive
            # endpoint rejects put_archive outright whenever ReadonlyRootfs is
            # set - "container rootfs is marked read-only" - and a tmpfs target
            # does not exempt it, before or after start. Only a genuine volume
            # is accepted. So this mount is what lets the sandbox keep a
            # read-only root filesystem at all; it is a security control, not a
            # convenience. Removed with the container via remove(v=True).
            "mounts": [Mount(target=self.config.workdir, source=None, type="volume")],
            "mem_limit": self.config.memory_limit,
            # Equal to mem_limit means no swap allowance. Without this the
            # memory bomb swaps instead of being OOM-killed, and surfaces as a
            # TIMEOUT - the wrong classification for the wrong reason.
            "memswap_limit": self.config.memory_limit,
            "pids_limit": self.config.pids_limit,
            "ulimits": [
                Ulimit(
                    name="nofile",
                    soft=self.config.nofile_limit,
                    hard=self.config.nofile_limit,
                )
            ],
            "nano_cpus": int(self.config.cpus * 1_000_000_000),
            "cap_drop": ["ALL"],
            "security_opt": ["no-new-privileges"],
            "user": self.config.user,
            "working_dir": self.config.workdir,
            "labels": {LABEL_KEY: "1"},
            # The in-container runner may SIGKILL every other process before it
            # writes its report: inside a private PID namespace that is safe.
            "environment": {
                "RLVR_SANDBOX_KILL_SCOPE": "container",
                "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            },
            # Explicit removal instead: auto_remove races with reading logs and
            # exit status, and fails intermittently under load.
            "auto_remove": False,
        }

    # -- housekeeping ------------------------------------------------------

    def reap_orphans(self) -> int:
        """Force-remove every container this project ever labelled.

        Call at start-up. A previous run killed at the wrong moment leaves
        containers holding memory, and on this hardware that matters.
        """
        try:
            stale = self.client.containers.list(all=True, filters={"label": LABEL_KEY})
        except (DockerException, requests_exc.RequestException, OSError):
            return 0
        return sum(1 for container in stale if _destroy(container))


def pytest_command(targets: Sequence[str] = (".",), *, quiet: bool = True) -> list[str]:
    """Standard in-sandbox pytest invocation.

    `-p no:cacheprovider` is mandatory, not cosmetic: the root filesystem is
    read-only and pytest would otherwise abort trying to create .pytest_cache
    in the working directory.
    """
    command = ["python", "-m", "pytest", "-p", "no:cacheprovider", "--tb=short"]
    if quiet:
        command.append("-q")
    command.extend(targets)
    return command


def daemon_available() -> bool:
    """True when a Docker daemon is reachable. Used to skip integration tests."""
    try:
        client = DockerClient.from_env()
    except (DockerException, requests_exc.RequestException, OSError):
        return False
    try:
        return bool(client.ping())
    except (DockerException, requests_exc.RequestException, OSError):
        return False
    finally:
        with contextlib.suppress(DockerException, OSError):
            client.close()


def _destroy(container: Any) -> bool:
    """Kill and remove, swallowing every error.

    Cleanup must never raise. An exception here would propagate out of the
    `finally` block and mask the ExecutionResult being returned - turning a
    correct measurement into a crash.
    """
    _safe_kill(container)
    try:
        container.remove(force=True, v=True)
    except (DockerException, requests_exc.RequestException, OSError):
        logger.warning("could not remove container %s", getattr(container, "id", "?"))
        return False
    return True


def _safe_kill(container: Any) -> None:
    """Kill if still running. Already-exited and already-gone are both fine."""
    with contextlib.suppress(DockerException, requests_exc.RequestException, OSError):
        container.kill()


def _tar_bytes(files: Mapping[str, str]) -> bytes:
    """Pack source files into a deterministic in-memory tar for put_archive."""
    if not files:
        msg = "no source files supplied"
        raise ValueError(msg)

    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for name, content in sorted(files.items()):
            _reject_unsafe_path(name)
            payload = content.encode("utf-8")
            info = tarfile.TarInfo(name=name)
            info.size = len(payload)
            info.mode = 0o444
            info.mtime = 0  # deterministic archive bytes for identical inputs
            tar.addfile(info, io.BytesIO(payload))
    return buffer.getvalue()


def _reject_unsafe_path(name: str) -> None:
    """Refuse paths that would escape the working directory.

    These filenames are assembled by our own code today, but this is the
    component whose job is to assume nothing is trustworthy.
    """
    if not name or name.strip() != name:
        msg = f"unsafe source file path: {name!r}"
        raise ValueError(msg)
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts:
        msg = f"unsafe source file path: {name!r}"
        raise ValueError(msg)


def _decode(raw: bytes | str) -> str:
    if isinstance(raw, str):
        return raw
    return raw.decode("utf-8", errors="replace")
