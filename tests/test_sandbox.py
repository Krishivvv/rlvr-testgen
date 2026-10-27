"""Sandbox tests.

Split deliberately. Classification and archive packing are pure and run
anywhere - CI, Kaggle, a laptop with no daemon. Only the isolation guarantees
need Docker, and those carry the `docker` marker.

The adversarial cases are the point of this file. An untested safety mechanism
is not a safety mechanism.
"""

import os
import textwrap
import time

import pytest

from rlvr_testgen.sandbox.executor import (
    LABEL_KEY,
    SandboxExecutor,
    _tar_bytes,
    daemon_available,
    pytest_command,
)
from rlvr_testgen.sandbox.result import Status, classify

DAEMON_UP = daemon_available()
requires_docker = pytest.mark.skipif(
    not DAEMON_UP or os.environ.get("RLVR_SANDBOX_BACKEND", "docker") != "docker",
    reason="Docker daemon not reachable, or another sandbox backend selected",
)


def src(code: str) -> str:
    return textwrap.dedent(code).lstrip()


# ---------------------------------------------------------------------------
# Pure classification - no Docker
# ---------------------------------------------------------------------------


class TestClassify:
    def test_clean_pass(self) -> None:
        assert classify(exit_code=0)[0] is Status.SUCCESS

    def test_tests_failed(self) -> None:
        assert classify(exit_code=1)[0] is Status.TEST_FAILURE

    def test_zero_tests_collected(self) -> None:
        assert classify(exit_code=5)[0] is Status.COLLECTION_ERROR

    def test_syntax_error_during_collection(self) -> None:
        status, detail = classify(exit_code=2, stderr="E   SyntaxError: invalid syntax")
        assert status is Status.SYNTAX_ERROR
        assert "SyntaxError" in detail

    def test_collection_error_without_syntax_marker(self) -> None:
        status, _ = classify(exit_code=2, stderr="ModuleNotFoundError: no module named 'q'")
        assert status is Status.COLLECTION_ERROR

    def test_syntax_marker_ignored_once_tests_actually_ran(self) -> None:
        """A failing assertion that mentions SyntaxError is still TEST_FAILURE.

        Exit code decides first; text matching only disambiguates within the
        collection-failure codes. Getting this backwards would misclassify
        ordinary failures as syntax errors and skew the reward.
        """
        status, _ = classify(exit_code=1, stdout="assert 'SyntaxError' in message")
        assert status is Status.TEST_FAILURE

    def test_in_container_timeout_exit_code(self) -> None:
        assert classify(exit_code=124)[0] is Status.TIMEOUT

    def test_client_side_timeout(self) -> None:
        assert classify(exit_code=None, timed_out=True)[0] is Status.TIMEOUT

    def test_oom_wins_over_shared_exit_code(self) -> None:
        """137 is produced by both OOM and our own kill; OOMKilled decides."""
        status, detail = classify(exit_code=137, oom_killed=True)
        assert status is Status.RESOURCE_EXCEEDED
        assert "OOM" in detail

    def test_oom_wins_even_when_timed_out(self) -> None:
        status, _ = classify(exit_code=137, timed_out=True, oom_killed=True)
        assert status is Status.RESOURCE_EXCEEDED

    def test_signal_kill_without_oom(self) -> None:
        assert classify(exit_code=137)[0] is Status.RESOURCE_EXCEEDED

    def test_usage_error_is_a_harness_failure(self) -> None:
        status, _ = classify(exit_code=4)
        assert status is Status.SANDBOX_ERROR
        assert status.is_harness_failure

    def test_missing_exit_code_is_a_harness_failure(self) -> None:
        assert classify(exit_code=None)[0] is Status.SANDBOX_ERROR

    def test_ordinary_failures_are_not_harness_failures(self) -> None:
        for status in (Status.TEST_FAILURE, Status.SYNTAX_ERROR, Status.TIMEOUT):
            assert not status.is_harness_failure


# ---------------------------------------------------------------------------
# Archive packing - no Docker
# ---------------------------------------------------------------------------


class TestArchive:
    def test_rejects_absolute_path(self) -> None:
        with pytest.raises(ValueError, match="unsafe"):
            _tar_bytes({"/etc/passwd": "x"})

    def test_rejects_parent_traversal(self) -> None:
        with pytest.raises(ValueError, match="unsafe"):
            _tar_bytes({"../../escape.py": "x"})

    def test_rejects_empty_file_set(self) -> None:
        with pytest.raises(ValueError, match="no source files"):
            _tar_bytes({})

    def test_is_deterministic(self) -> None:
        """Identical inputs must give identical bytes, for Day 8 caching."""
        assert _tar_bytes({"t.py": "print(1)"}) == _tar_bytes({"t.py": "print(1)"})


def test_unsafe_path_is_rejected_before_touching_the_daemon() -> None:
    """Runs with no Docker: validation happens before any client access."""
    result = SandboxExecutor().execute({"../escape.py": "x"}, ["true"], timeout=5)
    assert result.status is Status.SANDBOX_ERROR
    assert "unsafe" in result.detail


# ---------------------------------------------------------------------------
# Isolation guarantees - Docker required
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def executor():
    ex = SandboxExecutor()
    ex.reap_orphans()
    ex.ensure_image()
    yield ex
    ex.reap_orphans()
    ex.close()


@pytest.mark.docker
@requires_docker
class TestIsolation:
    def test_clean_pass(self, executor: SandboxExecutor) -> None:
        result = executor.execute(
            {"test_ok.py": src("def test_add():\n    assert 1 + 1 == 2\n")},
            pytest_command(),
            timeout=30,
        )
        assert result.status is Status.SUCCESS, result.stdout + result.stderr
        assert result.exit_code == 0

    def test_assertion_failure(self, executor: SandboxExecutor) -> None:
        result = executor.execute(
            {"test_bad.py": src("def test_add():\n    assert 1 + 1 == 3\n")},
            pytest_command(),
            timeout=30,
        )
        assert result.status is Status.TEST_FAILURE

    def test_syntax_error(self, executor: SandboxExecutor) -> None:
        result = executor.execute(
            {"test_syntax.py": src("def test_add(:\n    pass\n")},
            pytest_command(),
            timeout=30,
        )
        assert result.status is Status.SYNTAX_ERROR, result.stdout + result.stderr

    def test_infinite_loop_hits_the_timeout(self, executor: SandboxExecutor) -> None:
        started = time.perf_counter()
        result = executor.execute(
            {"test_loop.py": src("def test_spin():\n    while True:\n        pass\n")},
            pytest_command(),
            timeout=5,
        )
        elapsed = time.perf_counter() - started
        assert result.status is Status.TIMEOUT
        # Must be bounded by the in-container timeout plus grace, not by the
        # client-side backstop.
        assert elapsed < 25, f"timeout took {elapsed:.1f}s - escalation is too slow"

    def test_gradual_memory_bomb_is_oom_killed(self, executor: SandboxExecutor) -> None:
        """Growth in 10 MB steps forces a real cgroup OOM kill."""
        result = executor.execute(
            {
                "test_mem.py": src("""
                    def test_bomb():
                        blob = []
                        while True:
                            blob.append(bytearray(10 * 1024 * 1024))
                """)
            },
            pytest_command(),
            timeout=60,
        )
        assert result.status is Status.RESOURCE_EXCEEDED, result.stdout + result.stderr

    def test_single_huge_allocation_is_contained(self, executor: SandboxExecutor) -> None:
        """The roadmap's [0]*10**10 case.

        A single oversized request usually fails allocation cleanly and raises
        MemoryError, which pytest reports as a failing test - so the status is
        legitimately TEST_FAILURE rather than RESOURCE_EXCEEDED. The property
        that matters is containment: it must not succeed, and must not hang.
        """
        result = executor.execute(
            {"test_mem.py": src("def test_bomb():\n    x = [0] * (10 ** 10)\n    assert x\n")},
            pytest_command(),
            timeout=60,
        )
        assert result.status is not Status.SUCCESS
        assert result.status in (Status.RESOURCE_EXCEEDED, Status.TEST_FAILURE)

    def test_network_is_blocked(self, executor: SandboxExecutor) -> None:
        """With --network=none the connect must raise; otherwise it would pass."""
        result = executor.execute(
            {
                "test_net.py": src("""
                    import socket

                    def test_connect():
                        socket.create_connection(("1.1.1.1", 53), timeout=3)
                """)
            },
            pytest_command(),
            timeout=30,
        )
        assert result.status is not Status.SUCCESS
        assert result.status is Status.TEST_FAILURE, result.stdout + result.stderr

    def test_write_outside_tmp_is_blocked(self, executor: SandboxExecutor) -> None:
        result = executor.execute(
            {
                "test_write.py": src("""
                    from pathlib import Path

                    def test_write():
                        Path("/etc/pwned").write_text("owned")
                """)
            },
            pytest_command(),
            timeout=30,
        )
        assert result.status is Status.TEST_FAILURE, result.stdout + result.stderr

    # -- SRS FR-SX-10 cases added on 26 Oct 2026 ---------------------------
    #
    # FR-SX-10 names eight cases: unbounded recursion, unbounded loop,
    # unbounded memory, unbounded process creation, network connection, write
    # outside the working directory, read outside the working directory, and an
    # immediate interpreter exit. The four below were missing; the open-file cap
    # (FR-SX-03) is tested alongside them.

    def test_unbounded_recursion_is_contained(self, executor: SandboxExecutor) -> None:
        """Raising the recursion limit turns RecursionError into a C-stack crash.

        Either way the run must end, within the timeout, as a non-success that
        is attributed to the code rather than to the harness.
        """
        started = time.perf_counter()
        result = executor.execute(
            {
                "test_rec.py": src("""
                    import sys

                    def test_recurse():
                        sys.setrecursionlimit(10 ** 7)

                        def down(n):
                            return down(n + 1) + 1

                        down(0)
                """)
            },
            pytest_command(),
            timeout=30,
        )
        elapsed = time.perf_counter() - started
        assert result.status is not Status.SUCCESS
        assert not result.status.is_harness_failure, result.detail
        assert elapsed < 50

    def test_unbounded_process_creation_is_capped(self, executor: SandboxExecutor) -> None:
        """--pids-limit=64: process creation must fail long before 500."""
        result = executor.execute(
            {
                "test_fork.py": src("""
                    import subprocess

                    def test_spawn():
                        procs = [subprocess.Popen(["sleep", "30"]) for _ in range(500)]
                        assert len(procs) == 500
                """)
            },
            pytest_command(),
            timeout=30,
        )
        combined = result.stdout + result.stderr
        assert result.status in (Status.TEST_FAILURE, Status.RESOURCE_EXCEEDED), combined
        assert "BlockingIOError" in combined or "Resource temporarily unavailable" in combined

    def test_read_outside_the_working_directory_is_blocked(self, executor: SandboxExecutor) -> None:
        """Nothing of the host is visible, and privileged files are unreadable.

        Written so the test PASSES only if every containment property holds:
        the container sees no host mount, no Docker socket, no credentials,
        and only the files it was given in its working directory.
        """
        result = executor.execute(
            {
                "test_read.py": src("""
                    import os
                    from pathlib import Path

                    import pytest

                    def test_containment():
                        with pytest.raises(PermissionError):
                            Path("/etc/shadow").read_text()
                        for path in ("/mnt/c", "/host", "/var/run/docker.sock",
                                     "/run/desktop", "/root/.docker"):
                            assert not os.path.exists(path), path
                        assert sorted(os.listdir("/sandbox")) == ["test_read.py"]
                        with pytest.raises(PermissionError):
                            Path("/sandbox/new.txt").write_text("x")
                """)
            },
            pytest_command(),
            timeout=30,
        )
        assert result.status is Status.SUCCESS, result.stdout + result.stderr

    def test_immediate_interpreter_exit_is_not_success(self, executor: SandboxExecutor) -> None:
        """`os._exit(0)` at import time exits cleanly before anything is measured.

        With a completion marker the sandbox must not report SUCCESS, and the
        execution metric must award nothing.
        """
        from rlvr_testgen.metrics.execution import run_tests
        from rlvr_testgen.metrics.harness import MARKER

        files = {"run.py": src("import os\nos._exit(0)\nprint('###never###')\n")}
        raw = executor.execute(files, ["python", "run.py"], timeout=30, expect_marker=MARKER)
        assert raw.status is Status.COLLECTION_ERROR, raw
        assert "premature" in raw.detail

        metrics = run_tests(
            "import os\nos._exit(0)\n\ndef test_x():\n    assert f() == 1\n",
            "def f():\n    return 1\n",
            executor=executor,
            function_name="f",
        )
        assert metrics.status is not Status.SUCCESS
        assert metrics.score == 0.0
        assert not metrics.all_passed

    def test_open_file_descriptors_are_capped(self, executor: SandboxExecutor) -> None:
        """RLIMIT_NOFILE = 256 (FR-SX-03): the 300th open must fail."""
        result = executor.execute(
            {
                "test_fds.py": src("""
                    def test_leak():
                        handles = [open(f"/tmp/f{i}", "w") for i in range(300)]
                        assert len(handles) == 300
                """)
            },
            pytest_command(),
            timeout=30,
        )
        combined = result.stdout + result.stderr
        assert result.status is Status.TEST_FAILURE, combined
        assert "Too many open files" in combined

    def test_write_to_tmp_is_allowed(self, executor: SandboxExecutor) -> None:
        """Positive control: proves the test above fails for the right reason."""
        result = executor.execute(
            {
                "test_write.py": src("""
                    from pathlib import Path

                    def test_write():
                        p = Path("/tmp/ok.txt")
                        p.write_text("fine")
                        assert p.read_text() == "fine"
                """)
            },
            pytest_command(),
            timeout=30,
        )
        assert result.status is Status.SUCCESS, result.stdout + result.stderr

    def test_no_orphaned_containers_after_a_timeout(self, executor: SandboxExecutor) -> None:
        """The timeout path is where containers leak. Verify it explicitly."""
        executor.execute(
            {"test_loop.py": src("def test_spin():\n    while True:\n        pass\n")},
            pytest_command(),
            timeout=3,
        )
        stale = executor.client.containers.list(all=True, filters={"label": LABEL_KEY})
        assert stale == [], f"{len(stale)} container(s) leaked"

    def test_image_is_not_rebuilt_on_reuse(self, executor: SandboxExecutor) -> None:
        assert executor.ensure_image() is False
