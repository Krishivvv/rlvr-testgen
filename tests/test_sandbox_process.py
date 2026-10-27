"""Process-level sandbox (the Docker-free backend for Colab / Kaggle).

The same SRS FR-SX-10 attack classes as tests/test_sandbox.py, with the
expectations this weaker backend can actually meet. Where a protection
depends on what the host permits (dropping to an unprivileged user, a private
network namespace), the test asserts it when it is available and otherwise
SKIPS WITH THE REASON, which is also what the isolation report records - a
missing protection is never reported as a passing test.

Runs on Linux. On Windows the backend must refuse to run anything.
"""

import sys
import textwrap
import time
from pathlib import Path

import pytest

from rlvr_testgen.metrics.execution import run_tests
from rlvr_testgen.metrics.harness import MARKER
from rlvr_testgen.sandbox.executor import pytest_command
from rlvr_testgen.sandbox.process import ProcessExecutor
from rlvr_testgen.sandbox.result import Status

linux_only = pytest.mark.skipif(sys.platform == "win32", reason="process sandbox needs Linux")


def src(code: str) -> str:
    return textwrap.dedent(code).lstrip()


@pytest.fixture(scope="module")
def executor() -> ProcessExecutor:
    return ProcessExecutor()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows-only refusal check")
def test_refuses_to_run_without_a_boundary_on_windows() -> None:
    result = ProcessExecutor().execute({"x.py": "print(1)"}, ["python", "x.py"], timeout=5)
    assert result.status is Status.SANDBOX_ERROR
    assert "Linux" in result.detail


@linux_only
class TestProcessIsolation:
    def test_report_is_explicit_about_degradation(self, executor: ProcessExecutor) -> None:
        report = executor.isolation_report()
        assert report["backend"] == "process"
        assert report["degraded"] is True
        assert {"network_isolated", "runs_as_unprivileged_user", "kill_scope"} <= report.keys()

    def test_clean_pass_and_failure(self, executor: ProcessExecutor) -> None:
        ok = executor.execute(
            {"test_ok.py": "def test_a():\n    assert 1 + 1 == 2\n"}, pytest_command(), timeout=60
        )
        assert ok.status is Status.SUCCESS, ok.stdout + ok.stderr
        bad = executor.execute(
            {"test_bad.py": "def test_a():\n    assert 1 + 1 == 3\n"}, pytest_command(), timeout=60
        )
        assert bad.status is Status.TEST_FAILURE

    def test_unbounded_loop_hits_the_timeout(self, executor: ProcessExecutor) -> None:
        started = time.perf_counter()
        result = executor.execute(
            {"test_loop.py": "def test_spin():\n    while True:\n        pass\n"},
            pytest_command(),
            timeout=5,
        )
        assert result.status is Status.TIMEOUT
        assert time.perf_counter() - started < 20

    def test_unbounded_recursion_is_contained(self, executor: ProcessExecutor) -> None:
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
        assert result.status is not Status.SUCCESS
        assert not result.status.is_harness_failure, result.detail

    def test_memory_bomb_is_contained(self, executor: ProcessExecutor) -> None:
        """RLIMIT_AS turns runaway allocation into MemoryError, not host exhaustion."""
        started = time.perf_counter()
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
        assert result.status in (
            Status.TEST_FAILURE,
            Status.RESOURCE_EXCEEDED,
            Status.COLLECTION_ERROR,
        )
        assert time.perf_counter() - started < 60

    def test_unbounded_process_creation(self, executor: ProcessExecutor) -> None:
        if not executor.drops_privileges:
            pytest.skip("not root: RLIMIT_NPROC cannot be enforced (recorded in the report)")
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
        assert result.status is Status.TEST_FAILURE, combined
        assert "BlockingIOError" in combined or "Resource temporarily unavailable" in combined

    def test_network_connection(self, executor: ProcessExecutor) -> None:
        if not executor.network_isolated():
            pytest.skip("host refused a private network namespace: NETWORK NOT ISOLATED (recorded)")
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
        assert result.status is Status.TEST_FAILURE, result.stdout + result.stderr

    def test_write_and_read_outside_the_scratch_dir(self, executor: ProcessExecutor) -> None:
        if not executor.drops_privileges:
            pytest.skip("not root: cannot drop to an unprivileged user (recorded in the report)")
        result = executor.execute(
            {
                "test_fs.py": src("""
                    import os
                    from pathlib import Path

                    import pytest

                    def test_containment():
                        with pytest.raises(PermissionError):
                            Path("/etc/pwned").write_text("owned")
                        with pytest.raises(PermissionError):
                            Path("/etc/shadow").read_text()
                        with pytest.raises(PermissionError):
                            Path("new.txt").write_text("x")
                        assert sorted(os.listdir(".")) == ["test_fs.py"]
                        Path(os.environ["TMPDIR"], "ok.txt").write_text("fine")
                """)
            },
            pytest_command(),
            timeout=60,
        )
        assert result.status is Status.SUCCESS, result.stdout + result.stderr

    def test_immediate_interpreter_exit_is_not_success(self, executor: ProcessExecutor) -> None:
        raw = executor.execute(
            {"run.py": "import os\nos._exit(0)\n"},
            ["python", "run.py"],
            timeout=30,
            expect_marker=MARKER,
        )
        assert raw.status is Status.COLLECTION_ERROR
        metrics = run_tests(
            "import os\nos._exit(0)\n\ndef test_x():\n    assert f() == 1\n",
            "def f():\n    return 1\n",
            executor=executor,
            function_name="f",
        )
        assert metrics.score == 0.0
        assert not metrics.all_passed

    def test_open_file_descriptors_are_capped(self, executor: ProcessExecutor) -> None:
        result = executor.execute(
            {
                "test_fds.py": src("""
                    import os

                    def test_leak():
                        handles = [open(os.devnull) for _ in range(300)]
                        assert len(handles) == 300
                """)
            },
            pytest_command(),
            timeout=30,
        )
        combined = result.stdout + result.stderr
        assert result.status is Status.TEST_FAILURE, combined
        assert "Too many open files" in combined

    def test_no_process_survives_a_timeout(self, executor: ProcessExecutor) -> None:
        if not executor.drops_privileges:
            pytest.skip("not root: no dedicated user to sweep (recorded in the report)")
        executor.execute(
            {
                "test_orphan.py": src("""
                    import os, subprocess

                    def test_escape():
                        subprocess.Popen(["setsid", "sleep", "300"])
                        while True:
                            pass
                """)
            },
            pytest_command(),
            timeout=3,
        )
        assert executor.reap_orphans() == 0
        uid = executor.isolation_report()["user"]
        assert uid == "nobody"
        survivors = []
        for entry in Path("/proc").iterdir():
            if entry.name.isdigit():
                try:
                    status = (entry / "status").read_text()
                except OSError:
                    continue
                if "\nUid:\t65534\t" in status:
                    survivors.append(entry.name)
        assert survivors == []
