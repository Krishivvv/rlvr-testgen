"""Metric tests.

Split as elsewhere: the static checks are pure and run anywhere, the two
execution-backed metrics carry the `docker` marker.

Every expected value is hand-computed from a fixture small enough to verify by
eye, so a wrong metric shows up as a wrong number rather than as a vague
training failure weeks later.
"""

import pytest

from rlvr_testgen.metrics.coverage import measure_coverage
from rlvr_testgen.metrics.execution import run_tests
from rlvr_testgen.metrics.harness import build_files
from rlvr_testgen.metrics.validity import check_syntax
from rlvr_testgen.sandbox.base import Executor as SandboxExecutor
from rlvr_testgen.sandbox.factory import backend_available, make_executor
from rlvr_testgen.sandbox.result import Status

DAEMON_UP = backend_available()
requires_docker = pytest.mark.skipif(not DAEMON_UP, reason="sandbox backend not available")

# Three statements of branching, four branch arms. Small enough to count by eye.
CLASSIFY = """
def classify(n):
    if n < 0:
        return "negative"
    if n == 0:
        return "zero"
    return "positive"
"""

THOROUGH = """
def test_negative():
    assert classify(-5) == "negative"


def test_zero():
    assert classify(0) == "zero"


def test_positive():
    assert classify(7) == "positive"
"""

# Calls the function and checks nothing. This is the failure mode the whole
# project exists to detect.
HOLLOW = """
def test_it_runs():
    classify(7)
"""

FAILING = """
def test_wrong():
    assert classify(7) == "negative"
"""

BROKEN = "def test_oops(:\n    pass\n"


class TestValidity:
    def test_thorough_suite(self) -> None:
        result = check_syntax(THOROUGH, "classify")
        assert result.parses
        assert result.test_function_count == 3
        assert result.assertion_count == 3
        assert result.trivial_assertion_count == 0
        assert result.references_target
        assert result.score == 1.0

    def test_syntax_error_is_reported_not_raised(self) -> None:
        result = check_syntax(BROKEN, "classify")
        assert not result.parses
        assert result.score == 0.0
        assert result.syntax_error is not None

    def test_empty_string_parses_but_defines_nothing(self) -> None:
        """An empty module is valid Python. It is still worthless as a suite."""
        result = check_syntax("", "classify")
        assert result.parses
        assert result.score == 1.0
        assert result.test_function_count == 0
        assert not result.has_test_function

    def test_hollow_suite_has_no_assertions(self) -> None:
        result = check_syntax(HOLLOW, "classify")
        assert result.parses
        assert result.test_function_count == 1
        assert result.assertion_count == 0
        assert result.references_target

    @pytest.mark.parametrize(
        "source",
        ["def test_a():\n    assert True\n", "def test_b():\n    assert 1 == 1\n"],
    )
    def test_trivial_assertions_detected_structurally(self, source: str) -> None:
        """`assert True` and `assert 1 == 1` are the same defect.

        String matching would catch only the first, which is why this is done
        on the syntax tree.
        """
        result = check_syntax(source, "classify")
        assert result.assertion_count == 1
        assert result.trivial_assertion_count == 1

    def test_pytest_raises_counts_as_an_assertion(self) -> None:
        source = (
            "import pytest\n\n"
            "def test_raises():\n"
            "    with pytest.raises(ValueError):\n"
            "        classify(None)\n"
        )
        result = check_syntax(source, "classify")
        assert result.assertion_count == 1

    def test_wrong_target_is_not_referenced(self) -> None:
        assert not check_syntax(THOROUGH, "some_other_function").references_target


class TestHarness:
    def test_implementation_and_tests_are_separate_modules(self) -> None:
        files = build_files(CLASSIFY, THOROUGH, "classify")
        assert set(files) == {"target.py", "test_suite.py"}
        assert "def classify" in files["target.py"]
        assert "def classify" not in files["test_suite.py"]
        assert "from target import classify" in files["test_suite.py"]


@pytest.fixture(scope="module")
def executor():
    ex = make_executor()
    ex.reap_orphans()
    ex.ensure_image()
    yield ex
    ex.reap_orphans()
    ex.close()


@pytest.mark.docker
@requires_docker
class TestExecution:
    def test_thorough_suite_all_passes(self, executor: SandboxExecutor) -> None:
        result = run_tests(THOROUGH, CLASSIFY, executor=executor, function_name="classify")
        assert result.status is Status.SUCCESS, result.detail
        assert result.collected == 3
        assert result.passed == 3
        assert result.failed == 0
        assert result.all_passed
        assert result.score == 1.0

    def test_failing_suite_still_counts_as_having_run(self, executor: SandboxExecutor) -> None:
        """w2 asks whether it executed, not whether it passed. Those are
        different reward terms and must not be conflated."""
        result = run_tests(FAILING, CLASSIFY, executor=executor, function_name="classify")
        assert result.collected == 1
        assert result.failed == 1
        assert result.score == 1.0
        assert not result.all_passed

    def test_broken_code_scores_zero(self, executor: SandboxExecutor) -> None:
        result = run_tests(BROKEN, CLASSIFY, executor=executor, function_name="classify")
        assert result.score == 0.0
        assert not result.ran

    def test_empty_suite_collects_nothing(self, executor: SandboxExecutor) -> None:
        result = run_tests("", CLASSIFY, executor=executor, function_name="classify")
        assert result.collected == 0
        assert result.score == 0.0


@pytest.mark.docker
@requires_docker
class TestCoverage:
    def test_thorough_suite_reaches_every_branch(self, executor: SandboxExecutor) -> None:
        result = measure_coverage(THOROUGH, CLASSIFY, executor=executor, function_name="classify")
        assert result.status is Status.SUCCESS, result.detail
        assert result.total_branches == 4
        assert result.branch_coverage == 1.0
        assert result.uncovered_lines == ()

    def test_hollow_suite_still_scores_well(self, executor: SandboxExecutor) -> None:
        """The motivating result for this whole project.

        A suite that asserts nothing still reaches most of the function, so
        coverage rates it highly. Day 5's mutation score is what will rate it
        at zero, which is the gap the research question is about.
        """
        result = measure_coverage(HOLLOW, CLASSIFY, executor=executor, function_name="classify")
        assert result.status is Status.SUCCESS, result.detail
        assert result.statement_coverage >= 0.5
        assert result.branch_coverage < 1.0

    def test_broken_code_returns_zero_without_raising(self, executor: SandboxExecutor) -> None:
        result = measure_coverage(BROKEN, CLASSIFY, executor=executor, function_name="classify")
        assert result.score == 0.0
