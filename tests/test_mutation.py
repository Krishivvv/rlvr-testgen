"""Mutation engine tests.

Generation is pure and runs anywhere. Scoring needs the sandbox and carries the
`docker` marker.
"""

import ast

import pytest

from rlvr_testgen.metrics.mutation import MutationEngine
from rlvr_testgen.metrics.operators import (
    OPERATORS,
    ArithmeticOperatorReplacement,
    BooleanNegation,
    BoundaryMutation,
    ConstantReplacement,
    RelationalOperatorReplacement,
    ReturnValueMutation,
)
from rlvr_testgen.sandbox.executor import SandboxExecutor, daemon_available

DAEMON_UP = daemon_available()
requires_docker = pytest.mark.skipif(not DAEMON_UP, reason="Docker daemon not reachable")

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

# Calls the function, checks nothing. Passes against every mutant.
HOLLOW = """
def test_it_runs():
    classify(7)
"""

WRONG = """
def test_wrong():
    assert classify(7) == "negative"
"""


class TestGeneration:
    def test_produces_mutants(self) -> None:
        mutants = MutationEngine().generate_mutants(CLASSIFY)
        assert mutants
        for mutant in mutants:
            ast.parse(mutant.source)  # every mutant must be valid Python

    def test_no_mutant_equals_the_original(self) -> None:
        original = ast.unparse(ast.parse(CLASSIFY))
        for mutant in MutationEngine().generate_mutants(CLASSIFY):
            assert mutant.source != original

    def test_mutants_are_deduplicated(self) -> None:
        sources = [m.source for m in MutationEngine().generate_mutants(CLASSIFY)]
        assert len(sources) == len(set(sources))

    def test_generation_is_deterministic(self) -> None:
        """No seed anywhere - the same input must give byte-identical output."""
        first = MutationEngine().generate_mutants(CLASSIFY)
        second = MutationEngine().generate_mutants(CLASSIFY)
        assert [(m.id, m.operator, m.source) for m in first] == [
            (m.id, m.operator, m.source) for m in second
        ]

    def test_respects_the_cap(self) -> None:
        assert len(MutationEngine().generate_mutants(CLASSIFY, max_mutants=3)) == 3

    def test_cap_spreads_across_operators(self) -> None:
        """Truncating a flat list would over-represent the first operator."""
        mutants = MutationEngine().generate_mutants(CLASSIFY, max_mutants=4)
        assert len({m.operator for m in mutants}) >= 2

    def test_broken_source_yields_nothing(self) -> None:
        assert MutationEngine().generate_mutants("def broken(:\n") == []

    def test_every_mutant_changes_exactly_one_thing(self) -> None:
        """Two changes would make a kill unattributable to either one."""
        original = ast.unparse(ast.parse(CLASSIFY)).splitlines()
        for mutant in MutationEngine().generate_mutants(CLASSIFY):
            mutated = mutant.source.splitlines()
            if len(mutated) != len(original):
                continue
            differing = sum(1 for a, b in zip(original, mutated, strict=True) if a != b)
            assert differing == 1, f"{mutant.operator} changed {differing} lines"


class TestOperators:
    @pytest.mark.parametrize(
        ("operator", "source", "expected"),
        [
            (ArithmeticOperatorReplacement, "def f(a, b):\n    return a + b\n", "a - b"),
            (RelationalOperatorReplacement, "def f(a):\n    return a < 1\n", "a <= 1"),
            (BoundaryMutation, "def f():\n    return 5\n", "return 6"),
            (ConstantReplacement, "def f():\n    return True\n", "return False"),
            (BooleanNegation, "def f(a):\n    if a:\n        return 1\n", "if not a"),
            (ReturnValueMutation, "def f():\n    return 42\n", "return None"),
        ],
    )
    def test_each_operator_makes_its_change(
        self, operator: type, source: str, expected: str
    ) -> None:
        tree = ast.parse(source)
        assert operator.site_count(tree) >= 1
        mutated = ast.unparse(operator(0).visit(ast.parse(source)))
        assert expected in mutated

    def test_booleans_are_not_treated_as_integers(self) -> None:
        """bool subclasses int; shifting True to 2 would be nonsense."""
        assert BoundaryMutation.site_count(ast.parse("def f():\n    return True\n")) == 0

    def test_bare_return_is_not_mutated(self) -> None:
        """`return` already yields None, so the mutant would equal the original."""
        assert ReturnValueMutation.site_count(ast.parse("def f():\n    return\n")) == 0

    def test_all_operators_are_registered(self) -> None:
        assert len(OPERATORS) == 6
        assert len({op.name for op in OPERATORS}) == 6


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
class TestScoring:
    def test_thorough_suite_catches_most_bugs(self, executor: SandboxExecutor) -> None:
        result = MutationEngine().compute_mutation_score(
            THOROUGH, CLASSIFY, executor=executor, function_name="classify"
        )
        assert result.reference_passed, result.detail
        assert result.killed > 0
        assert result.score >= 0.8, f"score {result.score:.2f}, survivors {result.surviving}"

    def test_hollow_suite_scores_exactly_zero(self, executor: SandboxExecutor) -> None:
        """The result the whole project rests on.

        This suite reaches most of the function, so coverage rates it highly.
        It asserts nothing, so it cannot detect a single planted bug.
        """
        result = MutationEngine().compute_mutation_score(
            HOLLOW, CLASSIFY, executor=executor, function_name="classify"
        )
        assert result.reference_passed, result.detail
        assert result.score == 0.0
        assert result.killed == 0
        assert result.survived > 0

    def test_suite_failing_on_the_original_is_refused(self, executor: SandboxExecutor) -> None:
        """A suite that fails on correct code would "kill" everything."""
        result = MutationEngine().compute_mutation_score(
            WRONG, CLASSIFY, executor=executor, function_name="classify"
        )
        assert not result.reference_passed
        assert result.score == 0.0
        assert "unmutated" in result.detail

    def test_broken_suite_returns_zero_without_raising(self, executor: SandboxExecutor) -> None:
        result = MutationEngine().compute_mutation_score(
            "def test_oops(:\n", CLASSIFY, executor=executor, function_name="classify"
        )
        assert result.score == 0.0
