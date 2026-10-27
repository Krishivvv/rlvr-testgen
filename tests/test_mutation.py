"""Mutation engine tests.

Generation is pure and runs anywhere. Scoring needs the sandbox and carries the
`docker` marker.
"""

import ast

import pytest

from rlvr_testgen.metrics.mutation import (
    REFERENCE_ID,
    MutantCache,
    MutationEngine,
    implementation_digest,
    score_verdicts,
)
from rlvr_testgen.metrics.operators import (
    CATALOGUE_VERSION,
    LEGACY_OPERATORS,
    OPERATORS,
    ArithmeticOperatorReplacement,
    BoundaryMutation,
    ConditionNegation,
    ConstantReplacement,
    RelationalOperatorReplacement,
    ReturnValueMutation,
    StatementDeletion,
)
from rlvr_testgen.sandbox.base import Executor as SandboxExecutor
from rlvr_testgen.sandbox.factory import backend_available, make_executor
from rlvr_testgen.sandbox.result import Status

DAEMON_UP = backend_available()
requires_docker = pytest.mark.skipif(not DAEMON_UP, reason="sandbox backend not available")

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
    """Catalogue version 1 = SRS Appendix A (ROR, AOR, CRP, BND, CND, SDL)."""

    @pytest.mark.parametrize(
        ("operator", "source", "expected"),
        [
            (RelationalOperatorReplacement, "def f(a):\n    return a < 1\n", "a <= 1"),
            (ArithmeticOperatorReplacement, "def f(a, b):\n    return a + b\n", "a - b"),
            (ArithmeticOperatorReplacement, "def f(a, b):\n    return a % b\n", "a // b"),
            (ConstantReplacement, "def f():\n    return 5\n", "return 6"),
            (ConstantReplacement, "def f():\n    return 'x'\n", "return ''"),
            (BoundaryMutation, "def f(a):\n    return a < 5\n", "a < 6"),
            (BoundaryMutation, "def f(a):\n    return a[:3]\n", "a[:4]"),
            (ConditionNegation, "def f(a):\n    if a:\n        return 1\n", "if not a"),
            (ConditionNegation, "def f(a, b):\n    return a and b\n", "a or b"),
            (StatementDeletion, "def f(a):\n    a.append(1)\n    return a\n", "return a"),
        ],
    )
    def test_each_operator_makes_its_change(
        self, operator: type, source: str, expected: str
    ) -> None:
        tree = ast.parse(source)
        assert operator.site_count(tree) >= 1
        mutated = ast.unparse(operator(0).visit(ast.parse(source)))
        assert expected in mutated

    def test_catalogue_follows_appendix_a_order(self) -> None:
        assert [op.name for op in OPERATORS] == ["ROR", "AOR", "CRP", "BND", "CND", "SDL"]
        assert CATALOGUE_VERSION == "1"

    def test_booleans_are_not_treated_as_numbers(self) -> None:
        """bool subclasses int; shifting True to 2 would be nonsense."""
        tree = ast.parse("def f():\n    return True\n")
        assert ConstantReplacement.site_count(tree) == 0
        assert BoundaryMutation.site_count(tree) == 0

    def test_boundary_only_touches_comparisons_and_slices(self) -> None:
        assert BoundaryMutation.site_count(ast.parse("def f():\n    return 5\n")) == 0

    def test_terminal_return_is_never_removed(self) -> None:
        assert StatementDeletion.site_count(ast.parse("def f():\n    return 1\n")) == 0

    def test_sole_statement_of_a_block_is_never_removed(self) -> None:
        source = "def f(a):\n    if a:\n        a = 2\n    return a\n"
        for index in range(StatementDeletion.site_count(ast.parse(source))):
            ast.parse(ast.unparse(StatementDeletion(index).visit(ast.parse(source))))

    def test_bare_return_is_not_mutated_by_the_legacy_operator(self) -> None:
        """`return` already yields None, so the mutant would equal the original."""
        assert ReturnValueMutation.site_count(ast.parse("def f():\n    return\n")) == 0

    def test_all_operators_are_registered(self) -> None:
        assert len(OPERATORS) == 6
        assert len({op.name for op in OPERATORS}) == 6
        assert len(LEGACY_OPERATORS) == 6


class TestEquivalence:
    """Appendix A criteria: sound (never exclude a killable mutant), not complete."""

    def test_docstring_constant_is_excluded(self) -> None:
        source = 'def f(a):\n    """Doc."""\n    return a\n'
        mutant_set = MutationEngine().derive(source)
        assert mutant_set.excluded_equivalent >= 1
        assert not any(m.operator == "CRP" for m in mutant_set.mutants)

    def test_constant_folded_arithmetic(self) -> None:
        # 4 // 2 and 4 / 2 differ in type (2 vs 2.0): NOT equivalent.
        assert MutationEngine().derive("def f():\n    return 4 // 2\n").excluded_equivalent == 0
        # 0 + 0 and 0 - 0 fold to the identical int 0: equivalent.
        assert MutationEngine().derive("def f():\n    return 0 + 0\n").excluded_equivalent == 1

    def test_dead_store_removal_is_excluded(self) -> None:
        source = "def f(a):\n    unused = 3\n    return a\n"
        mutant_set = MutationEngine().derive(source)
        assert mutant_set.excluded_equivalent >= 1
        assert not any(m.operator == "SDL" for m in mutant_set.mutants)

    def test_effectful_statement_is_not_excluded(self) -> None:
        source = "def f(a):\n    a.append(1)\n    return a\n"
        assert any(m.operator == "SDL" for m in MutationEngine().derive(source).mutants)

    def test_live_assignment_is_not_excluded(self) -> None:
        source = "def f(a):\n    b = a + 1\n    return b\n"
        assert any(m.operator == "SDL" for m in MutationEngine().derive(source).mutants)


class TestCache:
    def test_hit_after_put(self, tmp_path) -> None:
        cache = MutantCache(tmp_path)
        engine = MutationEngine(cache=cache)
        first = engine.derive(CLASSIFY)
        second = engine.derive(CLASSIFY)
        assert first == second
        assert (cache.hits, cache.misses) == (1, 1)

    def test_persists_across_instances(self, tmp_path) -> None:
        MutationEngine(cache=MutantCache(tmp_path)).derive(CLASSIFY)
        cache = MutantCache(tmp_path)
        MutationEngine(cache=cache).derive(CLASSIFY)
        assert cache.hits == 1

    def test_key_changes_with_each_input(self) -> None:
        digest = implementation_digest(CLASSIFY)
        base = MutantCache.key(digest, "1", 20)
        assert MutantCache.key(digest, "0", 20) != base
        assert MutantCache.key(digest, "1", 10) != base
        # Formatting and comments do not change the implementation digest.
        assert MutantCache.key(implementation_digest(CLASSIFY + "\n# x\n"), "1", 20) == base
        assert MutantCache.key(implementation_digest(CLASSIFY.replace("0", "1")), "1", 20) != base

    def test_changed_implementation_misses(self, tmp_path) -> None:
        cache = MutantCache(tmp_path)
        engine = MutationEngine(cache=cache)
        engine.derive(CLASSIFY)
        changed = engine.derive(CLASSIFY.replace("n < 0", "n < -1"))
        assert cache.misses == 2
        assert changed.implementation_digest != implementation_digest(CLASSIFY)

    def test_stale_entry_is_rejected(self, tmp_path) -> None:
        cache = MutantCache(tmp_path)
        entry = MutationEngine(cache=cache).derive(CLASSIFY)
        key = MutantCache.key(entry.implementation_digest, "1", 20)
        path = tmp_path / f"{key}.json"
        path.write_text(path.read_text().replace('"max_mutants": 20', '"max_mutants": 7'))
        assert MutantCache(tmp_path).get(entry.implementation_digest, "1", 20) is None

    def test_retrieval_is_fast(self, tmp_path) -> None:
        """NFR-PF-02: cached retrieval within 10 ms."""
        import time

        engine = MutationEngine(cache=MutantCache(tmp_path))
        engine.derive(CLASSIFY)
        started = time.perf_counter()
        engine.derive(CLASSIFY)
        assert time.perf_counter() - started < 0.01


class TestVerdictScoring:
    def test_per_mutant_record_and_exclusions(self) -> None:
        mutant_set = MutationEngine().derive(CLASSIFY, max_mutants=4)
        ids = [m.id for m in mutant_set.mutants]
        verdicts = {
            REFERENCE_ID: "survived",
            ids[0]: "killed",
            ids[1]: "survived",
            ids[2]: "timeout",
            ids[3]: "broken",
        }
        score = score_verdicts(mutant_set, verdicts, status=Status.SUCCESS, duration_s=0.0)
        assert (score.killed, score.survived, score.indeterminate, score.broken) == (1, 1, 1, 1)
        assert score.score == 0.5
        assert [o.verdict for o in score.outcomes] == ["killed", "survived", "timeout", "broken"]
        assert score.contributes

    def test_reference_failure_is_refused(self) -> None:
        mutant_set = MutationEngine().derive(CLASSIFY, max_mutants=2)
        score = score_verdicts(
            mutant_set, {REFERENCE_ID: "killed"}, status=Status.SUCCESS, duration_s=0.0
        )
        assert not score.reference_passed
        assert not score.evaluated
        assert not score.contributes

    def test_nothing_scored_does_not_contribute(self) -> None:
        mutant_set = MutationEngine().derive(CLASSIFY, max_mutants=1)
        verdicts = {REFERENCE_ID: "survived", mutant_set.mutants[0].id: "timeout"}
        score = score_verdicts(mutant_set, verdicts, status=Status.SUCCESS, duration_s=0.0)
        assert score.score == 0.0
        assert not score.contributes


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


COUNTDOWN = "def countdown(n):\n    while n > 0:\n        n -= 1\n    return n\n"


@pytest.mark.docker
@requires_docker
class TestNonTerminatingMutants:
    """Regression for the defect found on 26 Oct 2026.

    pytest records the alarm's exception as an ordinary test failure, so a
    mutant that never terminates used to be scored "killed" - crediting a
    suite that asserts nothing with every infinite-loop mutant.
    """

    def test_hollow_suite_gets_no_credit_for_infinite_loops(
        self, executor: SandboxExecutor
    ) -> None:
        result = MutationEngine(per_mutant_timeout=2).compute_mutation_score(
            "def test_a():\n    countdown(3)\n    countdown(-2)\n",
            COUNTDOWN,
            executor=executor,
            function_name="countdown",
        )
        assert result.reference_passed
        assert result.killed == 0
        assert result.timed_out >= 1
        assert result.score == 0.0
        verdicts = {o.id: o.verdict for o in result.outcomes}
        assert verdicts["AOR-001"] == "timeout"  # n += 1 never terminates for n = 3

    def test_real_detection_before_a_loop_still_counts(self, executor: SandboxExecutor) -> None:
        result = MutationEngine(per_mutant_timeout=2).compute_mutation_score(
            "def test_a():\n    assert countdown(3) == 0\n\n"
            "def test_b():\n    assert countdown(-2) == -2\n",
            COUNTDOWN,
            executor=executor,
            function_name="countdown",
        )
        verdicts = {o.id: o.verdict for o in result.outcomes}
        assert verdicts["AOR-001"] == "timeout"
        assert verdicts["CND-001"] == "killed"  # test_a fails before any loop
        assert result.score == 1.0
