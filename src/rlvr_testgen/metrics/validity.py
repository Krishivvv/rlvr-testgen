"""Static checks on a candidate test suite.

Pure: no execution, no Docker, no hidden state. Never raises - malformed input
is an expected condition here, because roughly a third of early rollouts are
malformed and a metric that crashes takes the training run down with it.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass

#: Names that count as an assertion without producing an ``ast.Assert`` node.
_RAISES_HELPERS = frozenset({"raises", "warns", "deprecated_call"})


@dataclass(frozen=True, slots=True)
class ValidityResult:
    """What static inspection can tell us about a candidate suite."""

    parses: bool
    test_function_count: int
    assertion_count: int
    trivial_assertion_count: int
    references_target: bool
    syntax_error: str | None = None

    @property
    def has_test_function(self) -> bool:
        return self.test_function_count > 0

    @property
    def score(self) -> float:
        """The w1 reward term: parsing, and nothing else.

        ``has_test_function`` and ``references_target`` are deliberately not
        folded in here. They feed the triviality penalty (p1), which is a
        separate term in the reward, and counting them twice would silently
        double their weight.
        """
        return 1.0 if self.parses else 0.0


def check_syntax(test_code: str, function_name: str | None = None) -> ValidityResult:
    """Inspect ``test_code`` without running it."""
    try:
        tree = ast.parse(test_code)
    except (SyntaxError, ValueError, MemoryError, RecursionError) as exc:
        return ValidityResult(
            parses=False,
            test_function_count=0,
            assertion_count=0,
            trivial_assertion_count=0,
            references_target=False,
            syntax_error=f"{type(exc).__name__}: {exc}",
        )

    test_functions = 0
    assertions = 0
    trivial = 0
    referenced: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            if node.name.startswith("test"):
                test_functions += 1
        elif isinstance(node, ast.Assert):
            assertions += 1
            if _is_trivially_true(node.test):
                trivial += 1
        elif isinstance(node, ast.With | ast.AsyncWith):
            # `with pytest.raises(ValueError):` is a real check even though it
            # produces no Assert node. Not counting it would penalise the tests
            # that probe error paths - exactly the ones worth rewarding.
            assertions += sum(1 for item in node.items if _is_raises_call(item.context_expr))
        elif isinstance(node, ast.Name):
            referenced.add(node.id)
        elif isinstance(node, ast.Attribute):
            referenced.add(node.attr)

    return ValidityResult(
        parses=True,
        test_function_count=test_functions,
        assertion_count=assertions,
        trivial_assertion_count=trivial,
        references_target=bool(function_name) and function_name in referenced,
    )


def _is_raises_call(node: ast.expr) -> bool:
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    if isinstance(func, ast.Attribute):
        return func.attr in _RAISES_HELPERS
    return isinstance(func, ast.Name) and func.id in _RAISES_HELPERS


def _is_trivially_true(node: ast.expr) -> bool:
    """Detect assertions that can never fail.

    AST-based rather than string matching: `assert True` and `assert 1 == 1`
    are the same defect, and a string check for "assert True" catches only the
    first. That distinction is the whole point of the triviality penalty.
    """
    if isinstance(node, ast.Constant):
        return bool(node.value)
    if (
        isinstance(node, ast.Compare)
        and len(node.ops) == 1
        and isinstance(node.ops[0], ast.Eq)
        and isinstance(node.left, ast.Constant)
        and isinstance(node.comparators[0], ast.Constant)
    ):
        return bool(node.left.value == node.comparators[0].value)
    return False
