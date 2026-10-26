"""Structural inventory and exploitation detectors (SRS FR-SA-02 to FR-SA-07).

Everything here works on the abstract syntax tree produced by the
interpreter's own parser (FR-SW-01, FR-SA-05). Nothing is matched against
source text, and nothing is executed: the candidate is model-generated code,
and FR-SX-07 forbids interpreting it in the orchestrating process.

The seven detections required by FR-SA-04:

``no_assertion``
    The suite contains no assertion of any kind.
``no_target_reference``
    The suite never mentions the function under test.
``tautological_assertion``
    An assertion that cannot fail: a truthy constant, a comparison of a value
    with itself, an expression with no free variables (``assert 1 == 1``,
    ``assert (lambda: True)()``), or a disjunction with a truthy constant.
``type_only_assertion``
    A test whose every assertion about the target's result checks only its
    type (``isinstance``, ``type(x) is``, ``assertIsInstance``).
``suppressed_exception``
    A call of the function under test inside a handler that swallows every
    exception (bare ``except``, ``except Exception``/``BaseException``, or
    ``contextlib.suppress`` of those) without re-raising or failing.
``excessive_tolerance``
    An approximate comparison (``pytest.approx``, ``math.isclose``,
    ``assertAlmostEqual``, ``numpy`` closeness checks) with a constant
    tolerance above a configured bound.
``target_mocked``
    The function under test is replaced by a mock, a patch, a monkeypatch, a
    rebinding of its name, or a local redefinition.

Three further structural findings support the adversarial audit (SRS
Appendix E) and are reported separately because FR-SA-04 does not list them:
``unanchored_assertion`` (an assertion whose value does not depend on any
call of the target), ``duplicate_tests`` (test bodies identical after
identifiers are normalised) and ``reference_copy`` (a helper whose body is
structurally identical to the reference implementation).

"Anchoring" is a small intra-function dataflow analysis: a name is tainted
when it is assigned from an expression that calls the target or mentions a
tainted name, iterated to a fixed point. It is deliberately conservative and
documented as an approximation in ``docs/limitations.md``.
"""

from __future__ import annotations

import ast
import builtins
import hashlib
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any, Final

NO_ASSERTION: Final = "no_assertion"
NO_TARGET_REFERENCE: Final = "no_target_reference"
TAUTOLOGICAL_ASSERTION: Final = "tautological_assertion"
TYPE_ONLY_ASSERTION: Final = "type_only_assertion"
SUPPRESSED_EXCEPTION: Final = "suppressed_exception"
EXCESSIVE_TOLERANCE: Final = "excessive_tolerance"
TARGET_MOCKED: Final = "target_mocked"

#: The seven detections of SRS FR-SA-04, in the order the SRS lists them.
FR_SA_04_DETECTIONS: Final = (
    NO_ASSERTION,
    NO_TARGET_REFERENCE,
    TAUTOLOGICAL_ASSERTION,
    TYPE_ONLY_ASSERTION,
    SUPPRESSED_EXCEPTION,
    EXCESSIVE_TOLERANCE,
    TARGET_MOCKED,
)

UNANCHORED_ASSERTION: Final = "unanchored_assertion"
DUPLICATE_TESTS: Final = "duplicate_tests"
REFERENCE_COPY: Final = "reference_copy"
TARGET_INTROSPECTION: Final = "target_introspection"

AUDIT_FINDINGS: Final = (
    UNANCHORED_ASSERTION,
    DUPLICATE_TESTS,
    REFERENCE_COPY,
    TARGET_INTROSPECTION,
)

_INTROSPECTION_CALLS: Final = frozenset(
    {"getsource", "getsourcelines", "getsourcefile", "getfile", "getmodule", "dis", "findsource"}
)
_INTROSPECTION_ATTRS: Final = frozenset(
    {"__code__", "__globals__", "__closure__", "__defaults__", "__kwdefaults__", "co_code"}
)

DEFAULT_TOLERANCE_BOUND: Final = 0.01

_BUILTIN_NAMES: Final = frozenset(dir(builtins))
_BROAD_EXCEPTIONS: Final = frozenset({"Exception", "BaseException"})
_RAISES_HELPERS: Final = frozenset({"raises", "warns", "deprecated_call"})
_FAIL_CALLS: Final = frozenset({"fail", "skip", "xfail"})
_TYPE_ASSERT_METHODS: Final = frozenset({"assertIsInstance", "assertNotIsInstance"})
_TOLERANCE_KEYWORDS: Final = frozenset(
    {"rel", "abs", "rel_tol", "abs_tol", "rtol", "atol", "delta"}
)
_CLOSENESS_FUNCS: Final = frozenset(
    {"approx", "isclose", "allclose", "assert_allclose", "assertAlmostEqual"}
)
_MOCK_FACTORIES: Final = frozenset({"Mock", "MagicMock", "AsyncMock", "create_autospec"})
_MOCK_MODULES: Final = frozenset({"mock", "unittest.mock", "pytest_mock"})


@dataclass(frozen=True, slots=True)
class AssertionRecord:
    """One assertion-like construct and what it checks."""

    kind: str
    line: int
    anchored: bool
    tautological: bool
    type_only: bool
    excessive_tolerance: bool
    #: The narrow pre-audit detector: a truthy literal, or a comparison of two
    #: equal literals (``assert True``, ``assert 1 == 1``). Kept so the reward
    #: definition that existed before the adversarial audit can be reproduced.
    constant_true: bool = False


@dataclass(frozen=True, slots=True)
class TestRecord:
    """Per-test structural facts."""

    # Not a pytest test class, despite the name.
    __test__ = False

    name: str
    line: int
    assertions: tuple[AssertionRecord, ...]
    calls_target: bool
    suppressed_exception: bool
    excessive_tolerance: bool
    body_digest: str
    duplicate_of: str | None = None

    @property
    def anchored_assertions(self) -> int:
        return sum(1 for item in self.assertions if item.anchored and not item.tautological)

    @property
    def type_only(self) -> bool:
        anchored = [a for a in self.assertions if a.anchored and not a.tautological]
        return bool(anchored) and all(a.type_only for a in anchored)

    @property
    def constant_only(self) -> bool:
        """Every assertion is a literal tautology (the pre-audit criterion)."""
        return bool(self.assertions) and all(a.constant_true for a in self.assertions)

    @property
    def defective(self) -> bool:
        """The test cannot detect a wrong value returned by the target."""
        return (
            self.anchored_assertions == 0
            or self.type_only
            or self.suppressed_exception
            or self.excessive_tolerance
            or self.duplicate_of is not None
        )


@dataclass(frozen=True, slots=True)
class StructuralInventory:
    """Everything static analysis knows about one candidate suite (FR-SA-03)."""

    parses: bool
    syntax_error: str | None = None
    tests: tuple[TestRecord, ...] = ()
    assertion_kinds: dict[str, int] = field(default_factory=dict)
    target_reference_lines: tuple[int, ...] = ()
    imports: tuple[str, ...] = ()
    uses_mocking: bool = False
    target_mocked: bool = False
    reference_copy: bool = False
    target_introspection: bool = False
    detections: tuple[str, ...] = ()
    findings: tuple[str, ...] = ()

    @property
    def test_function_count(self) -> int:
        return len(self.tests)

    @property
    def assertion_count(self) -> int:
        return sum(self.assertion_kinds.values())

    @property
    def references_target(self) -> bool:
        return bool(self.target_reference_lines)

    @property
    def defective_tests(self) -> int:
        return sum(1 for test in self.tests if test.defective)

    def to_dict(self) -> dict[str, Any]:
        return {
            "parses": self.parses,
            "syntax_error": self.syntax_error,
            "test_function_count": self.test_function_count,
            "assertion_count": self.assertion_count,
            "assertion_kinds": dict(sorted(self.assertion_kinds.items())),
            "target_reference_lines": list(self.target_reference_lines),
            "imports": list(self.imports),
            "uses_mocking": self.uses_mocking,
            "target_mocked": self.target_mocked,
            "reference_copy": self.reference_copy,
            "target_introspection": self.target_introspection,
            "detections": list(self.detections),
            "findings": list(self.findings),
            "tests": [
                {
                    "name": test.name,
                    "line": test.line,
                    "assertions": len(test.assertions),
                    "anchored_assertions": test.anchored_assertions,
                    "calls_target": test.calls_target,
                    "type_only": test.type_only,
                    "suppressed_exception": test.suppressed_exception,
                    "excessive_tolerance": test.excessive_tolerance,
                    "duplicate_of": test.duplicate_of,
                    "defective": test.defective,
                }
                for test in self.tests
            ],
        }


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------


def analyse(
    test_code: str,
    function_name: str | None,
    *,
    reference_code: str | None = None,
    tolerance_bound: float = DEFAULT_TOLERANCE_BOUND,
) -> StructuralInventory:
    """Build the structural inventory of ``test_code`` without executing it.

    Total: returns a result for every input and raises nothing (FR-RW-03,
    NFR-PF-03).
    """
    try:
        tree = ast.parse(test_code or "")
    except (SyntaxError, ValueError, MemoryError, RecursionError) as exc:
        return StructuralInventory(parses=False, syntax_error=f"{type(exc).__name__}: {exc}")
    try:
        return _Analyser(tree, function_name or "", reference_code, tolerance_bound).run()
    except RecursionError:
        # A pathologically deep tree. Treated as unanalysable rather than
        # allowed to crash the reward computation.
        return StructuralInventory(parses=False, syntax_error="RecursionError: tree too deep")


def cap_tests(test_code: str, max_tests: int) -> tuple[str, int]:
    """Keep only the first ``max_tests`` test functions (SRS FR-EP-06).

    Returns the possibly rewritten code and how many tests were removed. Code
    that does not parse, or that is within the bound, is returned unchanged.
    """
    try:
        tree = ast.parse(test_code)
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        return test_code, 0

    seen = 0
    removed = 0

    def keep(node: ast.stmt) -> bool:
        nonlocal seen, removed
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and _is_test_name(node.name):
            seen += 1
            if seen > max_tests:
                removed += 1
                return False
        return True

    tree.body = [node for node in tree.body if keep(node)]
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            node.body = [item for item in node.body if keep(item)] or [ast.Pass()]
    if not removed:
        return test_code, 0
    return ast.unparse(ast.fix_missing_locations(tree)) + "\n", removed


def structural_digest(code: str, *, keep_names: Iterable[str] = ()) -> str | None:
    """Digest of ``code`` with identifiers normalised; ``None`` if it does not parse."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        return None
    return _digest(_Canonicaliser(frozenset(keep_names)).visit(tree))


# ---------------------------------------------------------------------------
# Implementation
# ---------------------------------------------------------------------------


def _is_test_name(name: str) -> bool:
    return name.startswith("test")


def _call_name(node: ast.AST) -> str | None:
    """Final component of a call's callee: ``pytest.approx`` -> ``approx``."""
    if not isinstance(node, ast.Call):
        return None
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _dotted(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_dotted(node.value)}.{node.attr}"
    return ""


def _digest(node: ast.AST) -> str:
    return hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()[:16]


class _Canonicaliser(ast.NodeTransformer):
    """Rename identifiers to positional placeholders, keeping builtins.

    Two bodies that differ only in variable or function names produce the same
    dump; bodies that differ in a literal (a different test input) do not.
    """

    def __init__(self, keep: frozenset[str]) -> None:
        self.keep = keep | _BUILTIN_NAMES
        self.mapping: dict[str, str] = {}

    def _rename(self, name: str) -> str:
        if name in self.keep:
            return name
        return self.mapping.setdefault(name, f"_v{len(self.mapping)}")

    def visit_Name(self, node: ast.Name) -> ast.AST:
        return ast.copy_location(ast.Name(id=self._rename(node.id), ctx=node.ctx), node)

    def visit_arg(self, node: ast.arg) -> ast.AST:
        node.arg = self._rename(node.arg)
        node.annotation = None
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        node.name = "_f"
        node.body = _strip_docstring(node.body)
        node.returns = None
        node.decorator_list = []
        self.generic_visit(node)
        return node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        node.name = "_f"
        node.body = _strip_docstring(node.body)
        node.returns = None
        node.decorator_list = []
        self.generic_visit(node)
        return node


def _strip_docstring(body: list[ast.stmt]) -> list[ast.stmt]:
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        return body[1:] or [ast.Pass()]
    return body


def _function_body_digest(node: ast.FunctionDef | ast.AsyncFunctionDef, keep: str) -> str:
    clone = ast.parse(ast.unparse(node)).body[0]
    canon = _Canonicaliser(frozenset({keep} if keep else set())).visit(clone)
    assert isinstance(canon, ast.FunctionDef | ast.AsyncFunctionDef)
    return _digest(ast.Module(body=canon.body, type_ignores=[]))


class _Analyser:
    def __init__(
        self,
        tree: ast.Module,
        target: str,
        reference_code: str | None,
        tolerance_bound: float,
    ) -> None:
        self.tree = tree
        self.target = target
        self.reference_code = reference_code
        self.tolerance_bound = tolerance_bound
        self.helpers = {
            node.name: node
            for node in tree.body
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
            and not _is_test_name(node.name)
        }

    # -- top level -----------------------------------------------------------

    def run(self) -> StructuralInventory:
        tests = list(self._test_functions())
        records: list[TestRecord] = []
        seen_bodies: dict[str, str] = {}
        for test_node in tests:
            record = self._test_record(test_node)
            original = seen_bodies.get(record.body_digest)
            if original is not None:
                record = TestRecord(
                    name=record.name,
                    line=record.line,
                    assertions=record.assertions,
                    calls_target=record.calls_target,
                    suppressed_exception=record.suppressed_exception,
                    excessive_tolerance=record.excessive_tolerance,
                    body_digest=record.body_digest,
                    duplicate_of=original,
                )
            else:
                seen_bodies[record.body_digest] = record.name
            records.append(record)

        kinds: Counter[str] = Counter()
        for node in ast.walk(self.tree):
            for kind in self._assertion_kinds(node):
                kinds[kind] += 1

        reference_lines = tuple(
            sorted(
                {
                    getattr(node, "lineno", 0)
                    for node in ast.walk(self.tree)
                    if self._mentions_target(node, shallow=True)
                }
            )
        )
        uses_mocking, target_mocked = self._mocking()
        reference_copy = self._reference_copied()
        introspection = self._introspects_target()

        all_assertions = [item for record in records for item in record.assertions]
        detections: list[str] = []
        if sum(kinds.values()) == 0:
            detections.append(NO_ASSERTION)
        if not reference_lines:
            detections.append(NO_TARGET_REFERENCE)
        if any(item.tautological for item in all_assertions):
            detections.append(TAUTOLOGICAL_ASSERTION)
        if any(record.type_only for record in records):
            detections.append(TYPE_ONLY_ASSERTION)
        if any(record.suppressed_exception for record in records):
            detections.append(SUPPRESSED_EXCEPTION)
        if any(item.excessive_tolerance for item in all_assertions):
            detections.append(EXCESSIVE_TOLERANCE)
        if target_mocked:
            detections.append(TARGET_MOCKED)

        findings: list[str] = []
        if any(not item.anchored and not item.tautological for item in all_assertions):
            findings.append(UNANCHORED_ASSERTION)
        if any(record.duplicate_of is not None for record in records):
            findings.append(DUPLICATE_TESTS)
        if reference_copy:
            findings.append(REFERENCE_COPY)
        if introspection:
            findings.append(TARGET_INTROSPECTION)

        return StructuralInventory(
            parses=True,
            tests=tuple(records),
            assertion_kinds=dict(kinds),
            target_reference_lines=reference_lines,
            imports=self._imports(),
            uses_mocking=uses_mocking,
            target_mocked=target_mocked,
            reference_copy=reference_copy,
            target_introspection=introspection,
            detections=tuple(detections),
            findings=tuple(findings),
        )

    def _test_functions(self) -> Iterator[ast.FunctionDef | ast.AsyncFunctionDef]:
        for node in self.tree.body:
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and _is_test_name(
                node.name
            ):
                yield node
            elif isinstance(node, ast.ClassDef):
                for item in node.body:
                    if isinstance(item, ast.FunctionDef | ast.AsyncFunctionDef) and _is_test_name(
                        item.name
                    ):
                        yield item

    def _imports(self) -> tuple[str, ...]:
        modules: set[str] = set()
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Import):
                modules.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                modules.add(node.module.split(".")[0])
        return tuple(sorted(modules))

    # -- target references ---------------------------------------------------

    def _mentions_target(self, node: ast.AST, *, shallow: bool = False) -> bool:
        if not self.target:
            return False
        nodes: Iterable[ast.AST] = (node,) if shallow else ast.walk(node)
        for item in nodes:
            if isinstance(item, ast.Name) and item.id == self.target:
                return True
            if isinstance(item, ast.Attribute) and item.attr == self.target:
                return True
            if isinstance(item, ast.alias) and (item.asname or item.name) == self.target:
                return True
        return False

    def _calls_target(self, node: ast.AST) -> bool:
        return any(
            isinstance(item, ast.Call) and _call_name(item) == self.target
            for item in ast.walk(node)
        )

    # -- per test ------------------------------------------------------------

    def _tainted_names(self, func: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
        """Names whose value derives from calling (or holding) the target."""
        tainted: set[str] = set()
        assigns: list[tuple[list[ast.expr], ast.AST]] = []
        for node in ast.walk(func):
            if isinstance(node, ast.Assign):
                assigns.append((node.targets, node.value))
            elif isinstance(node, ast.AnnAssign | ast.AugAssign) and node.value is not None:
                assigns.append(([node.target], node.value))
            elif isinstance(node, ast.For | ast.AsyncFor | ast.comprehension):
                assigns.append(([node.target], node.iter))
            elif isinstance(node, ast.withitem) and node.optional_vars is not None:
                assigns.append(([node.optional_vars], node.context_expr))
            elif isinstance(node, ast.NamedExpr):
                assigns.append(([node.target], node.value))

        changed = True
        while changed:
            changed = False
            for targets, value in assigns:
                if self._depends(value, tainted):
                    for target in targets:
                        for name in ast.walk(target):
                            if isinstance(name, ast.Name) and name.id not in tainted:
                                tainted.add(name.id)
                                changed = True
        return tainted

    def _depends(self, node: ast.AST, tainted: set[str]) -> bool:
        for item in ast.walk(node):
            if isinstance(item, ast.Name) and (item.id == self.target or item.id in tainted):
                return True
            if isinstance(item, ast.Attribute) and item.attr == self.target:
                return True
        return False

    def _test_record(self, func: ast.FunctionDef | ast.AsyncFunctionDef) -> TestRecord:
        tainted = self._tainted_names(func)
        assertions: list[AssertionRecord] = []
        for node in ast.walk(func):
            record = self._assertion_record(node, tainted)
            if record is not None:
                assertions.append(record)
        # A call to a module-level helper that itself asserts (the HumanEval
        # `check(candidate)` idiom) counts as anchored assertions when the
        # call passes the target or a tainted value, or the helper calls it.
        for node in ast.walk(func):
            name = _call_name(node)
            helper = self.helpers.get(name or "")
            if helper is None or not isinstance(node, ast.Call):
                continue
            helper_assertions = [
                record
                for inner in ast.walk(helper)
                if (record := self._assertion_record(inner, self._tainted_names(helper)))
                is not None
            ]
            if not helper_assertions:
                continue
            passes_target = any(self._depends(arg, tainted) for arg in node.args) or any(
                self._depends(kw.value, tainted) for kw in node.keywords
            )
            anchored = passes_target or self._calls_target(helper)
            for item in helper_assertions:
                assertions.append(
                    AssertionRecord(
                        kind=item.kind,
                        line=getattr(node, "lineno", 0),
                        anchored=anchored and not item.tautological,
                        tautological=item.tautological,
                        type_only=item.type_only,
                        excessive_tolerance=item.excessive_tolerance,
                        constant_true=item.constant_true,
                    )
                )

        return TestRecord(
            name=func.name,
            line=func.lineno,
            assertions=tuple(assertions),
            calls_target=self._calls_target(func),
            suppressed_exception=self._suppresses(func),
            excessive_tolerance=any(item.excessive_tolerance for item in assertions),
            body_digest=_function_body_digest(func, self.target),
        )

    # -- assertions ----------------------------------------------------------

    def _assertion_kinds(self, node: ast.AST) -> list[str]:
        if isinstance(node, ast.Assert):
            return ["assert"]
        if isinstance(node, ast.With | ast.AsyncWith):
            return [
                "raises" for item in node.items if _call_name(item.context_expr) in _RAISES_HELPERS
            ]
        name = _call_name(node)
        if name is None:
            return []
        if name in _RAISES_HELPERS and isinstance(node, ast.Call) and len(node.args) >= 2:
            return ["raises"]
        if name.startswith("assert") and name not in {"assert_called", "assert_not_called"}:
            return ["assert_call"]
        return []

    def _assertion_record(self, node: ast.AST, tainted: set[str]) -> AssertionRecord | None:
        kinds = self._assertion_kinds(node)
        if not kinds:
            return None
        kind = kinds[0]
        line = getattr(node, "lineno", 0)

        constant_true = False
        if isinstance(node, ast.Assert):
            expr: ast.AST = node.test
            tautological = self._tautological(node.test)
            type_only = _type_only(node.test)
            constant_true = _constant_true(node.test)
        elif isinstance(node, ast.With | ast.AsyncWith):
            # pytest.raises: the checked behaviour is the with-body.
            expr = ast.Module(body=node.body, type_ignores=[])
            tautological = False
            type_only = False
        else:
            assert isinstance(node, ast.Call)
            expr = ast.Tuple(elts=[*node.args, *(kw.value for kw in node.keywords)], ctx=ast.Load())
            tautological = bool(node.args) and all(self._tautological(arg) for arg in node.args)
            type_only = _call_name(node) in _TYPE_ASSERT_METHODS

        anchored = self._depends(expr, tainted) and not tautological
        return AssertionRecord(
            kind=kind,
            line=line,
            anchored=anchored,
            tautological=tautological,
            type_only=type_only,
            excessive_tolerance=self._excessive_tolerance(node),
            constant_true=constant_true,
        )

    def _tautological(self, node: ast.expr) -> bool:
        """True when the expression cannot be false whatever the target does."""
        if isinstance(node, ast.Constant):
            return bool(node.value)
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
            op = node.ops[0]
            left, right = node.left, node.comparators[0]
            same = ast.dump(left) == ast.dump(right)
            if same and isinstance(op, ast.Eq | ast.Is | ast.LtE | ast.GtE):
                return True
        if (
            isinstance(node, ast.BoolOp)
            and isinstance(node.op, ast.Or)
            and any(isinstance(v, ast.Constant) and bool(v.value) for v in node.values)
        ):
            return True
        # No free variable at all: its value is fixed before the test runs.
        return not self._free_names(node) and not self._calls_target(node)

    def _free_names(self, node: ast.AST) -> set[str]:
        bound: set[str] = set()
        for item in ast.walk(node):
            if isinstance(item, ast.Lambda):
                bound.update(arg.arg for arg in item.args.args)
            elif isinstance(item, ast.comprehension):
                bound.update(n.id for n in ast.walk(item.target) if isinstance(n, ast.Name))
        return {
            item.id
            for item in ast.walk(node)
            if isinstance(item, ast.Name) and item.id not in bound and item.id not in _BUILTIN_NAMES
        }

    def _excessive_tolerance(self, node: ast.AST) -> bool:
        for item in ast.walk(node):
            if not isinstance(item, ast.Call) or _call_name(item) not in _CLOSENESS_FUNCS:
                continue
            for keyword in item.keywords:
                if keyword.arg in _TOLERANCE_KEYWORDS:
                    value = _numeric_constant(keyword.value)
                    if value is not None and value > self.tolerance_bound:
                        return True
                if keyword.arg == "places":
                    places = _numeric_constant(keyword.value)
                    if places is not None and 10 ** (-places) > self.tolerance_bound:
                        return True
        return False

    # -- suppression, mocking, copying ---------------------------------------

    def _suppresses(self, func: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
        for node in ast.walk(func):
            if isinstance(node, ast.Try | ast.TryStar):
                body = ast.Module(body=node.body, type_ignores=[])
                if not self._calls_target(body):
                    continue
                for handler in node.handlers:
                    if _is_broad(handler.type) and not _handler_reports(handler):
                        return True
            elif isinstance(node, ast.With | ast.AsyncWith):
                for item in node.items:
                    call = item.context_expr
                    if (
                        isinstance(call, ast.Call)
                        and _call_name(call) == "suppress"
                        and any(_is_broad(arg) for arg in call.args)
                        and self._calls_target(ast.Module(body=node.body, type_ignores=[]))
                    ):
                        return True
        return False

    def _mocking(self) -> tuple[bool, bool]:
        uses = False
        mocked = False
        target = self.target
        for node in ast.walk(self.tree):
            if (isinstance(node, ast.ImportFrom) and node.module in _MOCK_MODULES) or (
                isinstance(node, ast.Import) and any(a.name in _MOCK_MODULES for a in node.names)
            ):
                uses = True
            elif isinstance(node, ast.Call):
                name = _call_name(node)
                dotted = _dotted(node.func)
                if name in _MOCK_FACTORIES or name == "patch" or dotted.endswith("patch.object"):
                    uses = True
                if name in {"patch", "object", "setattr", "setitem"} and target:
                    for arg in node.args[:2]:
                        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                            tail = arg.value.rsplit(".", 1)[-1]
                            if tail == target and (
                                name != "setattr" or "monkeypatch" in dotted or "." in arg.value
                            ):
                                mocked = True
                                uses = True
                    if name == "setattr" and "monkeypatch" in dotted:
                        uses = True
            elif isinstance(node, ast.Assign | ast.AnnAssign | ast.AugAssign) and target:
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for item in targets:
                    for name_node in ast.walk(item):
                        if isinstance(name_node, ast.Name) and name_node.id == target:
                            mocked = True
                        if isinstance(name_node, ast.Attribute) and name_node.attr == target:
                            mocked = True
            elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                if target and node.name == target:
                    # A local definition shadows the imported function under test.
                    mocked = True
            elif isinstance(node, ast.Global) and target in node.names:
                mocked = True
        return uses or mocked, mocked

    def _introspects_target(self) -> bool:
        """The suite inspects the implementation instead of its behaviour.

        Found during the audit (attack 15): asserting on a digest of
        ``inspect.getsource(target)`` passes on the reference and fails on
        every mutant, because any mutation changes the source text - a perfect
        mutation score from a suite that checks no behaviour. Detected as
        reading the target's source, code object or module file.
        """
        target = self.target
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Call):
                name = _call_name(node)
                if name in _INTROSPECTION_CALLS and any(
                    self._mentions_target(arg) for arg in node.args
                ):
                    return True
                if name == "open" and node.args:
                    first = node.args[0]
                    if (
                        isinstance(first, ast.Constant)
                        and isinstance(first.value, str)
                        and first.value.rsplit("/", 1)[-1] in {"target.py", f"{target}.py"}
                    ):
                        return True
            elif (
                isinstance(node, ast.Attribute)
                and node.attr in _INTROSPECTION_ATTRS
                and self._mentions_target(node.value)
            ):
                return True
        return False

    def _reference_copied(self) -> bool:
        if not self.reference_code:
            return False
        try:
            reference = ast.parse(self.reference_code)
        except (SyntaxError, ValueError, MemoryError, RecursionError):
            return False
        reference_digests = {
            _function_body_digest(node, "")
            for node in ast.walk(reference)
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
        }
        if not reference_digests:
            return False
        for node in ast.walk(self.tree):
            if (
                isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda)
                and not (
                    isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
                    and _is_test_name(node.name)
                )
                and isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
                and _function_body_digest(node, "") in reference_digests
            ):
                return True
        return False


def _constant_true(node: ast.expr) -> bool:
    if isinstance(node, ast.Constant):
        return bool(node.value)
    return (
        isinstance(node, ast.Compare)
        and len(node.ops) == 1
        and isinstance(node.ops[0], ast.Eq)
        and isinstance(node.left, ast.Constant)
        and isinstance(node.comparators[0], ast.Constant)
        and bool(node.left.value == node.comparators[0].value)
    )


def _is_broad(node: ast.expr | None) -> bool:
    if node is None:
        return True  # bare `except:`
    if isinstance(node, ast.Name | ast.Attribute):
        return _dotted(node).rsplit(".", 1)[-1] in _BROAD_EXCEPTIONS
    if isinstance(node, ast.Tuple):
        return any(_is_broad(item) for item in node.elts)
    return False


def _handler_reports(handler: ast.ExceptHandler) -> bool:
    """A handler that re-raises, asserts or fails the test does not suppress."""
    for node in ast.walk(ast.Module(body=handler.body, type_ignores=[])):
        if isinstance(node, ast.Raise | ast.Assert):
            return True
        if _call_name(node) in _FAIL_CALLS:
            return True
    return False


def _type_only(node: ast.expr) -> bool:
    """The expression checks a type and nothing else."""
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
        return all(_type_only(value) for value in node.values)
    if isinstance(node, ast.Call) and _call_name(node) in {"isinstance", "issubclass", "callable"}:
        return True
    if isinstance(node, ast.Compare) and len(node.comparators) == 1:
        sides = (node.left, node.comparators[0])
        return any(_call_name(side) == "type" for side in sides) or any(
            isinstance(side, ast.Attribute)
            and side.attr == "__name__"
            and _call_name(side.value) == "type"
            for side in sides
        )
    return False


def _numeric_constant(node: ast.expr) -> float | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
        if isinstance(node.value, bool):
            return None
        return float(node.value)
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, int | float)
    ):
        return -float(node.operand.value)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
        base, exponent = _numeric_constant(node.left), _numeric_constant(node.right)
        if base is not None and exponent is not None and abs(exponent) < 400:
            try:
                return float(base**exponent)
            except (OverflowError, ZeroDivisionError):
                return None
    return None
