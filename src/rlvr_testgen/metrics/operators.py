"""Mutation operators: the SRS Appendix A catalogue.

Each operator introduces exactly ONE change per mutant (SRS FR-MU-01). A
mutant that differs from the original in two places tells you nothing: if the
tests catch it, you cannot say which change they caught.

Operators are deterministic and carry no randomness (FR-MU-08). Node visits
happen in a fixed order, so site N is always the same site across runs.

Catalogue version 1 = SRS Appendix A, in the order the SRS lists it:

====  =================================  ====================================
ROR   Relational operator replacement    ``<``/``<=``, ``>``/``>=``, ``==``/``!=``
AOR   Arithmetic operator replacement    ``+``/``-``, ``*``/``/``, ``//``→``/``,
                                         ``%``→``//`` (also in augmented assignment)
CRP   Constant replacement               numeric literal → neighbouring value,
                                         non-empty string → ``""``
BND   Boundary shift                     integer in a comparison or slice bound ±1
CND   Condition negation                 negate an ``if``/``while`` test;
                                         ``and`` → ``or``
SDL   Statement removal                  remove one statement, keeping the block
                                         non-empty, never the terminal return
====  =================================  ====================================

Reconciliation note (26 Oct 2026): before this date the code implemented a
different six-operator set (boundary shift on every integer, ``True``/``False``
swaps, ``if``/``while`` negation without ``and``→``or``, no ``%``, and
return-value replacement in place of statement removal). The SRS is the
requirements baseline, so the catalogue now follows Appendix A. The earlier
set is retained as :data:`LEGACY_OPERATORS` so historical figures produced
with it remain reproducible; see ``docs/srs_reconciliation.md``.

Each operator also applies the cheap, sound equivalence criteria of Appendix A
to the site it mutates and sets :attr:`MutationOperator.equivalent`, so the
engine can exclude provably equivalent mutants from the denominator
(FR-MU-06). The criteria never mark a killable mutant as equivalent; they
simply do not catch every equivalent one (equivalence is undecidable).
"""

from __future__ import annotations

import ast
import copy
import operator as _op
from collections.abc import Callable
from typing import ClassVar, Final

CATALOGUE_VERSION: Final = "1"
LEGACY_CATALOGUE_VERSION: Final = "0"


class MutationOperator(ast.NodeTransformer):
    """Base class: mutate the site at ``index``, leave every other site alone.

    Subclasses call ``self._take(node)`` at each applicable site. It returns
    True for exactly one of them.
    """

    name: str = "operator"
    description: str = ""

    def __init__(self, index: int) -> None:
        self.index = index
        self.line: int | None = None
        self.equivalent = False
        self._counter = 0

    def _take(self, node: ast.AST) -> bool:
        hit = self._counter == self.index
        self._counter += 1
        if hit:
            self.line = getattr(node, "lineno", None)
        return hit

    @classmethod
    def site_count(cls, tree: ast.AST) -> int:
        """How many places this operator could mutate."""
        probe = cls(-1)  # -1 never matches, so nothing is changed
        probe.visit(copy.deepcopy(tree))
        return probe._counter


# ---------------------------------------------------------------------------
# ROR
# ---------------------------------------------------------------------------


class RelationalOperatorReplacement(MutationOperator):
    name = "ROR"
    description = "replace a comparison operator with its boundary neighbour"

    REPLACEMENTS: ClassVar[dict[type, type]] = {
        ast.Lt: ast.LtE,
        ast.LtE: ast.Lt,
        ast.Gt: ast.GtE,
        ast.GtE: ast.Gt,
        ast.Eq: ast.NotEq,
        ast.NotEq: ast.Eq,
    }

    def visit_Compare(self, node: ast.Compare) -> ast.AST:
        self.generic_visit(node)
        # A chained comparison (a < b < c) has several operators. Each is its
        # own site, so they can be mutated independently.
        for position, op in enumerate(node.ops):
            replacement = self.REPLACEMENTS.get(type(op))
            if replacement is not None and self._take(node):
                node.ops[position] = replacement()
        return node


# ---------------------------------------------------------------------------
# AOR
# ---------------------------------------------------------------------------

_ARITHMETIC: Final[dict[type, Callable[[object, object], object]]] = {
    ast.Add: _op.add,
    ast.Sub: _op.sub,
    ast.Mult: _op.mul,
    ast.Div: _op.truediv,
    ast.FloorDiv: _op.floordiv,
    ast.Mod: _op.mod,
}


def _numeric(node: ast.expr) -> int | float | None:
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, int | float)
        and not isinstance(node.value, bool)
    ):
        return node.value
    return None


def _folds_identically(left: ast.expr, right: ast.expr, before: type, after: type) -> bool:
    """Appendix A: replacement in an expression the interpreter folds to a constant.

    Both operands are numeric literals, so the expression's value is fixed. If
    the replacement folds to an identical value of the identical type, the
    mutant is equivalent. Only literal arithmetic on bounded numbers is
    evaluated; no code from anywhere is executed.
    """
    a, b = _numeric(left), _numeric(right)
    if a is None or b is None or abs(a) > 10**12 or abs(b) > 10**12:
        return False
    try:
        original = _ARITHMETIC[before](a, b)
        mutated = _ARITHMETIC[after](a, b)
    except (ZeroDivisionError, OverflowError, ArithmeticError):
        return False
    return type(original) is type(mutated) and original == mutated


class ArithmeticOperatorReplacement(MutationOperator):
    name = "AOR"
    description = "replace an arithmetic operator"

    REPLACEMENTS: ClassVar[dict[type, type]] = {
        ast.Add: ast.Sub,
        ast.Sub: ast.Add,
        ast.Mult: ast.Div,
        ast.Div: ast.Mult,
        ast.FloorDiv: ast.Div,
        ast.Mod: ast.FloorDiv,
    }

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        replacement = self.REPLACEMENTS.get(type(node.op))
        if replacement is not None and self._take(node):
            self.equivalent = _folds_identically(node.left, node.right, type(node.op), replacement)
            node.op = replacement()
        return node

    def visit_AugAssign(self, node: ast.AugAssign) -> ast.AST:
        self.generic_visit(node)
        replacement = self.REPLACEMENTS.get(type(node.op))
        if replacement is not None and self._take(node):
            node.op = replacement()
        return node


# ---------------------------------------------------------------------------
# CRP
# ---------------------------------------------------------------------------


class ConstantReplacement(MutationOperator):
    name = "CRP"
    description = "numeric literal to its neighbour; non-empty string to empty"

    def visit_Expr(self, node: ast.Expr) -> ast.AST:
        # A literal whose value is discarded (a docstring, a bare constant
        # statement). Replacing it cannot change behaviour: Appendix A's
        # discarded-value criterion. Still a site, so ordinals stay stable,
        # but the mutant is marked equivalent.
        if isinstance(node.value, ast.Constant):
            replacement = _neighbour(node.value.value)
            if replacement is not None and self._take(node.value):
                self.equivalent = True
                node.value = ast.copy_location(ast.Constant(value=replacement), node.value)
            return node
        self.generic_visit(node)
        return node

    def visit_JoinedStr(self, node: ast.JoinedStr) -> ast.AST:
        # f-string fragments are literals only syntactically; mutating them
        # piecemeal produces confusing mutants. Left alone.
        return node

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        replacement = _neighbour(node.value)
        if replacement is not None and self._take(node):
            return ast.copy_location(ast.Constant(value=replacement), node)
        return node


def _neighbour(value: object) -> int | float | str | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value + 1
    if isinstance(value, float):
        return value + 1.0
    if isinstance(value, str):
        return "" if value else None
    return None


# ---------------------------------------------------------------------------
# BND
# ---------------------------------------------------------------------------


class BoundaryMutation(MutationOperator):
    name = "BND"
    description = "shift an integer comparison operand or slice bound by one"

    def _shift(self, node: ast.expr | None) -> ast.expr | None:
        """Two sites per integer operand: +1 then -1."""
        if node is None:
            return None
        inner = node.operand if isinstance(node, ast.UnaryOp) else node
        if not (
            isinstance(inner, ast.Constant)
            and isinstance(inner.value, int)
            and not isinstance(inner.value, bool)
            and (not isinstance(node, ast.UnaryOp) or isinstance(node.op, ast.USub))
        ):
            return node
        for delta in (1, -1):
            if self._take(inner):
                shifted = ast.copy_location(ast.Constant(value=inner.value + delta), inner)
                if isinstance(node, ast.UnaryOp):
                    return ast.copy_location(ast.UnaryOp(op=ast.USub(), operand=shifted), node)
                return shifted
        return node

    def visit_Compare(self, node: ast.Compare) -> ast.AST:
        self.generic_visit(node)
        shifted_left = self._shift(node.left)
        if shifted_left is not None:
            node.left = shifted_left
        node.comparators = [self._shift(item) or item for item in node.comparators]
        return node

    def visit_Slice(self, node: ast.Slice) -> ast.AST:
        self.generic_visit(node)
        node.lower = self._shift(node.lower)
        node.upper = self._shift(node.upper)
        return node


# ---------------------------------------------------------------------------
# CND
# ---------------------------------------------------------------------------


class ConditionNegation(MutationOperator):
    name = "CND"
    description = "negate an if/while test, or replace `and` with `or`"

    def visit_If(self, node: ast.If) -> ast.AST:
        self.generic_visit(node)
        if self._take(node):
            node.test = ast.UnaryOp(op=ast.Not(), operand=node.test)
        return node

    def visit_While(self, node: ast.While) -> ast.AST:
        self.generic_visit(node)
        if self._take(node):
            node.test = ast.UnaryOp(op=ast.Not(), operand=node.test)
        return node

    def visit_BoolOp(self, node: ast.BoolOp) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.op, ast.And) and self._take(node):
            node.op = ast.Or()
        return node


# ---------------------------------------------------------------------------
# SDL
# ---------------------------------------------------------------------------

_BLOCK_FIELDS: Final = ("body", "orelse", "finalbody")


class StatementDeletion(MutationOperator):
    name = "SDL"
    description = "remove one statement (never the terminal return)"

    def __init__(self, index: int) -> None:
        super().__init__(index)
        self._terminal: ast.stmt | None = None
        self._loaded: set[str] = set()

    def visit_Module(self, node: ast.Module) -> ast.AST:
        functions = [n for n in node.body if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)]
        for function in functions:
            self._terminal = (
                function.body[-1] if isinstance(function.body[-1], ast.Return) else None
            )
            self._loaded = {
                n.id
                for n in ast.walk(function)
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
            }
            self._blocks(function, top_level=True)
        return node

    def _blocks(self, owner: ast.AST, *, top_level: bool = False) -> None:
        for field_name in _BLOCK_FIELDS:
            block = getattr(owner, field_name, None)
            if not isinstance(block, list) or not block or not isinstance(block[0], ast.stmt):
                continue
            kept: list[ast.stmt] = []
            for position, statement in enumerate(block):
                removable = (
                    len(block) > 1
                    and statement is not self._terminal
                    and not (
                        top_level
                        and field_name == "body"
                        and position == 0
                        and _is_docstring(statement)
                    )
                )
                if removable and self._take(statement):
                    self.equivalent = self._no_effect(statement)
                    continue
                kept.append(statement)
                self._blocks(statement)
            setattr(owner, field_name, kept)
        if isinstance(owner, ast.Try | ast.TryStar):
            for handler in owner.handlers:
                self._blocks(handler)
        if isinstance(owner, ast.Match):
            for case in owner.cases:
                self._blocks(case)

    def _no_effect(self, statement: ast.stmt) -> bool:
        """Appendix A: a statement with no effect reachable from the result.

        Sound but incomplete: ``pass``, a bare literal, or an assignment of a
        side-effect-free expression to local names never read anywhere in the
        function.
        """
        if isinstance(statement, ast.Pass):
            return True
        if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant):
            return True
        if isinstance(statement, ast.Assign) and all(
            isinstance(target, ast.Name) and target.id not in self._loaded
            for target in statement.targets
        ):
            return not any(
                isinstance(
                    n,
                    ast.Call
                    | ast.Await
                    | ast.Yield
                    | ast.YieldFrom
                    | ast.Attribute
                    | ast.Subscript
                    | ast.NamedExpr,
                )
                for n in ast.walk(statement.value)
            )
        return False


def _is_docstring(statement: ast.stmt) -> bool:
    return (
        isinstance(statement, ast.Expr)
        and isinstance(statement.value, ast.Constant)
        and isinstance(statement.value.value, str)
    )


#: Catalogue version 1, SRS Appendix A order. Changing the order changes which
#: mutants survive truncation, so it is part of the reproducibility contract.
OPERATORS: tuple[type[MutationOperator], ...] = (
    RelationalOperatorReplacement,
    ArithmeticOperatorReplacement,
    ConstantReplacement,
    BoundaryMutation,
    ConditionNegation,
    StatementDeletion,
)


# ---------------------------------------------------------------------------
# Legacy catalogue (version 0, used before 26 Oct 2026)
# ---------------------------------------------------------------------------


class LegacyBoundaryMutation(MutationOperator):
    name = "legacy_boundary"
    description = "shift any integer literal by one (catalogue v0)"

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        if isinstance(node.value, bool) or not isinstance(node.value, int):
            return node
        for delta in (1, -1):
            if self._take(node):
                return ast.copy_location(ast.Constant(value=node.value + delta), node)
        return node


class LegacyConstantReplacement(MutationOperator):
    name = "legacy_constant"
    description = "0<->1, True<->False, ''<->'x' (catalogue v0)"

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        value = node.value
        replacement: bool | int | float | str
        if isinstance(value, bool):
            replacement = not value
        elif isinstance(value, int):
            replacement = 1 if value == 0 else 0
        elif isinstance(value, float):
            replacement = 1.0 if value == 0.0 else 0.0
        elif isinstance(value, str):
            replacement = "x" if value == "" else ""
        else:
            return node
        if self._take(node):
            return ast.copy_location(ast.Constant(value=replacement), node)
        return node


class LegacyNegation(MutationOperator):
    name = "legacy_negation"
    description = "invert an if/while condition (catalogue v0)"

    def visit_If(self, node: ast.If) -> ast.AST:
        self.generic_visit(node)
        if self._take(node):
            node.test = ast.UnaryOp(op=ast.Not(), operand=node.test)
        return node

    def visit_While(self, node: ast.While) -> ast.AST:
        self.generic_visit(node)
        if self._take(node):
            node.test = ast.UnaryOp(op=ast.Not(), operand=node.test)
        return node


class ReturnValueMutation(MutationOperator):
    name = "legacy_return"
    description = "discard a returned value (catalogue v0)"

    def visit_Return(self, node: ast.Return) -> ast.AST:
        self.generic_visit(node)
        if node.value is None:
            return node
        if isinstance(node.value, ast.Constant) and node.value.value is None:
            return node
        if self._take(node):
            return ast.copy_location(ast.Return(value=ast.Constant(value=None)), node)
        return node


class LegacyArithmetic(MutationOperator):
    name = "legacy_arithmetic"
    description = "+<->-, *<->/, //->/ (catalogue v0)"

    REPLACEMENTS: ClassVar[dict[type, type]] = {
        ast.Add: ast.Sub,
        ast.Sub: ast.Add,
        ast.Mult: ast.Div,
        ast.Div: ast.Mult,
        ast.FloorDiv: ast.Div,
    }

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        replacement = self.REPLACEMENTS.get(type(node.op))
        if replacement is not None and self._take(node):
            node.op = replacement()
        return node


class LegacyRelational(RelationalOperatorReplacement):
    name = "legacy_relational"


#: Catalogue version 0, the pre-reconciliation operator set and order.
LEGACY_OPERATORS: tuple[type[MutationOperator], ...] = (
    LegacyArithmetic,
    LegacyRelational,
    LegacyBoundaryMutation,
    LegacyConstantReplacement,
    LegacyNegation,
    ReturnValueMutation,
)

CATALOGUES: Final[dict[str, tuple[type[MutationOperator], ...]]] = {
    CATALOGUE_VERSION: OPERATORS,
    LEGACY_CATALOGUE_VERSION: LEGACY_OPERATORS,
}

# Backwards-compatible alias for code written against catalogue v0.
BooleanNegation = ConditionNegation
