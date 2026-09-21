"""Mutation operators.

Each operator introduces exactly ONE change per mutant. A mutant that differs
from the original in two places tells you nothing: if the tests catch it, you
cannot say which change they caught.

Operators are deliberately deterministic and carry no randomness. Node visits
happen in a fixed order, so site N is always the same site across runs. That
matters more than it sounds - a reward that is not reproducible makes a failed
training run impossible to debug.
"""

from __future__ import annotations

import ast
import copy
from typing import ClassVar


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


class ArithmeticOperatorReplacement(MutationOperator):
    name = "arithmetic"
    description = "swap an arithmetic operator"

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


class RelationalOperatorReplacement(MutationOperator):
    name = "relational"
    description = "swap a comparison operator"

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


class BoundaryMutation(MutationOperator):
    name = "boundary"
    description = "shift an integer literal by one"

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        # bool is a subclass of int. Shifting True to 2 is nonsense, and
        # ConstantReplacement already covers booleans properly.
        if isinstance(node.value, bool) or not isinstance(node.value, int):
            return node
        for delta in (1, -1):
            if self._take(node):
                return ast.copy_location(ast.Constant(value=node.value + delta), node)
        return node


class ConstantReplacement(MutationOperator):
    name = "constant"
    description = "replace a literal with a different value of the same type"

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        swappable, replacement = _swap_constant(node.value)
        if swappable and self._take(node):
            return ast.copy_location(ast.Constant(value=replacement), node)
        return node


class BooleanNegation(MutationOperator):
    name = "negation"
    description = "invert a branch condition"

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
    name = "return"
    description = "discard a returned value"

    def visit_Return(self, node: ast.Return) -> ast.AST:
        self.generic_visit(node)
        # `return` and `return None` already yield None; changing them would
        # produce a mutant identical to the original.
        if node.value is None:
            return node
        if isinstance(node.value, ast.Constant) and node.value.value is None:
            return node
        if self._take(node):
            return ast.copy_location(ast.Return(value=ast.Constant(value=None)), node)
        return node


#: Fixed order. Changing it changes which mutants survive truncation, so it is
#: part of the reproducibility contract rather than an implementation detail.
OPERATORS: tuple[type[MutationOperator], ...] = (
    ArithmeticOperatorReplacement,
    RelationalOperatorReplacement,
    BoundaryMutation,
    ConstantReplacement,
    BooleanNegation,
    ReturnValueMutation,
)


def _swap_constant(value: object) -> tuple[bool, bool | int | float | str]:
    """Return (is_swappable, replacement) for a literal.

    A tuple rather than a sentinel object, so the replacement stays narrowly
    typed - ast.Constant accepts only literal types, not bare object.
    """
    if isinstance(value, bool):
        return True, not value
    if isinstance(value, int):
        return True, 1 if value == 0 else 0
    if isinstance(value, float):
        return True, 1.0 if value == 0.0 else 0.0
    if isinstance(value, str):
        return True, "x" if value == "" else ""
    return False, 0
