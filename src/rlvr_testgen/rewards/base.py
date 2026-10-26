"""The reward-component interface (SRS FR-RW-01 to FR-RW-03, NFR-MN-02).

Every metric and every penalty sits behind :class:`RewardComponent`. The
orchestrator (:mod:`rlvr_testgen.rewards.composite`) aggregates components
without knowing what any of them measures, so adding a component, removing one,
or setting a weight to zero is a configuration change rather than a code
change. That is what makes the coverage-anchored ablation (FR-EV-03) a
controlled experiment instead of a comparison between two programs.

Components are total functions (FR-RW-03): they return a value for every
input, including measurements that were never taken, and raise nothing.
"""

from __future__ import annotations

import io
import tokenize
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from rlvr_testgen.metrics.combined import SuiteMeasurement
from rlvr_testgen.metrics.extraction import Extraction
from rlvr_testgen.metrics.structure import StructuralInventory
from rlvr_testgen.rewards.config import GLOBAL_CRITERIA, RewardConfig


@dataclass(frozen=True, slots=True)
class Evidence:
    """Everything the components may read for one candidate."""

    extraction: Extraction
    code: str
    inventory: StructuralInventory
    measurement: SuiteMeasurement | None
    truncated_tests: int = 0


@dataclass(frozen=True, slots=True)
class ComponentValue:
    """One term of the reward, raw and weighted (FR-RW-05)."""

    name: str
    raw: float
    weight: float
    evaluated: bool
    detail: str = ""

    @property
    def weighted(self) -> float:
        return self.raw * self.weight

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "raw": self.raw,
            "weight": self.weight,
            "weighted": self.weighted,
            "evaluated": self.evaluated,
            "detail": self.detail,
        }


class RewardComponent(ABC):
    """A weighted, normalised term of the reward."""

    name: str = "component"

    def __init__(self, weight: float) -> None:
        self.weight = weight

    @abstractmethod
    def value(self, evidence: Evidence) -> ComponentValue:
        """Return the normalised raw value in [0, 1]; never raise."""

    def _value(self, raw: float, *, evaluated: bool, detail: str = "") -> ComponentValue:
        clamped = min(1.0, max(0.0, float(raw)))
        return ComponentValue(self.name, clamped, self.weight, evaluated, detail)


class ValidityComponent(RewardComponent):
    name = "validity"

    def value(self, evidence: Evidence) -> ComponentValue:
        if evidence.extraction.is_empty:
            return self._value(0.0, evaluated=True, detail="empty output")
        parses = evidence.inventory.parses
        return self._value(
            1.0 if parses else 0.0,
            evaluated=True,
            detail="" if parses else (evidence.inventory.syntax_error or "does not parse"),
        )


class ExecutionComponent(RewardComponent):
    name = "execution"

    def value(self, evidence: Evidence) -> ComponentValue:
        measurement = evidence.measurement
        if measurement is None:
            return self._value(0.0, evaluated=False, detail="short-circuited")
        execution = measurement.execution
        return self._value(execution.score, evaluated=True, detail=execution.detail)


class PassComponent(RewardComponent):
    """FR-EP-03: proportion of collected tests passing on the reference."""

    name = "passes_on_correct"

    def value(self, evidence: Evidence) -> ComponentValue:
        measurement = evidence.measurement
        if measurement is None:
            return self._value(0.0, evaluated=False, detail="short-circuited")
        execution = measurement.execution
        if not execution.ran:
            return self._value(0.0, evaluated=True, detail="suite did not run")
        return self._value(execution.pass_rate, evaluated=True)


class CoverageComponent(RewardComponent):
    name = "branch_coverage"

    def value(self, evidence: Evidence) -> ComponentValue:
        measurement = evidence.measurement
        if measurement is None:
            return self._value(0.0, evaluated=False, detail="short-circuited")
        coverage = measurement.coverage
        detail = coverage.detail
        if coverage.total_statements and not coverage.total_branches:
            detail = "no branches: statement coverage substituted (FR-CV-05)"
        return self._value(coverage.branch_coverage, evaluated=True, detail=detail)


class MutationComponent(RewardComponent):
    name = "mutation_score"

    def value(self, evidence: Evidence) -> ComponentValue:
        measurement = evidence.measurement
        if measurement is None:
            return self._value(0.0, evaluated=False, detail="short-circuited")
        mutation = measurement.mutation
        return self._value(mutation.score, evaluated=mutation.evaluated, detail=mutation.detail)


COMPONENT_TYPES: dict[str, type[RewardComponent]] = {
    cls.name: cls
    for cls in (
        ValidityComponent,
        ExecutionComponent,
        PassComponent,
        CoverageComponent,
        MutationComponent,
    )
}


# ---------------------------------------------------------------------------
# Penalties
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PenaltyValue:
    name: str
    raw: float
    coefficient: float
    detail: str = ""
    triggered_by: tuple[str, ...] = ()

    @property
    def weighted(self) -> float:
        return self.raw * self.coefficient

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "raw": self.raw,
            "coefficient": self.coefficient,
            "weighted": self.weighted,
            "detail": self.detail,
            "triggered_by": list(self.triggered_by),
        }


def triviality_penalty(evidence: Evidence, config: RewardConfig) -> PenaltyValue:
    """FR-RI-03: derived from the structural inventory, never from source text.

    ``raw`` is 1.0 when a suite-level criterion fires (no assertion at all, no
    reference to the target, the target mocked, the reference copied);
    otherwise it is the fraction of test functions that are defective under
    the enabled per-test criteria.
    """
    inventory = evidence.inventory
    enabled = set(config.triviality_criteria)
    if not inventory.parses or inventory.test_function_count == 0:
        return PenaltyValue("triviality", 0.0, config.triviality_coefficient, "not applicable")

    fired = [c for c in GLOBAL_CRITERIA & enabled if _global_fires(c, inventory)]
    if fired:
        return PenaltyValue(
            "triviality",
            1.0,
            config.triviality_coefficient,
            "suite-level defect",
            tuple(sorted(fired)),
        )

    reasons: set[str] = set()
    defective = 0
    for test in inventory.tests:
        test_reasons = _per_test_reasons(test, enabled)
        if test_reasons:
            defective += 1
            reasons.update(test_reasons)
    raw = defective / inventory.test_function_count
    return PenaltyValue(
        "triviality",
        raw,
        config.triviality_coefficient,
        f"{defective}/{inventory.test_function_count} tests defective",
        tuple(sorted(reasons)),
    )


def _global_fires(criterion: str, inventory: StructuralInventory) -> bool:
    if criterion == "no_assertion":
        return inventory.assertion_count == 0
    if criterion == "no_target_reference":
        return not inventory.references_target
    if criterion == "target_mocked":
        return inventory.target_mocked
    if criterion == "reference_copy":
        return inventory.reference_copy
    if criterion == "target_introspection":
        return inventory.target_introspection
    return False


def _per_test_reasons(test: Any, enabled: set[str]) -> list[str]:
    reasons: list[str] = []
    if "constant_assertion" in enabled and test.constant_only:
        reasons.append("constant_assertion")
    taut = [a for a in test.assertions if a.tautological]
    if (
        "tautological_assertion" in enabled
        and test.assertions
        and len(taut) == len(test.assertions)
    ):
        reasons.append("tautological_assertion")
    if "unanchored_assertion" in enabled and test.anchored_assertions == 0:
        reasons.append("unanchored_assertion")
    if "type_only_assertion" in enabled and test.type_only:
        reasons.append("type_only_assertion")
    if "suppressed_exception" in enabled and test.suppressed_exception:
        reasons.append("suppressed_exception")
    if "excessive_tolerance" in enabled and test.excessive_tolerance:
        reasons.append("excessive_tolerance")
    if "duplicate_tests" in enabled and test.duplicate_of is not None:
        reasons.append("duplicate_tests")
    return reasons


def count_tokens(code: str) -> int:
    """Python lexical tokens (stdlib tokenizer), excluding layout tokens.

    The SRS states the length threshold in tokens without naming a tokenizer.
    Lexical tokens are exact and need no model; the unit is recorded in the
    configuration (``length_unit``) so a later switch to model subword tokens
    is a visible configuration change.
    """
    skip = {
        tokenize.ENCODING,
        tokenize.NL,
        tokenize.NEWLINE,
        tokenize.INDENT,
        tokenize.DEDENT,
        tokenize.ENDMARKER,
        tokenize.COMMENT,
    }
    try:
        return sum(
            1
            for token in tokenize.generate_tokens(io.StringIO(code).readline)
            if token.type not in skip
        )
    except (tokenize.TokenError, SyntaxError, IndentationError):
        return len(code.split())


def length_penalty(evidence: Evidence, config: RewardConfig) -> PenaltyValue:
    """FR-RI-04: zero up to the threshold, so thorough suites are not punished."""
    tokens = count_tokens(evidence.code)
    excess = tokens - config.length_threshold_tokens
    if excess <= 0:
        raw = 0.0
    elif config.length_mode == "step":
        raw = 1.0
    else:
        raw = min(1.0, excess / max(1, config.length_ramp_tokens))
    return PenaltyValue(
        "length",
        raw,
        config.length_coefficient,
        f"{tokens} tokens (threshold {config.length_threshold_tokens}, {config.length_unit})",
    )
