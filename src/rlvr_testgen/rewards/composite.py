"""The composite, mutation-anchored reward (SRS M8, FR-RW-01 to FR-RW-09).

    R = w1*validity + w2*execution + w3*passes_on_correct
      + w4*branch_coverage + w5*mutation_score
      - p1*triviality - p2*length,          clamped to [0, 1]

Pipeline for one completion, with the short-circuit stages of FR-RW-04:

1. extract the test code from the raw completion (FR-SA-01)    -> ``empty_output``
2. cap the number of tests considered (FR-EP-06)
3. parse and build the structural inventory (FR-SA-02/03)        -> ``parse``
4. require at least one test function                            -> ``no_tests``
5. one sandbox container: run on the reference under coverage,
   then (only if every test passed) on every cached mutant       -> ``reference_failed``
6. compute the five components and two penalties, compose, clamp.

A short-circuited component reports ``evaluated=False`` with raw 0, so a zero
that was never computed is distinguishable from a measured zero. A sandbox
harness failure is flagged ``measurement_failed=True``: the scalar is still a
number (FR-RW-03, total function), but it is not a verdict on the suite and the
trainer must not learn from it (``sandbox/result.py``, Status contract).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rlvr_testgen.metrics.combined import SuiteMeasurement, measure_suite
from rlvr_testgen.metrics.extraction import Extraction, extract_code
from rlvr_testgen.metrics.mutation import MutantCache, MutationEngine
from rlvr_testgen.metrics.structure import analyse, cap_tests
from rlvr_testgen.rewards.base import (
    COMPONENT_TYPES,
    ComponentValue,
    Evidence,
    PenaltyValue,
    RewardComponent,
    length_penalty,
    triviality_penalty,
)
from rlvr_testgen.rewards.config import COMPONENT_NAMES, RewardConfig
from rlvr_testgen.sandbox.base import Executor
from rlvr_testgen.sandbox.factory import make_executor

STAGE_EMPTY = "empty_output"
STAGE_PARSE = "parse"
STAGE_NO_TESTS = "no_tests"
STAGE_REFERENCE_FAILED = "reference_failed"
STAGE_HARNESS = "harness_failure"

MUTATION_SCORE_NOTE = (
    "Mutation score measures detection of the defect classes in mutation catalogue "
    "version {version} only, not of defects in general (SRS FR-UI-06, assumption A5)."
)


@dataclass(frozen=True, slots=True)
class RewardResult:
    """The scalar reward and its complete breakdown (FR-RW-05, FR-UI-04)."""

    reward: float
    components: tuple[ComponentValue, ...]
    penalties: tuple[PenaltyValue, ...]
    short_circuit_stage: str | None
    config_digest: str
    config_name: str
    provisional_weights: bool
    extraction_rule: str
    truncated_tests: int
    measurement_failed: bool
    inventory: dict[str, Any]
    mutation: dict[str, Any]
    coverage: dict[str, Any]
    execution: dict[str, Any]
    timings_s: dict[str, float] = field(default_factory=dict)
    mutation_note: str = ""
    sandbox_backend: str = "not-started"

    def component(self, name: str) -> ComponentValue:
        return next(c for c in self.components if c.name == name)

    @property
    def unclamped(self) -> float:
        return sum(c.weighted for c in self.components) - sum(p.weighted for p in self.penalties)

    def to_dict(self) -> dict[str, Any]:
        return {
            "reward": self.reward,
            "unclamped": self.unclamped,
            "components": [c.to_dict() for c in self.components],
            "penalties": [p.to_dict() for p in self.penalties],
            "short_circuit_stage": self.short_circuit_stage,
            "config_digest": self.config_digest,
            "config_name": self.config_name,
            "provisional_weights": self.provisional_weights,
            "extraction_rule": self.extraction_rule,
            "truncated_tests": self.truncated_tests,
            "measurement_failed": self.measurement_failed,
            "inventory": self.inventory,
            "execution": self.execution,
            "coverage": self.coverage,
            "mutation": self.mutation,
            "timings_s": self.timings_s,
            "mutation_note": self.mutation_note,
            "sandbox_backend": self.sandbox_backend,
        }

    def summary(self) -> str:
        """Human-readable breakdown (FR-UI-04)."""
        lines = [f"reward {self.reward:.3f}  (config {self.config_name} {self.config_digest[:12]})"]
        if self.short_circuit_stage:
            lines.append(f"  short-circuited at: {self.short_circuit_stage}")
        for c in self.components:
            mark = "" if c.evaluated else "  [not evaluated]"
            lines.append(
                f"  + {c.name:<18} raw {c.raw:.3f} x {c.weight:.2f} = {c.weighted:.3f}{mark}"
            )
        for p in self.penalties:
            why = f"  ({', '.join(p.triggered_by)})" if p.triggered_by else ""
            lines.append(
                f"  - {p.name:<18} raw {p.raw:.3f} x {p.coefficient:.2f} = {p.weighted:.3f}{why}"
            )
        if self.measurement_failed:
            lines.append("  MEASUREMENT FAILED: do not use as a training signal")
        lines.append(f"  note: {self.mutation_note}")
        return "\n".join(lines)


class CompositeReward:
    """Composes the components named in the configuration."""

    def __init__(
        self,
        config: RewardConfig | None = None,
        *,
        executor: Executor | None = None,
        cache_dir: str | Path | None = None,
    ) -> None:
        self.config = config or RewardConfig.default()
        self._executor = executor
        self._owns_executor = executor is None
        self.engine = MutationEngine(
            max_mutants=self.config.max_mutants,
            per_mutant_timeout=self.config.per_mutant_timeout_s,
            catalogue_version=self.config.catalogue_version,
            cache=MutantCache(cache_dir),
        )
        self.components: list[RewardComponent] = [
            COMPONENT_TYPES[name](self.config.weights.get(name, 0.0)) for name in COMPONENT_NAMES
        ]

    @property
    def executor(self) -> Executor:
        if self._executor is None:
            self._executor = make_executor()
        return self._executor

    @property
    def sandbox_backend(self) -> str:
        return self._executor.backend if self._executor is not None else "not-started"

    def close(self) -> None:
        if self._owns_executor and self._executor is not None:
            self._executor.close()
            self._executor = None

    def __enter__(self) -> CompositeReward:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- scoring -------------------------------------------------------------

    def score(
        self,
        completion: str,
        *,
        function_code: str,
        function_name: str,
        extract: bool = True,
        on_stage: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> RewardResult:
        """Score one completion (or, with ``extract=False``, raw test code).

        ``on_stage`` is told when each real stage is reached, so a caller can show
        progress; it has no effect on the score.
        """

        def stage_reached(name: str, **info: Any) -> None:
            if on_stage is not None:
                on_stage(name, info)

        timings: dict[str, float] = {}
        started = time.perf_counter()

        extraction = (
            extract_code(completion) if extract else Extraction(completion or "", "provided")
        )
        code = extraction.code
        truncated = 0
        if self.config.max_tests_considered is not None and code.strip():
            code, truncated = cap_tests(code, self.config.max_tests_considered)
        inventory = analyse(
            code,
            function_name,
            reference_code=function_code,
            tolerance_bound=self.config.tolerance_bound,
        )
        timings["static_s"] = time.perf_counter() - started
        stage_reached("analysed", parses=inventory.parses, tests=inventory.test_function_count)

        stage: str | None = None
        measurement: SuiteMeasurement | None = None
        if extraction.is_empty:
            stage = STAGE_EMPTY
        elif not inventory.parses:
            stage = STAGE_PARSE
        elif inventory.test_function_count == 0:
            stage = STAGE_NO_TESTS
        else:
            mutant_started = time.perf_counter()
            mutant_set = self.engine.derive(function_code)
            timings["mutant_set_s"] = time.perf_counter() - mutant_started
            stage_reached("mutants_planted", mutants=mutant_set.mutants)
            stage_reached("sandbox_started")
            measurement = measure_suite(
                code,
                function_code,
                function_name=function_name,
                mutant_set=mutant_set,
                executor=self.executor,
                per_mutant_timeout=self.config.per_mutant_timeout_s,
                reference_timeout=self.config.reference_timeout_s,
                timeout=self.config.container_timeout_s,
            )
            timings["container_s"] = measurement.container_seconds
            timings["reference_run_s"] = measurement.reference_seconds
            timings["mutants_run_s"] = measurement.mutation.duration_s
            stage_reached("sandbox_finished")
            if measurement.harness_failure:
                stage = STAGE_HARNESS
            elif not measurement.execution.all_passed:
                stage = STAGE_REFERENCE_FAILED

        evidence = Evidence(extraction, code, inventory, measurement, truncated)
        components = tuple(component.value(evidence) for component in self.components)
        penalties = (
            triviality_penalty(evidence, self.config),
            length_penalty(evidence, self.config),
        )
        total = sum(c.weighted for c in components) - sum(p.weighted for p in penalties)
        reward = min(self.config.clamp_high, max(self.config.clamp_low, total))
        timings["total_s"] = time.perf_counter() - started

        return RewardResult(
            reward=reward,
            components=components,
            penalties=penalties,
            short_circuit_stage=stage,
            config_digest=self.config.digest,
            config_name=self.config.name,
            provisional_weights=self.config.provisional,
            extraction_rule=extraction.rule,
            truncated_tests=truncated,
            measurement_failed=stage == STAGE_HARNESS,
            inventory=inventory.to_dict(),
            execution=_execution_dict(measurement),
            coverage=_coverage_dict(measurement),
            mutation=measurement.mutation.to_dict() if measurement else {},
            timings_s=timings,
            mutation_note=MUTATION_SCORE_NOTE.format(version=self.config.catalogue_version),
            sandbox_backend=self.sandbox_backend,
        )


def _execution_dict(measurement: SuiteMeasurement | None) -> dict[str, Any]:
    if measurement is None:
        return {}
    e = measurement.execution
    return {
        "status": e.status.value,
        "collected": e.collected,
        "passed": e.passed,
        "failed": e.failed,
        "errored": e.errored,
        "collect_errors": e.collect_errors,
        "pass_rate": e.pass_rate,
        "ran": e.ran,
        "detail": e.detail,
    }


def _coverage_dict(measurement: SuiteMeasurement | None) -> dict[str, Any]:
    if measurement is None:
        return {}
    c = measurement.coverage
    return {
        "branch_coverage": c.branch_coverage,
        "statement_coverage": c.statement_coverage,
        "covered_branches": c.covered_branches,
        "total_branches": c.total_branches,
        "covered_statements": c.covered_statements,
        "total_statements": c.total_statements,
        "detail": c.detail,
    }
