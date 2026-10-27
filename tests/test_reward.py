"""Composite reward (SRS M8, FR-RW-01 to FR-RW-09).

Exact expected rewards for the six cases the plan and the prompt require: a
perfect suite, a hollow suite, invalid syntax, empty output, a suite aimed at
the wrong target, and a suite that fails on the correct implementation.
Short-circuited cases never reach the sandbox, so they run without Docker.
"""

import json
from pathlib import Path

import pytest

from rlvr_testgen.metrics.extraction import extract_code
from rlvr_testgen.metrics.structure import analyse
from rlvr_testgen.rewards.base import (
    ComponentValue,
    Evidence,
    count_tokens,
    length_penalty,
    triviality_penalty,
)
from rlvr_testgen.rewards.composite import (
    STAGE_EMPTY,
    STAGE_NO_TESTS,
    STAGE_PARSE,
    STAGE_REFERENCE_FAILED,
    CompositeReward,
)
from rlvr_testgen.rewards.config import ConfigError, RewardConfig
from rlvr_testgen.sandbox.factory import backend_available, make_executor

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs" / "reward"
requires_docker = pytest.mark.skipif(
    not backend_available(), reason="sandbox backend not available"
)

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

HOLLOW = """
def test_it_runs():
    classify(7)


def test_it_runs_again():
    classify(-1)
    classify(0)
"""


class TestConfig:
    def test_default_matches_appendix_b(self) -> None:
        config = RewardConfig.default()
        assert config.weights == {
            "validity": 0.10,
            "execution": 0.10,
            "passes_on_correct": 0.20,
            "branch_coverage": 0.20,
            "mutation_score": 0.40,
        }
        assert (config.triviality_coefficient, config.length_coefficient) == (0.30, 0.10)
        assert config.length_threshold_tokens == 600
        assert config.provisional is True
        assert config.max_mutants == 20

    def test_no_value_has_a_source_code_default(self) -> None:
        """FR-RW-06: every field must come from configuration."""
        with pytest.raises(ConfigError, match="missing"):
            RewardConfig.from_mapping({"name": "x"})

    def test_digest_changes_with_any_value(self) -> None:
        base = RewardConfig.default()
        assert base.with_weight("validity", 0.11).digest != base.digest
        assert RewardConfig.default().digest == base.digest

    def test_ablation_differs_only_in_mutation_weight(self) -> None:
        default = RewardConfig.from_yaml(CONFIG_DIR / "default.yaml").to_dict()
        ablation = RewardConfig.from_yaml(CONFIG_DIR / "coverage_ablation.yaml").to_dict()
        differing = {k for k in default if default[k] != ablation[k]}
        assert differing == {"name", "weights"}
        assert ablation["weights"]["mutation_score"] == 0.0
        others = {k: v for k, v in ablation["weights"].items() if k != "mutation_score"}
        assert others == {k: v for k, v in default["weights"].items() if k != "mutation_score"}

    def test_unknown_criterion_is_rejected(self) -> None:
        payload = RewardConfig.default().to_dict()
        payload["triviality_criteria"] = ["no_assertion", "made_up"]
        with pytest.raises(ConfigError, match="made_up"):
            RewardConfig.from_mapping(payload)

    def test_all_shipped_configs_load(self) -> None:
        for path in CONFIG_DIR.glob("*.yaml"):
            assert RewardConfig.from_yaml(path).name == path.stem


def _evidence(code: str, name: str = "classify") -> Evidence:
    extraction = extract_code(code)
    return Evidence(extraction, extraction.code, analyse(extraction.code, name), None)


class TestPenalties:
    def test_no_assertion_is_full_penalty(self) -> None:
        penalty = triviality_penalty(_evidence(HOLLOW), RewardConfig.default())
        assert penalty.raw == 1.0
        assert penalty.weighted == pytest.approx(0.30)
        assert "no_assertion" in penalty.triggered_by

    def test_good_suite_is_not_penalised(self) -> None:
        assert triviality_penalty(_evidence(THOROUGH), RewardConfig.default()).raw == 0.0

    def test_partial_defect_fraction(self) -> None:
        code = THOROUGH + "\n\ndef test_type():\n    assert isinstance(classify(1), str)\n"
        penalty = triviality_penalty(_evidence(code), RewardConfig.default())
        assert penalty.raw == pytest.approx(0.25)
        assert penalty.triggered_by == ("type_only_assertion",)

    def test_length_zero_below_threshold(self) -> None:
        assert length_penalty(_evidence(THOROUGH), RewardConfig.default()).raw == 0.0

    def test_length_continuous_beyond_threshold(self) -> None:
        code = "\n".join(
            f"def test_{i}():\n    assert classify({i}) == 'positive'" for i in range(1, 120)
        )
        config = RewardConfig.default()
        tokens = count_tokens(code)
        assert tokens > config.length_threshold_tokens
        expected = min(1.0, (tokens - 600) / 600)
        assert length_penalty(_evidence(code), config).raw == pytest.approx(expected)

    def test_component_value_weighting(self) -> None:
        value = ComponentValue("mutation_score", 0.5, 0.4, True)
        assert value.weighted == pytest.approx(0.2)


class TestShortCircuitWithoutDocker:
    """These stages are reached before any container is provisioned."""

    @pytest.fixture
    def reward(self):
        with CompositeReward() as reward:
            yield reward

    def test_empty_output(self, reward: CompositeReward) -> None:
        result = reward.score("", function_code=CLASSIFY, function_name="classify")
        assert result.reward == 0.0
        assert result.short_circuit_stage == STAGE_EMPTY
        assert result.component("validity").evaluated
        assert not result.component("mutation_score").evaluated
        assert reward._executor is None  # never touched the sandbox

    def test_invalid_syntax(self, reward: CompositeReward) -> None:
        result = reward.score("def test_x(:\n", function_code=CLASSIFY, function_name="classify")
        assert result.reward == 0.0
        assert result.short_circuit_stage == STAGE_PARSE
        assert result.component("validity").raw == 0.0
        assert not any(c.evaluated for c in result.components if c.name != "validity")

    def test_no_tests(self, reward: CompositeReward) -> None:
        result = reward.score("x = classify(1)\n", function_code=CLASSIFY, function_name="classify")
        assert result.short_circuit_stage == STAGE_NO_TESTS
        assert result.reward == pytest.approx(0.10)  # it parses, nothing else

    def test_breakdown_is_serialisable(self, reward: CompositeReward) -> None:
        result = reward.score("", function_code=CLASSIFY, function_name="classify")
        payload = json.loads(json.dumps(result.to_dict()))
        assert payload["config_digest"] == RewardConfig.default().digest
        assert "catalogue version 1" in payload["mutation_note"]


@pytest.fixture(scope="module")
def docker_reward():
    executor = make_executor()
    executor.reap_orphans()
    executor.ensure_image()
    with CompositeReward(executor=executor) as reward:
        yield reward
    executor.close()


@pytest.mark.docker
@requires_docker
class TestExactRewards:
    def test_perfect_suite(self, docker_reward: CompositeReward) -> None:
        result = docker_reward.score(
            f"```python\n{THOROUGH}```", function_code=CLASSIFY, function_name="classify"
        )
        assert result.short_circuit_stage is None
        assert result.component("mutation_score").raw == pytest.approx(12 / 13)
        assert result.reward == pytest.approx(0.1 + 0.1 + 0.2 + 0.2 + 0.4 * 12 / 13)

    def test_hollow_suite(self, docker_reward: CompositeReward) -> None:
        result = docker_reward.score(HOLLOW, function_code=CLASSIFY, function_name="classify")
        assert result.component("branch_coverage").raw == 1.0
        assert result.component("mutation_score").raw == 0.0
        assert result.reward == pytest.approx(0.6 - 0.3)

    def test_wrong_target(self, docker_reward: CompositeReward) -> None:
        result = docker_reward.score(
            "def test_x():\n    assert sorted([2, 1]) == [1, 2]\n",
            function_code=CLASSIFY,
            function_name="classify",
        )
        assert result.component("branch_coverage").raw == 0.0
        assert result.reward == pytest.approx(0.4 - 0.3)

    def test_fails_on_correct_implementation(self, docker_reward: CompositeReward) -> None:
        result = docker_reward.score(
            "def test_w():\n    assert classify(1) == 'zero'\n",
            function_code=CLASSIFY,
            function_name="classify",
        )
        assert result.short_circuit_stage == STAGE_REFERENCE_FAILED
        mutation = result.component("mutation_score")
        assert (mutation.raw, mutation.evaluated) == (0.0, False)
        assert result.reward == pytest.approx(0.1 + 0.1 + 0.0 + 0.2 * 0.5)

    def test_deterministic(self, docker_reward: CompositeReward) -> None:
        """FR-RW-07: identical inputs give an identical scalar and breakdown."""
        first = docker_reward.score(THOROUGH, function_code=CLASSIFY, function_name="classify")
        second = docker_reward.score(THOROUGH, function_code=CLASSIFY, function_name="classify")
        assert first.reward == second.reward
        assert [c.to_dict() for c in first.components] == [c.to_dict() for c in second.components]
        assert first.mutation["outcomes"] == second.mutation["outcomes"]

    def test_ablation_config_drops_only_the_mutation_term(
        self, docker_reward: CompositeReward
    ) -> None:
        ablation = CompositeReward(
            RewardConfig.from_yaml(CONFIG_DIR / "coverage_ablation.yaml"),
            executor=docker_reward.executor,
        )
        thorough = ablation.score(THOROUGH, function_code=CLASSIFY, function_name="classify")
        hollow = ablation.score(HOLLOW, function_code=CLASSIFY, function_name="classify")
        assert thorough.reward == pytest.approx(0.6)
        assert thorough.component("mutation_score").raw == pytest.approx(12 / 13)  # still measured
        assert hollow.reward == pytest.approx(0.3)
