"""End-to-end integration: task -> prompt -> generator -> reward -> summary.

Uses a STUB generator, never a language model: these tests verify the
pipeline, not model quality. The Docker-backed test runs the real reward in
the real sandbox; the rest is pure.
"""

import json
from pathlib import Path

import pytest

from rlvr_testgen.data.schema import TestGenExample
from rlvr_testgen.eval.harness import (
    EvalConfig,
    evaluate,
    pass_at_k,
    select_tasks,
)
from rlvr_testgen.eval.prompts import PromptError, PromptTemplate
from rlvr_testgen.models.generator import DecodingConfig, StubGenerator
from rlvr_testgen.rewards.composite import CompositeReward
from rlvr_testgen.rewards.config import RewardConfig
from rlvr_testgen.sandbox.factory import backend_available, make_executor

requires_docker = pytest.mark.skipif(
    not backend_available(), reason="sandbox backend not available"
)
REPO = Path(__file__).resolve().parents[1]


def example(task_id: str, source: str = "mbpp") -> TestGenExample:
    code = 'def sign_label(x):\n    if x < 0:\n        return "neg"\n    return "pos"\n'
    return TestGenExample(
        id=task_id,
        source=source,
        function_code=code,
        function_name="sign_label",
        docstring=None,
        reference_solution=code,
        reference_tests='def test_sign_label():\n    assert sign_label(2) == "pos"\n',
        imports=[],
    )


GOOD = (
    "```python\n"
    'def test_neg():\n    assert sign_label(-1) == "neg"\n\n'
    'def test_zero():\n    assert sign_label(0) == "pos"\n\n'
    'def test_pos():\n    assert sign_label(5) == "pos"\n'
    "```"
)
HOLLOW = "def test_runs():\n    sign_label(3)\n    sign_label(-2)\n"


def config(**overrides) -> EvalConfig:
    base = {
        "name": "integration",
        "baseline": "B0",
        "prompt_path": "configs/prompts/zero_shot.yaml",
        "reward_path": "configs/reward/default.yaml",
        "splits": ("mbpp", "humaneval"),
        "tasks_per_split": 2,
        "selection_seed": 7,
        "samples_per_task": 2,
        "pass_threshold": 0.5,
        "decoding": DecodingConfig(temperature=0.8, top_p=0.95, max_new_tokens=64, seed=1),
        "generator": {"backend": "stub"},
    }
    base.update(overrides)
    return EvalConfig(**base)


class TestPure:
    def test_pass_at_k_matches_known_values(self) -> None:
        assert pass_at_k(5, 0, 1) == 0.0
        assert pass_at_k(5, 5, 1) == 1.0
        assert pass_at_k(5, 1, 1) == pytest.approx(0.2)
        assert pass_at_k(5, 1, 5) == 1.0
        assert pass_at_k(10, 3, 2) == pytest.approx(1 - (7 * 6) / (10 * 9))

    def test_selection_is_deterministic_and_order_independent(self) -> None:
        pool = [example(f"mbpp/{i}") for i in range(20)]
        first = [e.id for e in select_tasks(pool, 5, 3)]
        assert first == [e.id for e in select_tasks(list(reversed(pool)), 5, 3)]
        assert first != [e.id for e in select_tasks(pool, 5, 4)]

    def test_selection_excludes_exemplars(self) -> None:
        pool = [example(f"mbpp/{i}") for i in range(5)]
        chosen = select_tasks(pool, None, 1, frozenset({"mbpp/2"}))
        assert "mbpp/2" not in {e.id for e in chosen}

    def test_few_shot_exemplars_must_be_training_split(self) -> None:
        prompt = PromptTemplate("t", "sys", "{function_name}\n{function_code}", ("humaneval-0",))
        with pytest.raises(PromptError, match="training split"):
            prompt.resolve_exemplars({"humaneval-0": example("humaneval-0", "humaneval")})

    def test_prompt_contains_function_and_instruction(self) -> None:
        prompt = PromptTemplate.from_yaml(REPO / "configs/prompts/few_shot.yaml")
        exemplar = example("mbpp/9")
        messages = prompt.messages(example("mbpp/1"), [exemplar])
        assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
        assert "def sign_label" in messages[-1]["content"]
        assert "Do not redefine" in messages[-1]["content"]
        assert messages[2]["content"].startswith("```python")

    def test_shipped_eval_configs_load(self) -> None:
        for path in (REPO / "configs/eval").glob("*.yaml"):
            loaded = EvalConfig.from_yaml(path)
            assert loaded.digest
            assert loaded.smoke().tasks_per_split == 1


@pytest.mark.docker
@requires_docker
def test_end_to_end_with_stub_generator(tmp_path: Path) -> None:
    executor = make_executor()
    executor.ensure_image()
    splits = {
        "mbpp": [example("mbpp/1"), example("mbpp/2")],
        "humaneval": [example("humaneval-1", "humaneval")],
    }
    responses = {0: GOOD, 1: HOLLOW}
    generator = StubGenerator(lambda _messages, i: responses[i])
    prompt = PromptTemplate.from_yaml(REPO / "configs/prompts/zero_shot.yaml")
    run_dir = tmp_path / "run"
    with CompositeReward(RewardConfig.default(), executor=executor) as reward:
        summary = evaluate(config(), generator, splits, reward, prompt, run_dir, log=lambda _: None)

        records = [
            json.loads(line) for line in (run_dir / "records.jsonl").read_text().splitlines()
        ]
        assert len(records) == 6  # 3 tasks x 2 samples
        assert {r["run_id"] for r in records} == {"run"}
        mbpp = summary["splits"]["mbpp"]
        assert mbpp["tasks"] == 2
        assert mbpp["candidates"] == 4
        # one good and one hollow sample per task
        assert mbpp["metrics"]["validity_rate"]["mean"] == pytest.approx(0.5)
        assert mbpp["metrics"]["pass@1"]["mean"] == pytest.approx(0.5)
        assert mbpp["metrics"]["branch_coverage"]["mean"] == pytest.approx(1.0)
        assert summary["eval_config_digest"] == config().digest
        assert summary["reward_config_digest"] == RewardConfig.default().digest

        # Resume: nothing left to do, nothing rewritten.
        again = evaluate(config(), generator, splits, reward, prompt, run_dir, log=lambda _: None)
    assert len((run_dir / "records.jsonl").read_text().splitlines()) == 6
    assert again["splits"] == summary["splits"]
    executor.close()


def test_resume_refuses_a_different_configuration(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "manifest.json").write_text(
        json.dumps({"run_id": "x", "eval_config_digest": "other"})
    )
    prompt = PromptTemplate.from_yaml(REPO / "configs/prompts/zero_shot.yaml")
    with CompositeReward() as reward, pytest.raises(ValueError, match="refusing to resume"):
        evaluate(config(), StubGenerator(), {}, reward, prompt, run_dir, log=lambda _: None)
