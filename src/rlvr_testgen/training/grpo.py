"""GRPO integration (SRS M12). NOT EXECUTED in this repository yet.

What is here and tested: the adapter that turns the composite reward into the
reward-function signature TRL's ``GRPOTrainer`` expects, with the measurement
contract enforced (a sandbox harness failure is never handed to the optimiser
as a genuine zero), and the per-component logging the monitor needs.

What is here and NOT executed: :func:`train`, which wires Unsloth + TRL on a
free hosted GPU. It is written against the TRL ``GRPOTrainer`` interface and
the Unsloth ``FastLanguageModel`` API, imports them lazily, and has never been
run - no GPU was available during development. It must be smoke-tested
(``smoke: true`` in the config) before any full run, per FR-UI-03 and
FR-GR-12. See ``docs/training_runbook.md``.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from rlvr_testgen.rewards.composite import CompositeReward, RewardResult

RewardFn = Callable[..., list[float | None]]


@dataclass(slots=True)
class RewardLog:
    """Everything the monitor and the hacking analysis need from one batch."""

    rewards: list[float | None] = field(default_factory=list)
    components: dict[str, list[float]] = field(default_factory=dict)
    measurement_failures: int = 0
    stages: dict[str, int] = field(default_factory=dict)

    def record(self, result: RewardResult) -> None:
        for component in result.components:
            self.components.setdefault(component.name, []).append(component.raw)
        stage = result.short_circuit_stage or "full"
        self.stages[stage] = self.stages.get(stage, 0) + 1

    def summary(self) -> dict[str, float]:
        valid = [r for r in self.rewards if r is not None]
        out = {
            "reward_mean": statistics.fmean(valid) if valid else 0.0,
            "measurement_failures": float(self.measurement_failures),
        }
        for name, values in self.components.items():
            out[f"component/{name}"] = statistics.fmean(values) if values else 0.0
        return out


def make_trl_reward_fn(
    reward: CompositeReward,
    *,
    log: RewardLog | None = None,
    on_result: Callable[[str, str, RewardResult], None] | None = None,
) -> RewardFn:
    """Adapt :class:`CompositeReward` to TRL's ``reward_funcs`` signature.

    TRL calls ``fn(prompts, completions, **dataset_columns)``. The dataset must
    carry ``function_code`` and ``function_name`` columns. Completions may be
    plain strings or chat-format lists of messages.

    A sandbox harness failure returns ``None`` - TRL treats it as a missing
    reward rather than a measured zero - because "we failed to measure" must
    never be learned as "your tests were worthless" (sandbox/result.py).
    """

    def reward_fn(
        prompts: Sequence[Any],
        completions: Sequence[Any],
        function_code: Sequence[str],
        function_name: Sequence[str],
        **_: Any,
    ) -> list[float | None]:
        scores: list[float | None] = []
        for prompt, completion, code, name in zip(
            prompts, completions, function_code, function_name, strict=True
        ):
            text = _completion_text(completion)
            result = reward.score(text, function_code=code, function_name=name)
            value: float | None = None if result.measurement_failed else result.reward
            if log is not None:
                log.rewards.append(value)
                log.record(result)
                if value is None:
                    log.measurement_failures += 1
            if on_result is not None:
                on_result(str(prompt), text, result)
            scores.append(value)
        return scores

    return reward_fn


def _completion_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, Sequence) and completion and isinstance(completion[-1], Mapping):
        return str(completion[-1].get("content", ""))
    return str(completion)


def group_std_mean(rewards: Sequence[float | None], group_size: int) -> float:
    """Mean within-group standard deviation: the exploration diagnostic (FR-GR-06)."""
    stds = []
    for start in range(0, len(rewards), group_size):
        group = [
            r for r in rewards[start : start + group_size] if r is not None and not math.isnan(r)
        ]
        if len(group) > 1:
            stds.append(statistics.pstdev(group))
    return statistics.fmean(stds) if stds else 0.0


def train(
    config: Mapping[str, Any],
) -> None:  # pragma: no cover - requires a GPU and `train` extras
    """Run GRPO with Unsloth + TRL. NOT EXECUTED; see the module docstring."""
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer  # type: ignore[import-not-found]
    from unsloth import FastLanguageModel  # type: ignore[import-not-found]

    from rlvr_testgen.data.loaders import read_parquet
    from rlvr_testgen.eval.prompts import PromptTemplate
    from rlvr_testgen.rewards.config import RewardConfig

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=config["model"]["warm_start"],
        max_seq_length=int(config["model"]["max_seq_length"]),
        load_in_4bit=bool(config["model"]["load_in_4bit"]),
    )
    model = FastLanguageModel.get_peft_model(model, **config["lora"])
    prompt = PromptTemplate.from_yaml(config["prompt"])
    examples = read_parquet(config["train_split"])
    if config.get("smoke"):
        examples = examples[: int(config["smoke_examples"])]
    dataset = Dataset.from_list(
        [
            {
                "prompt": prompt.messages(e),
                "function_code": e.reference_solution,
                "function_name": e.function_name,
            }
            for e in examples
        ]
    )
    reward = CompositeReward(RewardConfig.from_yaml(config["reward"]))
    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[make_trl_reward_fn(reward)],
        args=GRPOConfig(**config["grpo"]),
        train_dataset=dataset,
    )
    trainer.train(resume_from_checkpoint=config.get("resume_from_checkpoint"))
