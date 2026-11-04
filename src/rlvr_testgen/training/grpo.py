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

import json
import math
import statistics
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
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
    #: One row per reward call (one generation batch): the monitor's input.
    batches: list[dict[str, float]] = field(default_factory=list)

    def record(self, result: RewardResult) -> None:
        for component in result.components:
            self.components.setdefault(component.name, []).append(component.raw)
        stage = result.short_circuit_stage or "full"
        self.stages[stage] = self.stages.get(stage, 0) + 1

    def record_batch(
        self,
        prompts: Sequence[str],
        scores: Sequence[float | None],
        results: Sequence[RewardResult],
    ) -> None:
        """SRS M14 inputs for one batch: mean reward, mean WITHIN-GROUP reward
        standard deviation (groups = completions of the same prompt), and the
        mean raw mutation-score component."""
        groups: dict[str, list[float]] = {}
        for prompt, score in zip(prompts, scores, strict=True):
            if score is not None:
                groups.setdefault(prompt, []).append(score)
        stds = [statistics.pstdev(g) for g in groups.values() if len(g) > 1]
        measured = [s for s in scores if s is not None]
        mutation = [c.raw for r in results for c in r.components if c.name == "mutation_score"]
        self.batches.append(
            {
                "reward_mean": statistics.fmean(measured) if measured else 0.0,
                "group_std_mean": statistics.fmean(stds) if stds else 0.0,
                "mutation_mean": statistics.fmean(mutation) if mutation else 0.0,
            }
        )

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
    neutralise_failures: bool = False,
    pool: Any = None,
) -> RewardFn:
    """Adapt :class:`CompositeReward` to TRL's ``reward_funcs`` signature.

    TRL calls ``fn(prompts, completions, **dataset_columns)``. The dataset must
    carry ``function_code`` and ``function_name`` columns. Completions may be
    plain strings or chat-format lists of messages.

    A sandbox harness failure is reported as ``None``, because "we failed to
    measure" must never be learned as "your tests were worthless"
    (sandbox/result.py). BUT with a single reward function TRL sums the
    missing value to 0 (``nansum``) - exactly the forbidden reading. So for
    training, ``neutralise_failures=True`` replaces each failure with the mean
    of the MEASURED rewards for the same prompt, which gives that sample zero
    advantage within its GRPO group: nothing is learned from it either way.

    ``pool`` (an :class:`rlvr_testgen.eval.batch.ScoringPool`) scores the
    batch's completions in parallel worker processes instead of one by one.
    """

    def reward_fn(
        prompts: Sequence[Any],
        completions: Sequence[Any],
        function_code: Sequence[str],
        function_name: Sequence[str],
        **_: Any,
    ) -> list[float | None]:
        texts = [_completion_text(c) for c in completions]
        jobs = list(zip(texts, function_code, function_name, strict=True))
        if pool is not None:
            results = pool.score(jobs)
        else:
            results = [reward.score(t, function_code=c, function_name=n) for t, c, n in jobs]
        scores: list[float | None] = []
        for prompt, text, result in zip(prompts, texts, results, strict=True):
            value: float | None = None if result.measurement_failed else result.reward
            if log is not None:
                log.rewards.append(value)
                log.record(result)
                if value is None:
                    log.measurement_failures += 1
            if on_result is not None:
                on_result(str(prompt), text, result)
            scores.append(value)
        if log is not None:
            log.record_batch([str(p) for p in prompts], scores, results)
        if neutralise_failures:
            return list(neutralised([str(p) for p in prompts], scores))
        return scores

    return reward_fn


def neutralised(prompts: Sequence[str], scores: Sequence[float | None]) -> list[float]:
    """Replace each ``None`` by the mean measured reward of its prompt's group.

    A group with no measured reward gets one common value, so every member has
    zero advantage. The value is irrelevant then; 0.0 is used.
    """
    measured: dict[str, list[float]] = {}
    for prompt, score in zip(prompts, scores, strict=True):
        if score is not None:
            measured.setdefault(prompt, []).append(score)
    return [
        score
        if score is not None
        else (statistics.fmean(measured[prompt]) if prompt in measured else 0.0)
        for prompt, score in zip(prompts, scores, strict=True)
    ]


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


def deadline_reached(started: float, now: float, budget_s: float) -> bool:
    return now - started >= budget_s


def deadline_callback(budget_s: float) -> Any:  # pragma: no cover - needs transformers
    """Stop cleanly - with a checkpoint - before a hosted session is killed.

    A Kaggle session ends at 12 h; a run killed mid-step loses everything since
    the last ``save_steps``. At the budget, training stops after the current
    step and saves, so the next session resumes from exactly there.
    """
    import time

    from transformers import TrainerCallback

    class Deadline(TrainerCallback):  # type: ignore[misc]
        def __init__(self) -> None:
            self.started = time.monotonic()

        def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            if deadline_reached(self.started, time.monotonic(), budget_s):
                control.should_save = True
                control.should_training_stop = True
            return control

    return Deadline()


def resolve_warm_start(warm_start: str) -> tuple[str, str | None]:
    """A model id / directory, or a LoRA adapter directory (B2's output).

    Returns ``(base model, adapter directory or None)``. An adapter directory
    is recognised by its ``adapter_config.json``, which names the base model.
    """
    adapter_config = Path(warm_start) / "adapter_config.json"
    if adapter_config.is_file():
        base = json.loads(adapter_config.read_text(encoding="utf-8"))["base_model_name_or_path"]
        return str(base), warm_start
    return warm_start, None


def precision_flags(precision: str, *, cuda: bool, bf16_supported: bool) -> dict[str, bool]:
    """``auto``: bf16 where the GPU has it, fp16 on a T4, full precision on CPU."""
    if precision == "auto":
        precision = ("bf16" if bf16_supported else "fp16") if cuda else "fp32"
    if precision not in {"bf16", "fp16", "fp32"}:
        msg = f"unknown precision {precision!r}"
        raise ValueError(msg)
    return {"bf16": precision == "bf16", "fp16": precision == "fp16"}


def train(
    config: Mapping[str, Any],
    *,
    output_dir: str | None = None,
    max_steps: int | None = None,
    resume_from_checkpoint: str | bool | None = None,
    seed: int | None = None,
    time_budget_s: float | None = None,
) -> dict[str, Any]:  # pragma: no cover - requires a GPU and `train` extras
    """Run GRPO with TRL (``backend: peft``, default) or Unsloth + TRL.

    Returns the trainer's log history, the final step and the reward log, so
    the caller can save them next to the checkpoints. A smoke run is evidence
    that the loop, reward, checkpointing and resume work, NOT that the policy
    learned anything.
    """
    import torch
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    from rlvr_testgen.data.loaders import read_parquet
    from rlvr_testgen.eval.prompts import PromptTemplate
    from rlvr_testgen.rewards.config import RewardConfig

    backend = str(config.get("backend", "peft"))
    model_spec = config["model"]
    peft_config = None
    if backend == "unsloth":
        from unsloth import FastLanguageModel

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_spec["warm_start"],
            max_seq_length=int(model_spec["max_seq_length"]),
            load_in_4bit=bool(model_spec["load_in_4bit"]),
        )
        model = FastLanguageModel.get_peft_model(model, **config["lora"])
    elif backend == "peft":
        from peft import LoraConfig
        from transformers import AutoModelForCausalLM, AutoTokenizer

        cuda = torch.cuda.is_available()
        dtype = (
            (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
            if cuda
            else torch.float32
        )
        from rlvr_testgen.models.resolve import resolve_model

        base, adapters = resolve_warm_start(str(model_spec["warm_start"]))
        base = resolve_model(base)
        tokenizer = AutoTokenizer.from_pretrained(base)
        model = AutoModelForCausalLM.from_pretrained(
            base, dtype=dtype, device_map={"": 0} if cuda else None
        )
        if adapters is not None:
            # FR-GR-05: B3 starts from B2. Merge the SFT adapters into the
            # weights, then train a FRESH LoRA on top for GRPO.
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapters).merge_and_unload()
        peft_config = LoraConfig(task_type="CAUSAL_LM", **config["lora"])
    else:
        msg = f"unknown training backend {backend!r}"
        raise ValueError(msg)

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
    grpo_args = dict(config["grpo"])
    grpo_args.update(
        precision_flags(
            str(config.get("precision", "auto")),
            cuda=torch.cuda.is_available(),
            bf16_supported=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        )
    )
    if output_dir is not None:
        grpo_args["output_dir"] = output_dir
    if max_steps is not None:
        grpo_args["max_steps"] = max_steps
    if seed is not None:  # FR-EV-05: one run per seed, everything else identical
        grpo_args["seed"] = seed
    reward_log = RewardLog()
    reward = CompositeReward(RewardConfig.from_yaml(config["reward"]))
    workers = int(config.get("reward_workers", 1))
    pool = None
    if workers > 1:
        from rlvr_testgen.eval.batch import ScoringPool

        pool = ScoringPool(str(config["reward"]), workers)
    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[
            make_trl_reward_fn(reward, log=reward_log, neutralise_failures=True, pool=pool)
        ],
        args=GRPOConfig(**grpo_args),
        train_dataset=dataset,
        peft_config=peft_config,
        callbacks=[deadline_callback(time_budget_s)] if time_budget_s else None,
    )
    try:
        trainer.train(
            resume_from_checkpoint=resume_from_checkpoint
            if resume_from_checkpoint is not None
            else config.get("resume_from_checkpoint")
        )
        # The trained policy, for evaluation with the same harness as B0/B1.
        trainer.save_model(str(Path(grpo_args["output_dir"]) / "adapters"))
        sandbox = reward.executor.isolation_report()
    finally:
        reward.close()
        if pool is not None:
            pool.close()
    return {
        "global_step": int(trainer.state.global_step),
        "log_history": list(trainer.state.log_history),
        "reward_summary": reward_log.summary(),
        "rewards_scored": len(reward_log.rewards),
        "reward_batches": reward_log.batches,
        "measurement_failures": reward_log.measurement_failures,
        "sandbox": sandbox,
    }
