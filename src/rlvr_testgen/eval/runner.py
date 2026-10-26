"""Wiring for evaluation runs: load splits, build the generator, run, persist.

Kept separate from :mod:`rlvr_testgen.eval.harness` so the harness itself has
no file-layout or backend knowledge and can be tested with in-memory data.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from rlvr_testgen.data.loaders import read_parquet
from rlvr_testgen.data.schema import TestGenExample
from rlvr_testgen.eval.harness import REPO_ROOT, EvalConfig, evaluate, run_identifier
from rlvr_testgen.eval.prompts import TRAINING_SPLIT, PromptTemplate
from rlvr_testgen.models.generator import Generator, LlamaCppServerGenerator, StubGenerator
from rlvr_testgen.rewards.composite import CompositeReward
from rlvr_testgen.rewards.config import RewardConfig

PROCESSED = REPO_ROOT / "data" / "processed"
RUNS = REPO_ROOT / "experiments" / "runs"


def load_splits(names: tuple[str, ...]) -> dict[str, list[TestGenExample]]:
    splits: dict[str, list[TestGenExample]] = {}
    for name in {*names, TRAINING_SPLIT}:
        path = PROCESSED / f"{name}.parquet"
        splits[name] = read_parquet(path) if path.is_file() else []
    return splits


def build_generator(spec: dict[str, Any]) -> Generator:
    backend = spec.get("backend", "stub")
    if backend == "stub":
        return StubGenerator()
    if backend == "llama.cpp-server":
        model_path = spec.get("model_path")
        if model_path and not Path(model_path).is_absolute():
            model_path = str((REPO_ROOT / model_path).resolve())
        return LlamaCppServerGenerator(
            spec.get("base_url", "http://127.0.0.1:8089"), model_path=model_path
        )
    if backend == "transformers":
        from rlvr_testgen.models.generator import TransformersGenerator

        return TransformersGenerator(spec.get("model_id", "Qwen/Qwen2.5-Coder-1.5B-Instruct"))
    raise ValueError(f"unknown generator backend {backend!r}")


def run(
    config_path: str | Path,
    *,
    smoke: bool = False,
    resume: str | Path | None = None,
    generator: Generator | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    config = EvalConfig.from_yaml(config_path)
    if smoke:
        config = config.smoke()
    reward_config = RewardConfig.from_yaml(REPO_ROOT / config.reward_path)
    prompt = PromptTemplate.from_yaml(REPO_ROOT / config.prompt_path)

    # FR-UI-02: the resolved configuration and its hash, before any work.
    log(json.dumps(config.to_dict(), indent=2))
    log(f"eval config digest   {config.digest}")
    log(f"reward config digest {reward_config.digest} ({reward_config.name})")
    log(f"prompt digest        {prompt.digest} ({prompt.name})")

    splits = load_splits(config.splits)
    training = {e.id: e for e in splits.get(TRAINING_SPLIT, [])}
    run_dir = Path(resume) if resume else RUNS / run_identifier(config)
    with CompositeReward(
        reward_config, cache_dir=REPO_ROOT / "data" / "cache" / "mutants"
    ) as reward:
        summary = evaluate(
            config,
            generator or build_generator(config.generator),
            splits,
            reward,
            prompt,
            run_dir,
            training=training,
            log=log,
        )
    log(f"run directory: {run_dir}")
    return summary
