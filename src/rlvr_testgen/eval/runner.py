"""Wiring for evaluation runs: load splits, build the generator, run, persist.

Kept separate from :mod:`rlvr_testgen.eval.harness` so the harness itself has
no file-layout or backend knowledge and can be tested with in-memory data.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from datetime import UTC, datetime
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


def adapter_chain(spec: dict[str, Any]) -> list[str]:
    """``generator.adapters``: one path or an ordered list, repository-relative."""
    raw = spec.get("adapters") or []
    paths = [raw] if isinstance(raw, str) else list(raw)
    return [str(p) if Path(p).is_absolute() else str(REPO_ROOT / p) for p in paths]


def build_generator(spec: dict[str, Any]) -> Generator:
    backend = spec.get("backend", "stub")
    if backend == "stub":
        return StubGenerator()
    if backend == "llama.cpp-server":
        model_path = spec.get("model_path")
        if model_path and not Path(model_path).is_absolute():
            model_path = str((REPO_ROOT / model_path).resolve())
        return LlamaCppServerGenerator(
            os.environ.get("RLVR_LLAMA_URL", spec.get("base_url", "http://127.0.0.1:8089")),
            model_path=os.environ.get("RLVR_LLAMA_MODEL", model_path),
            parallel=int(os.environ.get("RLVR_LLAMA_PARALLEL", spec.get("parallel", 1))),
        )
    if backend == "transformers":
        from rlvr_testgen.models.generator import TransformersGenerator

        return TransformersGenerator(
            spec.get("model_id", "Qwen/Qwen2.5-Coder-1.5B-Instruct"),
            spec.get("revision"),
            adapters=adapter_chain(spec),
        )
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


def run_batch(
    config_path: str | Path,
    run_dir: str | Path,
    *,
    phases: tuple[str, ...] = ("generate", "score"),
    smoke: bool = False,
    batch_size: int = 16,
    workers: int = 2,
    shard: tuple[int, int] | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any] | None:
    """The batched path (:mod:`rlvr_testgen.eval.batch`). Resumable per phase.

    ``shard=(k, n)`` keeps every n-th planned task starting at k, so n hosts
    can split one evaluation; ``scripts/merge_shards.py`` recombines them.
    """
    from rlvr_testgen.eval import batch
    from rlvr_testgen.eval.harness import _load_records, build_manifest, summarise

    config = EvalConfig.from_yaml(config_path)
    if smoke:
        config = config.smoke()
    reward_path = str(REPO_ROOT / config.reward_path)
    prompt = PromptTemplate.from_yaml(REPO_ROOT / config.prompt_path)
    splits = load_splits(config.splits)
    training = {e.id: e for e in splits.get(TRAINING_SPLIT, [])}
    exemplars = prompt.resolve_exemplars(training) if prompt.exemplar_ids else []
    planned = batch.plan_tasks(config, splits, frozenset(e.id for e in exemplars))
    if shard is not None:
        index, count = shard
        if not 0 <= index < count:
            msg = f"shard {index} of {count} does not exist"
            raise ValueError(msg)
        planned = planned[index::count]
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = run_dir / "manifest.json"
    log(json.dumps(config.to_dict(), indent=2))
    log(f"eval config digest {config.digest}; {len(planned)} tasks planned")

    manifest: dict[str, Any] | None = None
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["eval_config_digest"] != config.digest:
            msg = (
                "run directory belongs to a different evaluation configuration; refusing to resume"
            )
            raise ValueError(msg)

    if "generate" in phases:
        generator = build_generator(config.generator)
        if manifest is None:
            with CompositeReward(RewardConfig.from_yaml(reward_path)) as reward:
                manifest = build_manifest(
                    run_dir.name,
                    config,
                    reward,
                    prompt,
                    [e.id for e in exemplars],
                    {**generator.describe(), "path": "eval.batch"},
                )
            manifest["shard"] = list(shard) if shard is not None else None
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        generate_batch = getattr(generator, "generate_batch", None)
        if generate_batch is None:
            msg = f"generator backend {config.generator.get('backend')!r} has no batched mode"
            raise ValueError(msg)
        batch.generate_all(
            config,
            lambda prompts, n, seed: generate_batch(prompts, n, config.decoding, seed),
            planned,
            prompt,
            exemplars,
            run_dir,
            batch_size=batch_size,
            log=log,
        )

    if "score" in phases:
        if manifest is None:
            msg = "no manifest.json: run the generate phase first"
            raise ValueError(msg)
        # Scoring may happen on a different host from generation (e.g. GPU
        # generation on Kaggle, Docker scoring on the laptop), so every scoring
        # session records its own sandbox; per-record backends are in each
        # reward's ``sandbox_backend`` as well.
        from rlvr_testgen.sandbox.factory import make_executor

        probe = make_executor()
        try:
            session = {
                "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "workers": workers,
                "sandbox": probe.isolation_report(),
            }
        finally:
            probe.close()
        manifest.setdefault("scoring_sessions", []).append(session)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        tasks = {task.id: task for _, task in planned}
        batch.score_all(
            run_dir,
            tasks,
            reward_path,
            workers=workers,
            run_id=str(manifest["run_id"]),
            cache_dir=str(REPO_ROOT / "data" / "cache" / "mutants"),
            log=log,
        )
        summary = summarise(_load_records(run_dir / batch.RECORDS), config, manifest)
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        log(f"run directory: {run_dir}")
        return summary
    return None
