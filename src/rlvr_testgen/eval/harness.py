"""The single evaluation path (SRS M15, FR-EV-01 to FR-EV-10, FR-BL-04).

Every configuration - prompting baselines now, fine-tuned and RL policies
later - is evaluated by :func:`evaluate`, with the same metric code the reward
uses. There is no second evaluation path (FR-BL-04).

Runs are resumable and append-only. Each sample is written to
``records.jsonl`` as soon as it is scored, so an interrupted CPU run loses at
most one sample; re-running with the same run directory skips what is done.
Nothing in this module deletes or rewrites a record (FR-EV-10, NFR-DB-03).

Metrics follow SRS Appendix D. Aggregates are reported per split - never
across splits - as the mean and standard deviation over tasks (FR-EV-06), and
every summary carries its run identifier and configuration digests (FR-EV-09).
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
import subprocess
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from rlvr_testgen.data.schema import TestGenExample
from rlvr_testgen.eval.prompts import PromptTemplate
from rlvr_testgen.models.generator import DecodingConfig, GenerationError, Generator
from rlvr_testgen.rewards.composite import CompositeReward

REPO_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True, slots=True)
class EvalConfig:
    name: str
    baseline: str
    prompt_path: str
    reward_path: str
    splits: tuple[str, ...]
    tasks_per_split: int | None
    selection_seed: int
    samples_per_task: int
    pass_threshold: float
    decoding: DecodingConfig
    generator: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str | Path) -> EvalConfig:
        return cls.from_dict(yaml.safe_load(Path(path).read_text(encoding="utf-8"))["eval"])

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> EvalConfig:
        """The ``eval:`` mapping of a config file, or ``to_dict()`` output."""
        decoding = raw["decoding"]
        return cls(
            name=str(raw["name"]),
            baseline=str(raw["baseline"]),
            prompt_path=str(raw["prompt"]),
            reward_path=str(raw["reward"]),
            splits=tuple(raw["splits"]),
            tasks_per_split=raw.get("tasks_per_split"),
            selection_seed=int(raw["selection_seed"]),
            samples_per_task=int(raw["samples_per_task"]),
            pass_threshold=float(raw["pass_threshold"]),
            decoding=DecodingConfig(
                temperature=float(decoding["temperature"]),
                top_p=float(decoding["top_p"]),
                max_new_tokens=int(decoding["max_new_tokens"]),
                seed=int(decoding["seed"]),
                stop=tuple(decoding.get("stop") or ()),
            ),
            generator=dict(raw.get("generator") or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "baseline": self.baseline,
            "prompt": self.prompt_path,
            "reward": self.reward_path,
            "splits": list(self.splits),
            "tasks_per_split": self.tasks_per_split,
            "selection_seed": self.selection_seed,
            "samples_per_task": self.samples_per_task,
            "pass_threshold": self.pass_threshold,
            "decoding": self.decoding.to_dict(),
            "generator": self.generator,
        }

    @property
    def digest(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()

    def smoke(self) -> EvalConfig:
        """FR-UI-03: identical code path, reduced input."""
        return EvalConfig(
            name=f"{self.name}-smoke",
            baseline=self.baseline,
            prompt_path=self.prompt_path,
            reward_path=self.reward_path,
            splits=self.splits,
            tasks_per_split=1,
            selection_seed=self.selection_seed,
            samples_per_task=min(2, self.samples_per_task),
            pass_threshold=self.pass_threshold,
            decoding=self.decoding,
            generator=self.generator,
        )


def select_tasks(
    examples: Sequence[TestGenExample],
    count: int | None,
    seed: int,
    exclude: frozenset[str] = frozenset(),
) -> list[TestGenExample]:
    """Deterministic, seeded, order-independent selection.

    Ranking by a hash of (seed, id) gives every task the same chance of
    selection, does not depend on the order the split was loaded in, and needs
    no random-number generator.
    """
    pool = [e for e in examples if e.id not in exclude]
    ranked = sorted(pool, key=lambda e: hashlib.sha256(f"{seed}:{e.id}".encode()).hexdigest())
    return ranked if count is None else ranked[:count]


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator (Chen et al., 2021)."""
    if n - c < k:
        return 1.0
    return 1.0 - math.prod(1.0 - k / i for i in range(n - c + 1, n + 1))


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _sha256_file(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def run_identifier(config: EvalConfig) -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"{config.name}-{stamp}-{config.digest[:8]}"


def build_manifest(
    run_id: str,
    config: EvalConfig,
    reward: CompositeReward,
    prompt: PromptTemplate,
    exemplar_ids: Sequence[str],
    generator: Mapping[str, Any],
) -> dict[str, Any]:
    """FR-EV-09 provenance, shared by the interactive and the batched path."""
    commit, dirty = _git("rev-parse", "HEAD"), bool(_git("status", "--porcelain"))
    if commit is None:
        # A hosted-GPU copy has no .git; scripts/package_kaggle.py records the
        # revision it packaged. Absent both, the commit stays None (unknown).
        stamp = REPO_ROOT / "SOURCE_REVISION.json"
        if stamp.is_file():
            revision = json.loads(stamp.read_text(encoding="utf-8"))
            commit, dirty = revision.get("git_commit"), bool(revision.get("git_dirty", True))
    return {
        "run_id": run_id,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "eval_config": config.to_dict(),
        "eval_config_digest": config.digest,
        "reward_config_digest": reward.config.digest,
        "reward_config_name": reward.config.name,
        "prompt": prompt.to_dict(),
        "prompt_digest": prompt.digest,
        "exemplars": list(exemplar_ids),
        "generator": dict(generator),
        "sandbox": reward.executor.isolation_report(),
        "git_commit": commit,
        "git_dirty": dirty,
        "lockfile_sha256": _sha256_file(REPO_ROOT / "uv.lock"),
    }


def _load_records(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # a torn final line from an interrupted write
    return records


def evaluate(
    config: EvalConfig,
    generator: Generator,
    splits: Mapping[str, Sequence[TestGenExample]],
    reward: CompositeReward,
    prompt: PromptTemplate,
    run_dir: Path,
    *,
    training: Mapping[str, TestGenExample] | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Generate, score and aggregate. Resumes from ``run_dir`` if it exists."""
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = run_dir / "manifest.json"
    records_path = run_dir / "records.jsonl"

    exemplars = prompt.resolve_exemplars(training or {}) if prompt.exemplar_ids else []
    exclude = frozenset(e.id for e in exemplars)

    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["eval_config_digest"] != config.digest:
            msg = (
                "run directory belongs to a different evaluation configuration; refusing to resume"
            )
            raise ValueError(msg)
        run_id = manifest["run_id"]
        log(f"resuming run {run_id}")
    else:
        run_id = run_dir.name
        manifest = build_manifest(
            run_id,
            config,
            reward,
            prompt,
            [e.id for e in exemplars],
            generator.describe(),
        )
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    done = {(r["split"], r["task_id"], r["sample"]) for r in _load_records(records_path)}
    with records_path.open("a", encoding="utf-8") as sink:
        for split_name in config.splits:
            tasks = select_tasks(
                splits.get(split_name, ()), config.tasks_per_split, config.selection_seed, exclude
            )
            log(f"[{split_name}] {len(tasks)} tasks x {config.samples_per_task} samples")
            for index, task in enumerate(tasks, start=1):
                missing = [
                    s
                    for s in range(config.samples_per_task)
                    if (split_name, task.id, s) not in done
                ]
                if not missing:
                    continue
                messages = prompt.messages(task, exemplars)
                try:
                    generations = generator.generate(
                        messages, config.samples_per_task, config.decoding
                    )
                except GenerationError as exc:
                    log(f"  generation failed for {task.id}: {exc}")
                    continue
                for sample, generation in enumerate(generations):
                    if sample not in missing:
                        continue
                    started = time.perf_counter()
                    result = reward.score(
                        generation.text,
                        function_code=task.reference_solution,
                        function_name=task.function_name,
                    )
                    record = {
                        "run_id": run_id,
                        "split": split_name,
                        "task_id": task.id,
                        "sample": sample,
                        "generation": generation.to_dict(),
                        "reward": result.to_dict(),
                        "scoring_seconds": time.perf_counter() - started,
                    }
                    sink.write(json.dumps(record) + "\n")
                    sink.flush()
                log(
                    f"  {index}/{len(tasks)} {task.id}: "
                    f"rewards {[round(g, 2) for g in _latest_rewards(records_path, split_name, task.id)]}"
                )

    summary = summarise(_load_records(records_path), config, manifest)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _latest_rewards(path: Path, split: str, task_id: str) -> list[float]:
    return [
        float(r["reward"]["reward"])
        for r in _load_records(path)
        if r["split"] == split and r["task_id"] == task_id
    ]


def candidate_metrics(reward: Mapping[str, Any]) -> dict[str, float | bool]:
    """Appendix D metrics for one scored candidate."""
    inventory = reward.get("inventory") or {}
    execution = reward.get("execution") or {}
    coverage = reward.get("coverage") or {}
    mutation = reward.get("mutation") or {}
    valid = bool(
        inventory.get("parses")
        and inventory.get("assertion_count", 0) > 0
        and inventory.get("target_reference_lines")
    )
    executed = bool(execution.get("ran"))
    return {
        "valid": valid,
        "executed": executed,
        "pass_rate": float(execution.get("pass_rate", 0.0)) if executed else 0.0,
        "branch_coverage": float(coverage.get("branch_coverage", 0.0)) if executed else 0.0,
        "mutation_score": float(mutation.get("score", 0.0)),
        "mutation_contributes": bool(mutation.get("contributes", False)),
        "reward": float(reward.get("reward", 0.0)),
        "measurement_failed": bool(reward.get("measurement_failed", False)),
        "target_mocked": "target_mocked" in (inventory.get("detections") or []),
    }


def _mean_std(values: Sequence[float]) -> dict[str, float | int]:
    if not values:
        return {"mean": 0.0, "std": 0.0, "n": 0}
    return {
        "mean": statistics.fmean(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "n": len(values),
    }


def summarise(
    records: Sequence[Mapping[str, Any]], config: EvalConfig, manifest: Mapping[str, Any]
) -> dict[str, Any]:
    by_split: dict[str, dict[str, list[Mapping[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for record in records:
        by_split[record["split"]][record["task_id"]].append(record)

    splits: dict[str, Any] = {}
    for split_name, tasks in sorted(by_split.items()):
        per_task: dict[str, list[float]] = defaultdict(list)
        totals = {
            "candidates": 0,
            "measurement_failed": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
        }
        contributing_scores: list[float] = []
        target_mocked = 0
        for task_records in tasks.values():
            metrics = [candidate_metrics(r["reward"]) for r in task_records]
            n = len(metrics)
            successes = sum(
                1 for m in metrics if float(m["mutation_score"]) >= config.pass_threshold
            )
            valid = [m for m in metrics if m["valid"]]
            executed_valid = [m for m in valid if m["executed"]]
            executed = [m for m in metrics if m["executed"]]
            per_task["validity_rate"].append(len(valid) / n)
            per_task["execution_rate"].append(len(executed_valid) / len(valid) if valid else 0.0)
            per_task["pass_rate"].append(
                statistics.fmean(float(m["pass_rate"]) for m in executed) if executed else 0.0
            )
            per_task["branch_coverage"].append(
                statistics.fmean(float(m["branch_coverage"]) for m in metrics)
            )
            per_task["mutation_score"].append(
                statistics.fmean(float(m["mutation_score"]) for m in metrics)
            )
            per_task["reward"].append(statistics.fmean(float(m["reward"]) for m in metrics))
            per_task["pass@1"].append(pass_at_k(n, successes, 1))
            if n >= 5:
                per_task["pass@5"].append(pass_at_k(n, successes, 5))
            contributing_scores.extend(
                float(m["mutation_score"]) for m in metrics if m["mutation_contributes"]
            )
            totals["candidates"] += n
            totals["measurement_failed"] += sum(1 for m in metrics if m["measurement_failed"])
            target_mocked += sum(1 for m in metrics if m["target_mocked"])
            for r in task_records:
                totals["prompt_tokens"] += int(r["generation"].get("prompt_tokens", 0))
                totals["completion_tokens"] += int(r["generation"].get("completion_tokens", 0))
        splits[split_name] = {
            "tasks": len(tasks),
            **totals,
            "target_mocked_candidates": target_mocked,
            "metrics": {name: _mean_std(values) for name, values in per_task.items()},
            "mutation_score_over_contributing": _mean_std(contributing_scores),
        }
    return {
        "run_id": manifest["run_id"],
        "baseline": config.baseline,
        "eval_config_digest": config.digest,
        "reward_config_digest": manifest.get("reward_config_digest"),
        "prompt_digest": manifest.get("prompt_digest"),
        "git_commit": manifest.get("git_commit"),
        "generator": manifest.get("generator"),
        "pass_threshold": config.pass_threshold,
        "decoding": config.decoding.to_dict(),
        "samples_per_task": config.samples_per_task,
        "splits": splits,
        "aggregation": "mean and sample standard deviation over tasks, per split; never across splits",
    }
