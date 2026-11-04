"""Two-phase evaluation for GPU hosts: batched generation, then parallel scoring.

The interactive harness (:mod:`rlvr_testgen.eval.harness`) generates and
scores one task at a time, which is right for a CPU pilot and far too slow for
the full splits on a GPU. This module splits the same work in two resumable
phases that write the SAME record format, so :func:`harness.summarise` and
``scripts/make_results.py`` treat both identically (one evaluation path,
FR-BL-04):

1. ``generate_all`` - every task's prompt, ``samples_per_task`` completions,
   batched on the GPU; appended to ``generations.jsonl``.
2. ``score_all`` - every completion scored by the composite reward, with a
   pool of worker processes; appended to ``records.jsonl``.

Parallel scoring on the process sandbox needs one unprivileged user per
worker (``rlvrsb0``, ``rlvrsb1``, ...): each worker's sandbox kills every
process of its own user after a run, and a shared user would let one worker's
cleanup kill another's measurement. ``ensure_sandbox_users`` creates them when
running as root (Colab, Kaggle).
"""

from __future__ import annotations

import json
import multiprocessing
import os
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from rlvr_testgen.data.schema import TestGenExample
from rlvr_testgen.eval.harness import EvalConfig, select_tasks
from rlvr_testgen.eval.prompts import PromptTemplate

GENERATIONS = "generations.jsonl"
RECORDS = "records.jsonl"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # a torn final line from an interrupted write
    return rows


def plan_tasks(
    config: EvalConfig,
    splits: Mapping[str, Sequence[TestGenExample]],
    exclude: frozenset[str],
) -> list[tuple[str, TestGenExample]]:
    planned = []
    for split in config.splits:
        for task in select_tasks(
            splits.get(split, ()), config.tasks_per_split, config.selection_seed, exclude
        ):
            planned.append((split, task))
    return planned


def generate_all(
    config: EvalConfig,
    batch_generate: Callable[[list[list[dict[str, str]]], int, int], list[list[dict[str, Any]]]],
    planned: Sequence[tuple[str, TestGenExample]],
    prompt: PromptTemplate,
    exemplars: Sequence[TestGenExample],
    run_dir: Path,
    *,
    batch_size: int = 16,
    log: Callable[[str], None] = print,
) -> int:
    """Phase 1. ``batch_generate(messages_list, n, seed)`` returns, per prompt, n
    ``Generation.to_dict()`` records."""
    path = run_dir / GENERATIONS
    done = {(r["split"], r["task_id"]) for r in _read_jsonl(path)}
    remaining = sum((s, t.id) not in done for s, t in planned)
    log(f"generation: {remaining} of {len(planned)} tasks remaining")
    written = 0
    with path.open("a", encoding="utf-8") as sink:
        # Batch boundaries are fixed over the PLANNED list and each batch's seed
        # is the config seed plus its offset, so a resumed run regenerates the
        # same batches with the same seeds instead of shifting them.
        for start in range(0, len(planned), batch_size):
            chunk = [
                (s, t) for s, t in planned[start : start + batch_size] if (s, t.id) not in done
            ]
            if not chunk:
                continue
            seed = config.decoding.seed + start
            outputs = batch_generate(
                [prompt.messages(task, exemplars) for _, task in chunk],
                config.samples_per_task,
                seed,
            )
            for (split, task), samples in zip(chunk, outputs, strict=True):
                for index, sample in enumerate(samples):
                    sink.write(
                        json.dumps(
                            {
                                "split": split,
                                "task_id": task.id,
                                "sample": index,
                                "batch_seed": seed,
                                "generation": sample,
                            }
                        )
                        + "\n"
                    )
                written += 1
            sink.flush()
            log(f"  generated {written}/{remaining} tasks")
    return written


def ensure_sandbox_users(count: int) -> list[str]:
    """Create one unprivileged user per scoring worker (root only). Returns usable names."""
    # Two runs on one host (B3 and B4 on one GPU each) need disjoint users: a
    # sweep kills every process of its user.
    prefix = os.environ.get("RLVR_SANDBOX_USER_PREFIX", "rlvrsb")
    names = [f"{prefix}{i}" for i in range(count)]
    if os.name != "posix" or os.geteuid() != 0:  # type: ignore[attr-defined,unused-ignore]
        return []
    import pwd

    usable = []
    for name in names:
        try:
            pwd.getpwnam(name)  # type: ignore[attr-defined,unused-ignore]
        except KeyError:
            subprocess.run(
                ["useradd", "--system", "--no-create-home", "--shell", "/usr/sbin/nologin", name],
                check=False,
                capture_output=True,
            )
        try:
            pwd.getpwnam(name)  # type: ignore[attr-defined,unused-ignore]
            usable.append(name)
        except KeyError:
            continue
    return usable


def _shares_sweep_user(users: int, workers: int) -> bool:
    from rlvr_testgen.sandbox.factory import default_backend

    root = os.name == "posix" and os.geteuid() == 0  # type: ignore[attr-defined,unused-ignore]
    return default_backend() == "process" and root and users < workers


_WORKER: dict[str, Any] = {}


def _init_worker(reward_path: str, user: str | None, cache_dir: str | None) -> None:
    from rlvr_testgen.rewards.composite import CompositeReward
    from rlvr_testgen.rewards.config import RewardConfig
    from rlvr_testgen.sandbox.factory import default_backend, make_executor

    executor: Any
    if default_backend() == "process" and user:
        from rlvr_testgen.sandbox.process import ProcessExecutor, ProcessSandboxConfig

        executor = ProcessExecutor(ProcessSandboxConfig(run_as_user=user))
    else:
        executor = make_executor()
    _WORKER["reward"] = CompositeReward(
        RewardConfig.from_yaml(reward_path), executor=executor, cache_dir=cache_dir
    )


def _score_text(job: tuple[Any, ...]) -> Any:
    """``(text, function_code, function_name[, extract])``."""
    text, function_code, function_name, *rest = job
    return _WORKER["reward"].score(
        text,
        function_code=function_code,
        function_name=function_name,
        extract=rest[0] if rest else True,
    )


def _score_one(job: tuple[dict[str, Any], str, str]) -> dict[str, Any]:
    row, function_code, function_name = job
    started = time.perf_counter()
    result = _score_text((row["generation"]["text"], function_code, function_name))
    return {
        **{k: row[k] for k in ("split", "task_id", "sample")},
        "generation": row["generation"],
        "reward": result.to_dict(),
        "scoring_seconds": time.perf_counter() - started,
    }


class ScoringPool:
    """Parallel composite-reward scoring in SPAWNED single-worker processes.

    One process per sandbox user, so each user's processes stay inside one
    worker and a sweep never reaches another worker's run. Spawned, not
    forked: the caller may be multi-threaded (a torch training process), and
    the process sandbox's ``preexec_fn`` is unsafe in a forked copy of one.
    Used by evaluation (:func:`score_all`) and by GRPO's reward function.
    """

    def __init__(
        self,
        reward_path: str,
        workers: int,
        *,
        cache_dir: str | None = None,
        log: Callable[[str], None] = print,
    ) -> None:
        users = ensure_sandbox_users(workers)
        if users:
            log(f"sandbox users: {', '.join(users)}")
        if _shares_sweep_user(len(users), workers):
            # As root, the process sandbox sweeps every process of its user
            # after a run; workers sharing one user would kill each other's runs.
            log(f"only {len(users)} sandbox users could be created: using fewer workers")
            workers = max(1, len(users))
        context = multiprocessing.get_context("spawn")
        self.pools = [
            ProcessPoolExecutor(
                max_workers=1,
                mp_context=context,
                initializer=_init_worker,
                initargs=(reward_path, users[i] if i < len(users) else None, cache_dir),
            )
            for i in range(max(1, workers))
        ]

    @property
    def workers(self) -> int:
        return len(self.pools)

    def submit(self, index: int, function: Callable[[Any], Any], job: Any) -> Future[Any]:
        return self.pools[index % len(self.pools)].submit(function, job)

    def score(self, jobs: Sequence[tuple[Any, ...]]) -> list[Any]:
        """``(text, function_code, function_name[, extract])`` -> RewardResult, in order."""
        futures = [self.submit(i, _score_text, job) for i, job in enumerate(jobs)]
        return [future.result() for future in futures]

    def close(self) -> None:
        for pool in self.pools:
            pool.shutdown(wait=True, cancel_futures=True)

    def __enter__(self) -> ScoringPool:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def score_all(
    run_dir: Path,
    tasks: Mapping[str, TestGenExample],
    reward_path: str,
    *,
    workers: int,
    run_id: str,
    cache_dir: str | None = None,
    log: Callable[[str], None] = print,
) -> int:
    """Phase 2: score every generated completion not yet scored, in parallel."""
    generations = _read_jsonl(run_dir / GENERATIONS)
    path = run_dir / RECORDS
    done = {(r["split"], r["task_id"], r["sample"]) for r in _read_jsonl(path)}
    jobs = [
        (row, tasks[row["task_id"]].reference_solution, tasks[row["task_id"]].function_name)
        for row in generations
        if (row["split"], row["task_id"], row["sample"]) not in done
    ]
    log(f"scoring: {len(jobs)} of {len(generations)} completions remaining, {workers} workers")
    scored = 0
    with (
        path.open("a", encoding="utf-8") as sink,
        ScoringPool(reward_path, workers, cache_dir=cache_dir, log=log) as pool,
    ):
        futures = [pool.submit(i, _score_one, job) for i, job in enumerate(jobs)]
        for future in as_completed(futures):
            record = future.result()
            record["run_id"] = run_id
            sink.write(json.dumps(record) + "\n")
            sink.flush()
            scored += 1
            if scored % 50 == 0:
                log(f"  scored {scored}/{len(jobs)}")
    return scored
