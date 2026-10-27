"""The batched GPU evaluation path (eval.batch) agrees with the interactive one.

Uses STUB generations, never a language model: these tests check resumption,
seeding and that both paths write records ``summarise`` treats identically
(FR-BL-04: one evaluation path).
"""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from rlvr_testgen.eval import batch
from rlvr_testgen.eval.harness import evaluate, summarise
from rlvr_testgen.eval.prompts import PromptTemplate
from rlvr_testgen.models.generator import Generation, StubGenerator
from rlvr_testgen.rewards.composite import CompositeReward
from rlvr_testgen.rewards.config import RewardConfig
from rlvr_testgen.sandbox.factory import backend_available, make_executor
from test_integration import GOOD, HOLLOW, REPO, config, example

requires_sandbox = pytest.mark.skipif(
    not backend_available(), reason="sandbox backend not available"
)
PROMPT = PromptTemplate.from_yaml(REPO / "configs/prompts/zero_shot.yaml")


class FakeBatch:
    """Deterministic in (prompt, seed, sample); can fail on a chosen call."""

    def __init__(self, fail_on_call: int | None = None) -> None:
        self.calls: list[tuple[int, int]] = []
        self.fail_on_call = fail_on_call

    def __call__(
        self, prompts: list[list[dict[str, str]]], n: int, seed: int
    ) -> list[list[dict[str, Any]]]:
        if self.fail_on_call is not None and len(self.calls) == self.fail_on_call:
            msg = "session ended"
            raise RuntimeError(msg)
        self.calls.append((len(prompts), seed))
        return [
            [
                Generation(GOOD if i == 0 else HOLLOW, 1, 1, 0.0, "stop", seed).to_dict()
                for i in range(n)
            ]
            for _ in prompts
        ]


def planned(count: int = 5) -> list[tuple[str, Any]]:
    return [("mbpp", example(f"mbpp/{i}")) for i in range(count)]


def lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_generation_resumes_with_the_same_batches_and_seeds(tmp_path: Path) -> None:
    whole, interrupted = tmp_path / "whole", tmp_path / "interrupted"
    whole.mkdir()
    interrupted.mkdir()
    reference = FakeBatch()
    batch.generate_all(
        config(), reference, planned(), PROMPT, [], whole, batch_size=2, log=lambda _: None
    )
    assert reference.calls == [(2, 1), (2, 3), (1, 5)]  # seed = config seed + offset

    with pytest.raises(RuntimeError, match="session ended"):
        batch.generate_all(
            config(),
            FakeBatch(fail_on_call=1),
            planned(),
            PROMPT,
            [],
            interrupted,
            batch_size=2,
            log=lambda _: None,
        )
    resumed = FakeBatch()
    batch.generate_all(
        config(), resumed, planned(), PROMPT, [], interrupted, batch_size=2, log=lambda _: None
    )
    assert resumed.calls == [(2, 3), (1, 5)]  # the finished batch is not redone
    key = lambda r: (r["task_id"], r["sample"])  # noqa: E731
    assert sorted(lines(interrupted / batch.GENERATIONS), key=key) == sorted(
        lines(whole / batch.GENERATIONS), key=key
    )
    assert len(lines(whole / batch.GENERATIONS)) == 5 * config().samples_per_task


def test_no_sandbox_users_without_root() -> None:
    import os

    if os.name == "posix" and os.geteuid() == 0:  # type: ignore[attr-defined,unused-ignore]
        pytest.skip("running as root: users would really be created")
    assert batch.ensure_sandbox_users(2) == []


@pytest.mark.docker
@requires_sandbox
def test_batched_records_summarise_like_the_interactive_path(tmp_path: Path) -> None:
    executor = make_executor()
    executor.ensure_image()
    cfg = config(splits=("mbpp",), tasks_per_split=None)
    tasks = [example("mbpp/1"), example("mbpp/2")]

    interactive = tmp_path / "interactive"
    responses = {0: GOOD, 1: HOLLOW}
    with CompositeReward(RewardConfig.default(), executor=executor) as reward:
        expected = evaluate(
            cfg,
            StubGenerator(lambda _m, i: responses[i]),
            {"mbpp": tasks},
            reward,
            PROMPT,
            interactive,
            log=lambda _: None,
        )
        manifest = json.loads((interactive / "manifest.json").read_text())
    executor.close()

    batched = tmp_path / "batched"
    batched.mkdir()
    plan: Sequence[tuple[str, Any]] = [("mbpp", t) for t in tasks]
    batch.generate_all(cfg, FakeBatch(), plan, PROMPT, [], batched, log=lambda _: None)
    scored = batch.score_all(
        batched,
        {t.id: t for t in tasks},
        str(REPO / cfg.reward_path),
        workers=2,
        run_id="batched",
        log=lambda _: None,
    )
    assert scored == 4
    # Resume: nothing left to score.
    assert (
        batch.score_all(
            batched,
            {t.id: t for t in tasks},
            str(REPO / cfg.reward_path),
            workers=2,
            run_id="batched",
            log=lambda _: None,
        )
        == 0
    )
    records = lines(batched / batch.RECORDS)
    assert {r["run_id"] for r in records} == {"batched"}
    got = summarise(records, cfg, manifest)["splits"]["mbpp"]
    want = expected["splits"]["mbpp"]
    # Token counts come from the generators (stub vs fake), not the paths;
    # everything the reward measured must agree exactly.
    for key in ("tasks", "candidates", "measurement_failed", "metrics"):
        assert got[key] == want[key], key
