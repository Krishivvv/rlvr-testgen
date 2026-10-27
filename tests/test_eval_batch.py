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


def _shard_dir(
    root: Path, name: str, part: list[int] | None, tasks: list[str], **over: Any
) -> Path:
    directory = root / name
    directory.mkdir()
    manifest = {
        "run_id": name,
        "eval_config": config().to_dict(),
        "eval_config_digest": config().digest,
        "reward_config_digest": "r",
        "prompt_digest": "p",
        "generator": {"model_sha256": "m"},
        "shard": part,
        "sandbox": {"backend": "process", "degraded": True},
        **over,
    }
    (directory / "manifest.json").write_text(json.dumps(manifest))
    with (directory / "records.jsonl").open("w") as sink:
        for task in tasks:
            for sample in range(2):
                generation = Generation("x", 10, 5, 0.0, "stop", sample).to_dict()
                record = {"split": "mbpp", "task_id": task, "sample": sample, "run_id": name}
                record |= {"generation": generation, "reward": {"reward": 0.5}}
                sink.write(json.dumps(record) + "\n")
    return directory


def _merge_script() -> Any:
    import importlib.util

    spec = importlib.util.spec_from_file_location("merge_shards", REPO / "scripts/merge_shards.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestShards:
    def test_shards_partition_the_plan(self) -> None:
        plan = planned(7)
        parts = [plan[k::3] for k in range(3)]
        assert sorted(t.id for part in parts for _, t in part) == sorted(t.id for _, t in plan)

    def test_merge_recombines_and_keeps_every_shard_manifest(self, tmp_path: Path) -> None:
        merge = _merge_script().merge

        a = _shard_dir(tmp_path, "a", [0, 2], ["mbpp/1", "mbpp/3"])
        b = _shard_dir(tmp_path, "b", [1, 2], ["mbpp/2"])
        summary = merge(tmp_path / "merged", [a, b])
        assert summary["splits"]["mbpp"]["tasks"] == 3
        assert summary["splits"]["mbpp"]["candidates"] == 6
        manifest = json.loads((tmp_path / "merged" / "manifest.json").read_text())
        assert manifest["complete"] is True
        assert [m["manifest"]["sandbox"]["backend"] for m in manifest["merged_from"]] == [
            "process",
            "process",
        ]
        # The shard directories are untouched.
        assert {r["run_id"] for r in lines(a / "records.jsonl")} == {"a"}

    @pytest.mark.parametrize(
        ("over", "match"),
        [
            ({"prompt_digest": "other"}, "prompt_digest"),
            ({"generator": {"model_sha256": "other"}}, "model files"),
            ({"shard": [0, 2]}, "distinct parts"),
        ],
    )
    def test_merge_refuses_mismatched_shards(
        self, tmp_path: Path, over: dict[str, Any], match: str
    ) -> None:
        merge = _merge_script().merge

        a = _shard_dir(tmp_path, "a", [0, 2], ["mbpp/1"])
        b = _shard_dir(tmp_path, "b", [1, 2], ["mbpp/2"], **over)
        with pytest.raises(ValueError, match=match):
            merge(tmp_path / "merged", [a, b])

    def test_merge_refuses_overlapping_tasks(self, tmp_path: Path) -> None:
        merge = _merge_script().merge

        a = _shard_dir(tmp_path, "a", [0, 2], ["mbpp/1"])
        b = _shard_dir(tmp_path, "b", [1, 2], ["mbpp/1"])
        with pytest.raises(ValueError, match="two shards"):
            merge(tmp_path / "merged", [a, b])


def test_llama_batch_uses_the_interactive_seeds(monkeypatch: pytest.MonkeyPatch) -> None:
    from rlvr_testgen.models.generator import DecodingConfig, LlamaCppServerGenerator

    generator = LlamaCppServerGenerator(parallel=3)
    monkeypatch.setattr(
        generator,
        "_one",
        lambda messages, decoding, seed: Generation(
            messages[0]["content"], 1, 1, 0.0, "stop", seed
        ),
    )
    decoding = DecodingConfig(temperature=0.8, top_p=0.95, max_new_tokens=8, seed=100)
    out = generator.generate_batch(
        [[{"role": "user", "content": "a"}], [{"role": "user", "content": "b"}]], 2, decoding, 7
    )
    assert [[s["text"] for s in row] for row in out] == [["a", "a"], ["b", "b"]]
    assert [[s["sample_seed"] for s in row] for row in out] == [[100, 101], [100, 101]]


@pytest.mark.docker
@requires_sandbox
def test_scoring_pool_matches_sequential_scoring() -> None:
    """Parallel spawned workers give exactly the sequential rewards, in order."""
    code = example("mbpp/1").reference_solution
    jobs = [(GOOD, code, "sign_label"), (HOLLOW, code, "sign_label"), (GOOD, code, "sign_label")]
    reward_path = str(REPO / "configs/reward/default.yaml")
    with batch.ScoringPool(reward_path, 2, log=lambda _: None) as pool:
        parallel = [r.to_dict() for r in pool.score(jobs)]
    with CompositeReward(RewardConfig.from_yaml(reward_path)) as reward:
        sequential = [
            reward.score(t, function_code=c, function_name=n).to_dict() for t, c, n in jobs
        ]
    for got, want in zip(parallel, sequential, strict=True):
        for key in ("reward", "short_circuit_stage", "execution", "coverage"):
            assert got[key] == want[key], key
        assert got["mutation"]["score"] == want["mutation"]["score"]


def test_grpo_reward_fn_uses_the_pool_in_order() -> None:
    from rlvr_testgen.training.grpo import make_trl_reward_fn

    class Result:
        def __init__(self, value: float) -> None:
            self.reward, self.measurement_failed, self.components = value, False, ()
            self.short_circuit_stage = None

    class FakePool:
        def score(self, jobs: list[tuple[str, str, str]]) -> list[Result]:
            return [Result(float(len(text))) for text, _, _ in jobs]

    fn = make_trl_reward_fn(None, pool=FakePool())  # type: ignore[arg-type]
    scores = fn(
        ["p", "p", "q"], ["a", "bbb", "cc"], function_code=["f"] * 3, function_name=["g"] * 3
    )
    assert scores == [1.0, 3.0, 2.0]
