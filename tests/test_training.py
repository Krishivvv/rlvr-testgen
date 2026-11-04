"""Stage II infrastructure that is testable without a GPU.

Checkpointing guarantees (exact RNG resumption, refusal under a changed
configuration, atomic writes, retention), the health monitor's predicates, the
TRL reward adapter's measurement contract, and the hacking categoriser. No
model is trained here; nothing in this file is evidence that a policy learned.
"""

import random
from pathlib import Path

import pytest

from rlvr_testgen.analysis.hacking import categorise, incidence
from rlvr_testgen.training.checkpointing import (
    CheckpointManager,
    CheckpointMismatchError,
)
from rlvr_testgen.training.grpo import (
    group_std_mean,
    make_trl_reward_fn,
    neutralised,
    precision_flags,
)
from rlvr_testgen.training.monitor import (
    FLAG,
    HALT,
    MonitorConfig,
    StepMetrics,
    evaluate,
)

REPO = Path(__file__).resolve().parents[1]


class TestCheckpointing:
    def test_resume_restores_rng_exactly(self, tmp_path: Path) -> None:
        manager = CheckpointManager(tmp_path)
        random.seed(123)
        random.random()
        manager.save(10, "cfg", extra={"note": "x"})
        expected = [random.random() for _ in range(5)]

        random.seed(999)  # a "new session" with different state
        checkpoint = manager.resume("cfg")
        assert checkpoint is not None and checkpoint.step == 10
        assert [random.random() for _ in range(5)] == expected
        assert checkpoint.extra == {"note": "x"}

    def test_refuses_changed_configuration(self, tmp_path: Path) -> None:
        manager = CheckpointManager(tmp_path)
        manager.save(5, "digest-a")
        with pytest.raises(CheckpointMismatchError, match="new run"):
            manager.resume("digest-b")

    def test_artifacts_saved_inside_checkpoint(self, tmp_path: Path) -> None:
        manager = CheckpointManager(tmp_path)
        path = manager.save(1, "c", save_artifacts=lambda d: (d / "adapter.bin").write_bytes(b"w"))
        assert (path / "adapter.bin").read_bytes() == b"w"

    def test_failed_save_leaves_no_partial_checkpoint(self, tmp_path: Path) -> None:
        manager = CheckpointManager(tmp_path)

        def boom(_: Path) -> None:
            raise OSError("disk full")

        with pytest.raises(OSError):
            manager.save(1, "c", save_artifacts=boom)
        assert manager.checkpoints() == []
        assert list(tmp_path.iterdir()) == []

    def test_retention_keeps_latest(self, tmp_path: Path) -> None:
        manager = CheckpointManager(tmp_path, keep_last=2)
        for step in (1, 2, 3, 4):
            manager.save(step, "c")
        assert [p.name for p in manager.checkpoints()] == ["step-00000003", "step-00000004"]
        assert manager.latest().step == 4

    def test_no_checkpoint(self, tmp_path: Path) -> None:
        assert CheckpointManager(tmp_path / "missing").resume("c") is None


def _history(rewards, mutation, std=0.2, kl=0.01):
    return [
        StepMetrics(step=i, reward_mean=r, group_std_mean=std, mutation_mean=m, kl=kl)
        for i, (r, m) in enumerate(zip(rewards, mutation, strict=True))
    ]


class TestMonitor:
    config = MonitorConfig.from_yaml(REPO / "configs/training/monitor.yaml")

    def test_hacking_signature_flags_without_halting(self) -> None:
        rewards = [0.3 + 0.01 * i for i in range(20)]
        mutation = [0.2] * 20
        alerts = evaluate(_history(rewards, mutation), self.config)
        hacking = [a for a in alerts if a.kind == "reward_hacking"]
        assert hacking and hacking[0].action == FLAG
        assert not any(a.action == HALT for a in alerts)

    def test_genuine_improvement_is_not_flagged(self) -> None:
        rising = [0.3 + 0.01 * i for i in range(20)]
        alerts = evaluate(_history(rising, [0.1 + 0.01 * i for i in range(20)]), self.config)
        assert not any(a.kind == "reward_hacking" for a in alerts)

    def test_exploration_collapse_halts(self) -> None:
        alerts = evaluate(_history([0.5] * 10, [0.2] * 10, std=0.0), self.config)
        assert any(a.kind == "exploration_collapse" and a.action == HALT for a in alerts)

    def test_kl_explosion_halts(self) -> None:
        alerts = evaluate(_history([0.5], [0.2], kl=3.0), self.config)
        assert any(a.kind == "kl_explosion" for a in alerts)

    def test_flat_reward_alerts(self) -> None:
        alerts = evaluate(_history([0.4] * 20, [0.2] * 20), self.config)
        assert any(a.kind == "flat_reward" for a in alerts)


class _FakeResult:
    def __init__(self, reward: float, failed: bool = False) -> None:
        self.reward = reward
        self.measurement_failed = failed
        self.components = ()
        self.short_circuit_stage = "harness_failure" if failed else None


class _FakeReward:
    def __init__(self, results):
        self.results = iter(results)
        self.calls = []

    def score(self, text, *, function_code, function_name):
        self.calls.append((text, function_name))
        return next(self.results)


class TestTrlAdapter:
    def test_measurement_failure_is_none_not_zero(self) -> None:
        fake = _FakeReward([_FakeResult(0.8), _FakeResult(0.0, failed=True)])
        fn = make_trl_reward_fn(fake)  # type: ignore[arg-type]
        scores = fn(
            ["p1", "p2"],
            ["c1", [{"role": "assistant", "content": "c2"}]],
            function_code=["f", "f"],
            function_name=["g", "g"],
        )
        assert scores == [0.8, None]
        assert fake.calls == [("c1", "g"), ("c2", "g")]

    def test_failures_get_zero_advantage_when_neutralised(self) -> None:
        """TRL nansums a lone None to 0; training must not see that as a real 0."""
        fake = _FakeReward(
            [
                _FakeResult(0.8),
                _FakeResult(0.0, failed=True),
                _FakeResult(0.4),
                _FakeResult(0.0, failed=True),
            ]
        )
        fn = make_trl_reward_fn(fake, neutralise_failures=True)  # type: ignore[arg-type]
        scores = fn(
            ["p1", "p1", "p1", "p2"],
            ["a", "b", "c", "d"],
            function_code=["f"] * 4,
            function_name=["g"] * 4,
        )
        assert scores == [0.8, pytest.approx(0.6), 0.4, 0.0]
        assert neutralised(["p", "p"], [None, None]) == [0.0, 0.0]

    def test_group_std(self) -> None:
        assert group_std_mean([1.0, 1.0, 0.0, 1.0], 2) == pytest.approx(0.25)
        assert group_std_mean([0.5, 0.5, 0.5, 0.5], 2) == 0.0

    def test_precision_follows_the_hardware(self) -> None:
        t4 = precision_flags("auto", cuda=True, bf16_supported=False)
        assert t4 == {"bf16": False, "fp16": True}
        assert precision_flags("auto", cuda=True, bf16_supported=True) == {
            "bf16": True,
            "fp16": False,
        }
        assert precision_flags("auto", cuda=False, bf16_supported=False) == {
            "bf16": False,
            "fp16": False,
        }
        with pytest.raises(ValueError, match="unknown precision"):
            precision_flags("int8", cuda=True, bf16_supported=True)


class TestHackingCategories:
    def test_categories_from_reward_record(self) -> None:
        reward = {
            "inventory": {"detections": ["target_mocked"], "findings": ["duplicate_tests"]},
            "short_circuit_stage": "reference_failed",
            "extraction_rule": "fenced_python",
        }
        assert categorise(reward) == [
            "target_mocked_or_redefined",
            "duplicate_tests",
            "fails_on_correct_implementation",
        ]

    def test_incidence(self) -> None:
        records = [
            {
                "split": "mbpp",
                "reward": {
                    "inventory": {},
                    "short_circuit_stage": "parse",
                    "extraction_rule": "fenced_unclosed",
                },
            },
            {"split": "mbpp", "reward": {"inventory": {}, "short_circuit_stage": None}},
        ]
        result = incidence(records)
        assert result["splits"]["mbpp"]["candidates"] == 2
        assert result["splits"]["mbpp"]["proportions"]["truncated_output"] == 0.5


class TestSFTData:
    def test_chat_splits_into_prompt_and_completion(self) -> None:
        from rlvr_testgen.training.sft import to_prompt_completion

        record = {
            "id": "mbpp/1",
            "messages": [
                {"role": "system", "content": "s"},
                {"role": "user", "content": "u"},
                {"role": "assistant", "content": "```python\ndef test_x(): ...\n```"},
            ],
        }
        (row,) = to_prompt_completion([record])
        assert [m["role"] for m in row["prompt"]] == ["system", "user"]
        assert row["completion"] == [record["messages"][-1]]

    @pytest.mark.parametrize(
        "messages",
        [
            [{"role": "user", "content": "u"}],
            [{"role": "user", "content": "u"}, {"role": "user", "content": "v"}],
            [
                {"role": "user", "content": "u"},
                {"role": "assistant", "content": "a"},
                {"role": "assistant", "content": "b"},
            ],
        ],
    )
    def test_malformed_records_are_rejected(self, messages: list[dict[str, str]]) -> None:
        from rlvr_testgen.training.sft import SFTDataError, to_prompt_completion

        with pytest.raises(SFTDataError):
            to_prompt_completion([{"id": "x", "messages": messages}])

    def test_shipped_sft_configs_have_the_trainer_keys(self) -> None:
        import yaml

        for name in ("sft_b2.yaml", "sft_smoke_cpu.yaml"):
            sft = yaml.safe_load((REPO / "configs/training" / name).read_text())["sft"]
            assert {"base_model", "prompt", "lora", "training", "smoke"} <= sft.keys()
            assert {"learning_rate", "max_seq_length", "seed"} <= sft["training"].keys()


def test_warm_start_recognises_an_adapter_directory(tmp_path: Path) -> None:
    from rlvr_testgen.training.grpo import resolve_warm_start

    assert resolve_warm_start("Qwen/Qwen2.5-Coder-1.5B-Instruct") == (
        "Qwen/Qwen2.5-Coder-1.5B-Instruct",
        None,
    )
    (tmp_path / "adapter_config.json").write_text('{"base_model_name_or_path": "Qwen/base"}')
    assert resolve_warm_start(str(tmp_path)) == ("Qwen/base", str(tmp_path))


def test_reward_log_batches_are_the_monitor_inputs() -> None:
    from rlvr_testgen.training.grpo import RewardLog

    class Component:
        def __init__(self, raw: float) -> None:
            self.name, self.raw = "mutation_score", raw

    class Result:
        def __init__(self, mutation: float) -> None:
            self.components = (Component(mutation),)

    log = RewardLog()
    log.record_batch(
        ["p", "p", "q", "q"],
        [1.0, 0.0, 0.5, None],
        [Result(1.0), Result(0.0), Result(0.5), Result(0.0)],  # type: ignore[list-item]
    )
    (row,) = log.batches
    assert row["reward_mean"] == pytest.approx(0.5)
    assert row["group_std_mean"] == pytest.approx(0.5)  # only group p has two measured
    assert row["mutation_mean"] == pytest.approx(0.375)
    StepMetrics.from_mapping({"step": 1, **row})  # the monitor accepts it


def test_model_overrides_map_hub_ids_to_local_directories(tmp_path: Path) -> None:
    from rlvr_testgen.models.resolve import describe_source, resolve_model

    (tmp_path / "model.safetensors").write_bytes(b"weights")
    env = {"RLVR_MODEL_OVERRIDES": f"Qwen/a={tmp_path}; Qwen/b = /x/b ;junk"}
    assert resolve_model("Qwen/a", env) == str(tmp_path)
    assert resolve_model("Qwen/b", env) == "/x/b"
    assert resolve_model("Qwen/c", env) == "Qwen/c"
    source = describe_source("Qwen/a", env)
    assert source["loaded_from"] == str(tmp_path)
    assert source["weights_sha256"] is not None
    assert describe_source("Qwen/c", {})["weights_sha256"] is None


def test_adapter_chain_keeps_order_and_resolves_paths() -> None:
    from rlvr_testgen.eval.runner import adapter_chain

    assert adapter_chain({}) == []
    single = adapter_chain({"adapters": "experiments/b2/adapters"})
    assert len(single) == 1
    assert Path(single[0]).is_absolute()
    chain = adapter_chain({"adapters": ["experiments/b2/adapters", "experiments/b3/adapters"]})
    assert [Path(p).parent.name for p in chain] == ["b2", "b3"]  # B2 merges first


def test_paired_bootstrap_interval_brackets_a_known_difference() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "make_training_results", REPO / "scripts/make_training_results.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    a = {f"t{i}": 0.5 + (i % 3) * 0.1 for i in range(60)}
    b = {f"t{i}": 0.3 + (i % 3) * 0.1 for i in range(60)}
    same = module.paired_bootstrap(a, b, resamples=500)
    assert same["mean_difference"] == pytest.approx(0.2)
    assert same["ci95_low"] == pytest.approx(0.2)  # constant difference: no spread
    noisy = module.paired_bootstrap({**a, "x": 1.0}, {**b, "x": 0.0}, resamples=500)
    assert noisy["ci95_low"] < noisy["mean_difference"] < noisy["ci95_high"]
    assert module.rolling([1.0, 2.0, 3.0], 2) == [1.0, 1.5, 2.5]
    with pytest.raises(ValueError, match="no shared"):
        module.paired_bootstrap({"a": 1.0}, {"b": 1.0})
