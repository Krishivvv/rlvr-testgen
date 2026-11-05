"""The demo pipeline and the local web API.

Uses a STUB generator; the Docker-backed test runs the real reward in the real
sandbox. The security tests matter most: pasted code is only parsed, one job runs
at a time, and the API refuses other hosts, cross-site forms and path traversal.
"""

import ast
import json
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from rlvr_testgen.data.schema import TestGenExample
from rlvr_testgen.eval.prompts import PromptTemplate
from rlvr_testgen.metrics.mutation import Mutant
from rlvr_testgen.models.generator import LlamaCppServerGenerator, StubGenerator
from rlvr_testgen.rewards.composite import CompositeReward
from rlvr_testgen.sandbox.factory import backend_available, make_executor
from rlvr_testgen.serving import app as server
from rlvr_testgen.serving import coverage_gap, evidence, pipeline
from rlvr_testgen.serving.jobs import BusyError, JobManager
from rlvr_testgen.serving.test_report import run_report

requires_sandbox = pytest.mark.skipif(
    not backend_available(), reason="sandbox backend not available"
)
SOURCE = (
    "import os\n\n"
    "def helper():\n    return 1\n\n"
    "def sign_label(x):\n    if x < 0:\n        return 'neg'\n    return 'pos'\n"
)
GOOD = (
    "```python\n"
    "def test_neg():\n    assert sign_label(-1) == 'neg'\n\n"
    "def test_zero():\n    assert sign_label(0) == 'pos'\n"
    "```"
)
FAILS = "```python\ndef test_wrong():\n    assert sign_label(5) == 'neg'\n```"


@pytest.fixture
def client() -> TestClient:
    server.jobs = JobManager()
    return TestClient(server.app)


def events() -> tuple[list[tuple[str, str, str | None]], Any]:
    seen: list[tuple[str, str, str | None]] = []
    return seen, lambda step, state, detail: seen.append((step, state, detail))


class TestExtraction:
    def test_returns_only_the_named_function(self) -> None:
        code = pipeline.extract_function(SOURCE, "sign_label")
        assert code.startswith("def sign_label")
        assert "helper" not in code

    def test_keeps_the_imports_and_helpers_the_function_uses(self) -> None:
        source = (
            "import os\nfrom typing import List\nLIMIT = 3\nprint('side effect')\n\n"
            "def helper(a):\n    return a * LIMIT\n\n"
            "def unrelated():\n    return os.getcwd()\n\n"
            "def target(b: List[int]):\n    return helper(b)\n"
        )
        code = pipeline.extract_function(source, "target")
        assert "from typing import List" in code
        assert "LIMIT = 3" in code
        assert "def helper" in code
        assert "def target" in code
        assert "import os" not in code
        assert "unrelated" not in code
        assert "side effect" not in code
        ast.parse(code)

    def test_a_method_gets_a_message_saying_what_to_do(self) -> None:
        source = "class Maths:\n    def square(self, x):\n        return x * x\n"
        with pytest.raises(pipeline.ExtractionError, match="method inside class Maths"):
            pipeline.extract_function(source, "square")

    def test_no_functions_at_all_is_said_plainly(self) -> None:
        with pytest.raises(pipeline.ExtractionError, match="No functions found"):
            pipeline.extract_function("x = 5\n", "x")

    def test_syntax_error_is_reported_not_raised_raw(self) -> None:
        with pytest.raises(pipeline.ExtractionError, match="not valid Python"):
            pipeline.extract_function("def broken(:\n", "broken")

    def test_unknown_function_lists_what_exists(self) -> None:
        with pytest.raises(pipeline.ExtractionError, match="helper, sign_label"):
            pipeline.extract_function(SOURCE, "nope")

    def test_pasted_code_is_never_executed(self, tmp_path: Path) -> None:
        marker = tmp_path / "ran"
        source = (
            f"open({str(marker)!r}, 'w').write('x')\n"
            f"def f(x=open({str(marker)!r}, 'w')):\n    return x\n"
        )
        assert "def f" in pipeline.extract_function(source, "f")
        assert not marker.exists()


class TestMutantChanges:
    def test_reports_the_changed_line(self) -> None:
        code = "def f(n):\n    if n < 0:\n        return 1\n    return 2\n"
        mutated = ast.unparse(ast.parse(code)).replace("n < 0", "n <= 0")
        (row,) = pipeline.mutant_changes(code, [Mutant("ROR-1", "ROR", 2, mutated)])
        assert row["before"] == "if n < 0:"
        assert row["after"] == "if n <= 0:"
        assert (row["id"], row["operator"], row["line"]) == ("ROR-1", "ROR", 2)


class TestPipelineFailures:
    def settings(self) -> pipeline.DemoSettings:
        return pipeline.DemoSettings.load()

    def test_extraction_failure_stops_at_step_one(self) -> None:
        seen, progress = events()
        with pytest.raises(pipeline.PipelineError) as caught:
            pipeline.run("x = 1", "f", settings=self.settings(), progress=progress)
        assert caught.value.step == pipeline.STEP_EXTRACT
        assert all(step == pipeline.STEP_EXTRACT for step, _, _ in seen)

    def test_generation_failure_names_the_model_server(self) -> None:
        class Down(StubGenerator):
            def generate(self, *args: Any, **kwargs: Any) -> Any:
                raise OSError("connection refused")

        _, progress = events()
        with pytest.raises(pipeline.PipelineError, match="model server") as caught:
            pipeline.run(
                SOURCE, "sign_label", settings=self.settings(), progress=progress, generator=Down()
            )
        assert caught.value.step == pipeline.STEP_GENERATE

    def test_no_sandbox_means_no_execution(self) -> None:
        def explode() -> CompositeReward:
            raise AssertionError("must not score without a sandbox")

        _, progress = events()
        with pytest.raises(pipeline.PipelineError, match="Docker") as caught:
            pipeline.run(
                SOURCE,
                "sign_label",
                settings=self.settings(),
                progress=progress,
                generator=StubGenerator(lambda _m, _i: GOOD),
                reward_factory=explode,
                sandbox_available=lambda: False,
            )
        assert caught.value.step == pipeline.STEP_SANDBOX


@pytest.mark.docker
@requires_sandbox
class TestPipelineInSandbox:
    def run(self, completion: str) -> tuple[dict[str, Any], list[tuple[str, str, str | None]]]:
        seen, progress = events()
        result = pipeline.run(
            SOURCE,
            "sign_label",
            settings=pipeline.DemoSettings.load(),
            progress=progress,
            generator=StubGenerator(lambda _m, _i: completion),
        )
        return result, seen

    def test_good_suite_reports_real_values_and_outcomes(self) -> None:
        result, seen = self.run(GOOD)
        reward = result["reward"]
        assert reward["sandbox_backend"] in {"docker", "process"}
        assert reward["short_circuit_stage"] is None
        assert reward["reward"] > 0.5
        assert reward["mutation"]["outcomes"]
        assert {m["id"] for m in result["mutants"]} >= {
            o["id"] for o in reward["mutation"]["outcomes"]
        }
        json.dumps(result)  # everything the UI receives is JSON
        assert (pipeline.STEP_MUTANTS, "completed") in {(s, st) for s, st, _ in seen}

    def test_suite_failing_on_correct_code_skips_the_bugs_truthfully(self) -> None:
        result, seen = self.run(FAILS)
        assert result["reward"]["short_circuit_stage"] == "reference_failed"
        assert result["reward"]["mutation"]["score"] == 0.0
        assert (pipeline.STEP_MUTANTS, "skipped") in {(s, st) for s, st, _ in seen}

    def test_unrunnable_output_skips_the_sandbox(self) -> None:
        _, seen = self.run("no code here at all")
        assert (pipeline.STEP_SANDBOX, "skipped") in {(s, st) for s, st, _ in seen}


class TestJobs:
    def test_second_job_is_refused_not_queued(self) -> None:
        manager = JobManager()
        release = __import__("threading").Event()
        first = manager.start("x", ("a",), lambda _p: release.wait(5))
        with pytest.raises(BusyError):
            manager.start("x", ("a",), lambda _p: None)
        release.set()
        while first.status == "running":
            time.sleep(0.01)
        assert manager.active is None
        manager.start("x", ("a",), lambda _p: None)

    def test_a_crash_is_reported_and_frees_the_slot(self) -> None:
        manager = JobManager()

        def boom(progress: Any) -> None:
            progress("a", "running", None)
            raise ValueError("kaput")

        job = manager.start("x", ("a",), boom)
        while job.status == "running":
            time.sleep(0.01)
        assert job.status == "failed"
        assert "kaput" in (job.error or "")
        assert job.steps["a"].state == "failed"
        assert manager.active is None


class TestApi:
    def test_status_works_with_everything_down(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(server, "_status_cache", None)
        monkeypatch.setattr(server, "backend_available", lambda: False)
        monkeypatch.setattr(
            server,
            "_model_server",
            lambda url: {"available": False, "url": url, "file": None, "adapters": []},
        )
        body = client.get("/api/status").json()
        assert body["sandbox"]["available"] is False
        assert body["model_server"]["available"] is False
        # With no adapters loaded, nothing may be presented as a trained policy.
        assert body["policies"]
        assert not any(policy["trained"] for policy in body["policies"])

    def test_rejects_another_host(self) -> None:
        response = TestClient(server.app, base_url="http://evil.example").get("/api/status")
        assert response.status_code == 400

    def test_cross_site_form_post_is_refused(self, client: TestClient) -> None:
        response = client.post(
            "/api/runs",
            content='{"source": "def f(): pass", "function_name": "f"}',
            headers={"content-type": "text/plain"},
        )
        assert response.status_code == 422

    @pytest.mark.parametrize("name", ["not a name", "os.system", "f()", ""])
    def test_rejects_bad_function_names(self, client: TestClient, name: str) -> None:
        response = client.post("/api/runs", json={"source": "x", "function_name": name})
        assert response.status_code == 422

    def test_rejects_oversized_source(self, client: TestClient) -> None:
        response = client.post(
            "/api/runs",
            json={"source": "x" * (server.MAX_SOURCE_CHARS + 1), "function_name": "f"},
        )
        assert response.status_code == 422

    def test_a_second_start_gets_409(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        release = __import__("threading").Event()
        monkeypatch.setattr(server.pipeline, "run", lambda *a, **k: release.wait(5))
        body = {"source": SOURCE, "function_name": "sign_label"}
        first = client.post("/api/runs", json=body)
        assert first.status_code == 202
        assert client.post("/api/runs", json=body).status_code == 409
        assert client.post("/api/coverage-gap/run").status_code == 409
        release.set()

    def test_run_failure_shows_on_its_step(self, client: TestClient) -> None:
        job = client.post("/api/runs", json={"source": "x = 1", "function_name": "f"}).json()
        for _ in range(200):
            state = client.get(f"/api/runs/{job['id']}").json()
            if state["status"] != "running":
                break
            time.sleep(0.01)
        assert state["status"] == "failed"
        steps = {s["name"]: s["state"] for s in state["steps"]}
        assert steps["extract"] == "failed"
        assert steps["generate"] == "pending"

    def test_unknown_run_and_endpoint_are_404(self, client: TestClient) -> None:
        assert client.get("/api/runs/nope").status_code == 404
        assert client.get("/api/evidence/nope").status_code == 404


class TestReport:
    """The per-test view. It is for people to read, so it must never affect a run."""

    class Broken:
        backend = "stub"

        def execute(self, *_args: Any, **_kwargs: Any) -> Any:
            raise OSError("the sandbox went away")

    class Silent:
        backend = "stub"

        def execute(self, *_args: Any, **_kwargs: Any) -> Any:
            return SimpleNamespace(stdout="no marker here")

    def test_a_failure_means_no_report_rather_than_an_error(self) -> None:
        assert run_report("def test_x(): pass", "def f(): pass", "f", self.Broken()) is None  # type: ignore[arg-type]

    def test_no_payload_means_no_report(self) -> None:
        assert run_report("def test_x(): pass", "def f(): pass", "f", self.Silent()) is None  # type: ignore[arg-type]

    @requires_sandbox
    def test_it_reports_each_test_and_why_one_failed(self) -> None:
        tests = (
            "def test_good():\n    assert sign_label(-1) == 'neg'\n\n"
            "def test_bad():\n    assert sign_label(5) == 'neg'\n"
        )
        function = pipeline.extract_function(SOURCE, "sign_label")
        executor = make_executor()
        try:
            rows = run_report(tests, function, "sign_label", executor)
        finally:
            executor.close()
        assert rows is not None
        by_name = {row["name"]: row for row in rows}
        assert by_name["test_good"]["outcome"] == "passed"
        assert by_name["test_good"]["message"] == []
        assert by_name["test_bad"]["outcome"] == "failed"
        assert any("sign_label(5)" in line for line in by_name["test_bad"]["message"])

    @requires_sandbox
    def test_a_missing_package_is_reported_with_its_name(self) -> None:
        function = "import numpy as np\n\ndef mean(xs):\n    return np.mean(xs)\n"
        tests = "def test_a():\n    assert mean([1, 2]) == 1.5\n"
        executor = make_executor()
        try:
            rows = run_report(tests, function, "mean", executor)
        finally:
            executor.close()
        assert rows is not None
        assert rows[0]["outcome"] == "error"
        assert any("No module named 'numpy'" in line for line in rows[0]["message"])

    @requires_sandbox
    def test_a_real_run_includes_it(self) -> None:
        _, progress = events()
        result = pipeline.run(
            SOURCE,
            "sign_label",
            settings=pipeline.DemoSettings.load(),
            progress=progress,
            generator=StubGenerator(lambda _m, _i: GOOD),
        )
        assert [row["outcome"] for row in result["test_report"]] == ["passed", "passed"]

    def test_output_with_no_tests_has_no_report(self) -> None:
        _, progress = events()
        result = pipeline.run(
            SOURCE,
            "sign_label",
            settings=pipeline.DemoSettings.load(),
            progress=progress,
            generator=StubGenerator(lambda _m, _i: "```python\ndef broken(:\n```"),
        )
        assert result["test_report"] is None


class TestModelServerDown:
    def test_the_message_is_readable_and_names_the_generate_step(self) -> None:
        def down(_messages: Any, _index: int) -> str:
            raise OSError("[WinError 10061] connection refused")

        _, progress = events()
        with pytest.raises(pipeline.PipelineError) as caught:
            pipeline.run(
                SOURCE,
                "sign_label",
                settings=pipeline.DemoSettings.load(),
                progress=progress,
                generator=StubGenerator(down),
            )
        assert caught.value.step == pipeline.STEP_GENERATE
        assert str(caught.value) == "The model server did not respond. demo\\run_app.ps1 starts it."


class TestPrompts:
    """The page's prompt choice. Few-shot must really send its worked examples."""

    FEW_SHOT = pipeline.REPO_ROOT / "configs" / "prompts" / "few_shot.yaml"
    ZERO_SHOT = pipeline.REPO_ROOT / "configs" / "prompts" / "zero_shot.yaml"

    @staticmethod
    def exemplar(example_id: str) -> TestGenExample:
        return TestGenExample(
            id=example_id,
            source="mbpp",
            function_code="def f(x):\n    return x\n",
            function_name="f",
            docstring=None,
            reference_solution="def f(x):\n    return x\n",
            reference_tests="assert f(1) == 1",
            imports=[],
        )

    def task(self) -> TestGenExample:
        return pipeline.build_task("def g(y):\n    return y\n", "g")

    def test_few_shot_sends_every_exemplar_before_the_task(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        prompt = PromptTemplate.from_yaml(self.FEW_SHOT)
        training = {"mbpp": [self.exemplar(i) for i in prompt.exemplar_ids]}
        monkeypatch.setattr(pipeline, "load_splits", lambda _names: training)
        messages = pipeline.prompt_messages(prompt, self.task())
        assert len(messages) == 2 + 2 * len(prompt.exemplar_ids)
        assert [m["role"] for m in messages[1:3]] == ["user", "assistant"]
        assert "assert f(1) == 1" in messages[2]["content"]
        assert "`g`" in messages[-1]["content"]

    def test_zero_shot_needs_no_training_data(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def fail(_names: Any) -> Any:
            raise AssertionError("zero-shot must not load the training split")

        monkeypatch.setattr(pipeline, "load_splits", fail)
        prompt = PromptTemplate.from_yaml(self.ZERO_SHOT)
        assert len(pipeline.prompt_messages(prompt, self.task())) == 2

    def test_missing_exemplars_stop_the_run_rather_than_drop_them(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(pipeline, "load_splits", lambda _names: {"mbpp": []})
        settings = replace(pipeline.DemoSettings.load(), prompt_path=self.FEW_SHOT)
        _, progress = events()
        with pytest.raises(pipeline.PipelineError, match="prompt could not be built") as caught:
            pipeline.run(
                "def g(y):\n    return y\n",
                "g",
                settings=settings,
                progress=progress,
                generator=StubGenerator(lambda _m, _i: GOOD),
            )
        assert caught.value.step == pipeline.STEP_GENERATE

    def test_an_unknown_policy_is_refused(self, client: TestClient) -> None:
        response = client.post(
            "/api/runs", json={"source": SOURCE, "function_name": "sign_label", "policy": "nope"}
        )
        assert response.status_code == 422
        assert server.jobs.active is None

    def test_a_silly_sample_number_is_refused(self, client: TestClient) -> None:
        response = client.post(
            "/api/runs", json={"source": SOURCE, "function_name": "sign_label", "sample": -1}
        )
        assert response.status_code == 422
        assert server.jobs.active is None


class TestPolicies:
    """Which live policy runs. Nothing may run a trained policy by accident, or hide it."""

    LOADED = ({"id": 0, "name": "b2_sft"}, {"id": 1, "name": "b3plus_s1"})

    def test_config_is_coherent(self) -> None:
        settings = pipeline.DemoSettings.load()
        assert settings.default_policy in settings.policies
        for policy in settings.policies.values():
            assert policy.prompt_path.is_file()
            assert set(policy.adapters) <= set(settings.adapter_sources)
            assert (policy.state == "untrained") == (not policy.adapters)

    def test_scales_are_explicit_for_every_loaded_adapter(self) -> None:
        assert pipeline.lora_scales(self.LOADED, ("b2_sft",)) == [
            {"id": 0, "scale": 1.0},
            {"id": 1, "scale": 0.0},
        ]
        assert pipeline.lora_scales(self.LOADED, ()) == [
            {"id": 0, "scale": 0.0},
            {"id": 1, "scale": 0.0},
        ]

    def test_a_missing_adapter_is_refused_not_ignored(self) -> None:
        with pytest.raises(pipeline.AdapterNotLoadedError, match="b4plus_s1"):
            pipeline.lora_scales(self.LOADED, ("b2_sft", "b4plus_s1"))

    def test_a_missing_adapter_stops_the_run_at_generation(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(pipeline, "loaded_adapters", lambda _url: [])
        settings = pipeline.DemoSettings.load().for_policy("b3_plus")
        _, progress = events()
        with pytest.raises(pipeline.PipelineError, match="Not loaded") as caught:
            pipeline.run(SOURCE, "sign_label", settings=settings, progress=progress)
        assert caught.value.step == pipeline.STEP_GENERATE

    def test_selecting_a_policy_changes_what_is_reported_and_the_prompt(self) -> None:
        settings = pipeline.DemoSettings.load()
        trained = settings.for_policy("b3_plus")
        assert trained.adapters == ("b2_sft", "b3plus_s1")
        assert "B3+" in trained.model_state
        assert trained.prompt_path.name == "zero_shot.yaml"
        untrained = settings.for_policy("b1")
        assert untrained.adapters == ()
        assert untrained.model_state == "untrained"

    def test_a_sample_number_moves_the_seed_only(self) -> None:
        settings = pipeline.DemoSettings.load()
        moved = settings.for_policy("b1", sample=3)
        assert moved.decoding.seed == settings.decoding.seed + 3
        assert moved.decoding.temperature == settings.decoding.temperature

    def test_the_status_offers_only_policies_whose_adapters_are_loaded(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def status_with(adapters: list[str]) -> list[str]:
            server._status_cache = None
            info = {"available": True, "url": "", "file": None, "adapters": adapters}
            monkeypatch.setattr(server, "_model_server", lambda _url: info)
            return [p["id"] for p in client.get("/api/status").json()["policies"]]

        assert status_with([]) == ["b0", "b1"]
        assert status_with(["b2_sft"]) == ["b0", "b1", "b2"]
        assert status_with(["b2_sft", "b3plus_s1", "b4plus_s1"]) == [
            "b0",
            "b1",
            "b2",
            "b3_plus",
            "b4_plus",
        ]
        server._status_cache = None

    def test_a_slow_reply_does_not_hide_policies(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(server, "_known_adapters", [])
        monkeypatch.setattr(
            pipeline, "loaded_adapters", lambda _url, **_kw: [{"id": 0, "name": "b2_sft"}]
        )
        assert server._adapters("http://x") == ["b2_sft"]

        def slow(_url: str, **_kw: Any) -> list[dict[str, Any]]:
            raise TimeoutError("timed out")

        monkeypatch.setattr(pipeline, "loaded_adapters", slow)
        assert server._adapters("http://x") == ["b2_sft"]

    def test_the_request_names_adapters_only_when_given_them(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sent: list[dict[str, Any]] = []

        def capture(_self: Any, _path: str, payload: dict[str, Any]) -> dict[str, Any]:
            sent.append(payload)
            return {}

        monkeypatch.setattr(LlamaCppServerGenerator, "_post", capture)
        decoding = pipeline.DemoSettings.load().decoding
        messages = [{"role": "user", "content": "x"}]
        LlamaCppServerGenerator("http://x").generate(messages, 1, decoding)
        scales = [{"id": 0, "scale": 0.0}]
        LlamaCppServerGenerator("http://x", lora=scales).generate(messages, 1, decoding)
        assert "lora" not in sent[0]
        assert sent[1]["lora"] == scales


class TestRecordedRun:
    def test_absent_is_a_clear_404(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(evidence, "RECORDED_RUN", tmp_path / "none.json")
        assert client.get("/api/evidence/recorded-run").status_code == 404

    def test_served_exactly_as_stored(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        stored = {"recorded_at": "2026-11-05T00:00:00+00:00", "result": {"reward": {"reward": 0.5}}}
        path = tmp_path / "recorded.json"
        path.write_text(json.dumps(stored), encoding="utf-8")
        monkeypatch.setattr(evidence, "RECORDED_RUN", path)
        assert client.get("/api/evidence/recorded-run").json() == stored


class TestEvidence:
    def test_comparison_is_the_stored_file_unchanged(self, client: TestClient) -> None:
        stored = json.loads((evidence.EVIDENCE / "training_comparison.json").read_text("utf-8"))
        assert client.get("/api/evidence/comparison").json() == stored

    def test_works_without_docker(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def fail(*_a: Any, **_k: Any) -> None:
            raise AssertionError("evidence must not touch the sandbox")

        monkeypatch.setattr(server, "backend_available", fail)
        monkeypatch.setattr(server, "make_executor", fail)
        for path in ("comparison", "coverage-gap", "audit", "ledger", "runs"):
            assert client.get(f"/api/evidence/{path}").status_code == 200

    def test_missing_file_is_unavailable_not_invented(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(evidence, "EVIDENCE", tmp_path)
        assert client.get("/api/evidence/comparison").status_code == 404

    @pytest.mark.parametrize("run_id", ["..", "../..", "a/../..", "..%2f..", "%2e%2e"])
    def test_path_traversal_is_refused(self, client: TestClient, run_id: str) -> None:
        assert evidence.run_detail(run_id) is None
        response = client.get(f"/api/evidence/runs/{run_id}")
        assert response.status_code == 404 or "manifest" not in response.text

    def test_every_listed_run_can_be_opened(self, client: TestClient) -> None:
        rows = client.get("/api/evidence/runs").json()
        assert rows
        for row in rows:
            detail = client.get(f"/api/evidence/runs/{row['run_id']}").json()
            assert detail["summary"]["run_id"]

    def test_reported_runs_are_linked_to_their_configuration(self, client: TestClient) -> None:
        rows = {r["run_id"]: r for r in client.get("/api/evidence/runs").json()}
        reported = client.get("/api/evidence/comparison").json()["runs"]
        for config, ids in reported.items():
            for run_id in ids:
                assert rows[run_id]["reported_as"] == config

    def test_demo_data_matches_the_stored_experiment(self, client: TestClient) -> None:
        stored = client.get("/api/evidence/coverage-gap").json()
        assert stored["function"] == coverage_gap.FUNCTION
        scores = [s["mutation"]["score"] for s in stored["suites"]]
        assert scores[0] == pytest.approx(12 / 13)
        assert scores[1] == 0.0
        assert all(s["branch_coverage"] == 1.0 for s in stored["suites"])
        assert all(m["after"] or m["before"] for m in stored["mutants"])
