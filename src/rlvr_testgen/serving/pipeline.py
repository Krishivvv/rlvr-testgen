"""One function in, a scored test suite out: the demo pipeline, with progress events.

Shared by ``scripts/generate_tests.py`` and the web app, so both run the same
extraction, prompt, decoding and reward. Pasted source is only ever PARSED here
(through the syntax tree); it and the model's tests execute only in the sandbox,
through :class:`~rlvr_testgen.rewards.composite.CompositeReward`.
"""

from __future__ import annotations

import ast
import difflib
import json
import logging
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml

from rlvr_testgen.data.schema import TestGenExample
from rlvr_testgen.eval.prompts import TRAINING_SPLIT, PromptError, PromptTemplate
from rlvr_testgen.eval.runner import load_splits
from rlvr_testgen.metrics.extraction import extract_code
from rlvr_testgen.metrics.mutation import Mutant
from rlvr_testgen.models.generator import DecodingConfig, Generator, LlamaCppServerGenerator
from rlvr_testgen.rewards.composite import STAGE_HARNESS, CompositeReward, RewardResult
from rlvr_testgen.sandbox.factory import backend_available
from rlvr_testgen.serving.test_report import run_report

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = REPO_ROOT / "configs" / "serving" / "demo.yaml"

logger = logging.getLogger(__name__)

# The five steps a person sees. Steps 3 and 4 share one sandbox run (see run()).
STEP_EXTRACT = "extract"
STEP_GENERATE = "generate"
STEP_SANDBOX = "sandbox"
STEP_MUTANTS = "mutants"
STEP_REWARD = "reward"
STEPS = (STEP_EXTRACT, STEP_GENERATE, STEP_SANDBOX, STEP_MUTANTS, STEP_REWARD)


class ExtractionError(ValueError):
    """The pasted source has no usable function; the message is shown to the user."""


class AdapterNotLoadedError(RuntimeError):
    """A policy's adapter is not in the model server."""


class PipelineError(RuntimeError):
    """A step could not run; the message is shown to the user."""

    def __init__(self, step: str, message: str) -> None:
        super().__init__(message)
        self.step = step


@dataclass(frozen=True, slots=True)
class WebPolicy:
    prompt_path: Path
    label: str
    name: str
    state: str
    adapters: tuple[str, ...]
    detail: str


@dataclass(frozen=True, slots=True)
class DemoSettings:
    prompt_path: Path
    server_url: str
    model_label: str
    model_build: str
    model_short: str
    model_state: str
    decoding: DecodingConfig
    adapter_dir: Path
    adapter_sources: dict[str, Path]
    default_policy: str
    policies: dict[str, WebPolicy]
    policy: str | None = None
    adapters: tuple[str, ...] = ()

    @classmethod
    def load(cls, path: Path = CONFIG_PATH) -> DemoSettings:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))["demo"]
        decoding = raw["decoding"]
        return cls(
            prompt_path=REPO_ROOT / raw["prompt"],
            server_url=str(raw["server_url"]),
            model_label=str(raw["model_label"]),
            model_build=str(raw["model_build"]),
            model_short=str(raw["model_short"]),
            model_state=str(raw["model_state"]),
            decoding=DecodingConfig(
                temperature=float(decoding["temperature"]),
                top_p=float(decoding["top_p"]),
                max_new_tokens=int(decoding["max_new_tokens"]),
                seed=int(decoding["seed"]),
            ),
            adapter_dir=REPO_ROOT / raw["adapter_dir"],
            adapter_sources={
                name: REPO_ROOT / path for name, path in raw["adapter_sources"].items()
            },
            default_policy=str(raw["default_policy"]),
            policies={
                key: WebPolicy(
                    prompt_path=REPO_ROOT / entry["prompt"],
                    label=str(entry["label"]),
                    name=str(entry["name"]),
                    state=str(entry["state"]),
                    adapters=tuple(str(name) for name in entry["adapters"]),
                    detail=str(entry["detail"]),
                )
                for key, entry in raw["web_policies"].items()
            },
        )

    def for_policy(self, key: str, *, sample: int = 0) -> DemoSettings:
        """These settings with one policy selected, and sample ``sample`` of its outputs."""
        policy = self.policies[key]
        return replace(
            self,
            prompt_path=policy.prompt_path,
            model_state=policy.state,
            policy=key,
            adapters=policy.adapters,
            decoding=replace(self.decoding, seed=self.decoding.seed + sample),
        )


def _bound_names(node: ast.stmt) -> set[str]:
    """The module-level names a statement defines, if it is one worth keeping."""
    if isinstance(node, ast.Import | ast.ImportFrom):
        return {(alias.asname or alias.name).split(".")[0] for alias in node.names}
    if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
        return {node.name}
    if isinstance(node, ast.Assign):
        return {target.id for target in node.targets if isinstance(target, ast.Name)}
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        return {node.target.id}
    return set()


def extract_function(source: str, name: str) -> str:
    """The top-level function ``name``, with the imports and helpers it uses.

    Parses; never executes. Other module-level code is left out, so a pasted file's
    side effects do not travel with the function. What is kept runs only in the sandbox.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise ExtractionError(f"This is not valid Python: line {exc.lineno}: {exc.msg}") from exc
    functions = [
        node for node in tree.body if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
    ]
    target = next((node for node in functions if node.name == name), None)
    if target is None:
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and any(
                isinstance(item, ast.FunctionDef | ast.AsyncFunctionDef) and item.name == name
                for item in node.body
            ):
                raise ExtractionError(
                    f"'{name}' is a method inside class {node.name}. "
                    "Tests are written for top-level functions, so move it out of the class."
                )
        found = [node.name for node in functions]
        if not found:
            raise ExtractionError("No functions found. Write one that starts with def.")
        raise ExtractionError(
            f"No top-level function named '{name}'. Functions found: {', '.join(found)}."
        )

    keep: list[ast.stmt] = [target]
    pending: list[ast.stmt] = [target]
    while pending:
        used = {n.id for n in ast.walk(pending.pop()) if isinstance(n, ast.Name)}
        for node in tree.body:
            if node not in keep and _bound_names(node) & used:
                keep.append(node)
                pending.append(node)
    segments = [ast.get_source_segment(source, node) for node in tree.body if node in keep]
    return "\n\n".join(segment for segment in segments if segment) + "\n"


def prompt_messages(prompt: PromptTemplate, task: TestGenExample) -> list[dict[str, str]]:
    """Chat messages for ``task``, with the prompt's worked examples if it has any."""
    if not prompt.exemplar_ids:
        return prompt.messages(task)
    training = {e.id: e for e in load_splits(())[TRAINING_SPLIT]}
    return prompt.messages(task, prompt.resolve_exemplars(training))


def loaded_adapters(server_url: str, *, timeout: float = 30.0) -> list[dict[str, Any]]:
    """The adapters ``llama-server`` holds, each with its id and its file's stem as a name."""
    with urllib.request.urlopen(f"{server_url}/lora-adapters", timeout=timeout) as response:
        rows = json.loads(response.read())
    return [{"id": row["id"], "name": Path(str(row["path"])).stem} for row in rows]


def lora_scales(loaded: Sequence[dict[str, Any]], wanted: Sequence[str]) -> list[dict[str, Any]]:
    """An explicit scale for every loaded adapter.

    Explicit because a request naming no adapters gets the server's default scale, which
    is not necessarily 0. Nothing may run a trained policy by accident.
    """
    names = {row["name"] for row in loaded}
    missing = [name for name in wanted if name not in names]
    if missing:
        raise AdapterNotLoadedError(f"Not loaded in the model server: {', '.join(missing)}")
    return [{"id": row["id"], "scale": 1.0 if row["name"] in wanted else 0.0} for row in loaded]


def build_task(function_code: str, function_name: str) -> TestGenExample:
    return TestGenExample(
        id=f"user/{function_name}",
        source="real",
        function_code=function_code,
        function_name=function_name,
        docstring=None,
        reference_solution=function_code,
        reference_tests=None,
        imports=[],
    )


def mutant_changes(function_code: str, mutants: Sequence[Mutant]) -> list[dict[str, Any]]:
    """Each planted bug and the line it changed, for display.

    Mutants are stored normalised, so they are compared with the normalised
    function; what changed is then exactly the planted fault.
    """
    original = ast.unparse(ast.parse(function_code)).splitlines()
    described = []
    for mutant in mutants:
        changed = mutant.source.splitlines()
        before: list[str] = []
        after: list[str] = []
        for line in difflib.ndiff(original, changed):
            if line.startswith("- "):
                before.append(line[2:].strip())
            elif line.startswith("+ "):
                after.append(line[2:].strip())
        described.append(
            {
                "id": mutant.id,
                "operator": mutant.operator,
                "line": mutant.line,
                "before": "\n".join(before),
                "after": "\n".join(after),
            }
        )
    return described


ProgressFn = Callable[[str, str, str | None], None]
"""``progress(step, state, detail)``; state: running, completed, failed or skipped."""


def run(
    source: str,
    function_name: str,
    *,
    settings: DemoSettings,
    progress: ProgressFn,
    generator: Generator | None = None,
    reward_factory: Callable[[], CompositeReward] = CompositeReward,
    sandbox_available: Callable[[], bool] = backend_available,
) -> dict[str, Any]:
    """Extract, generate, then score in the sandbox. Raises :class:`PipelineError`.

    The reference run and the mutant runs happen inside one sandbox run, which
    reports only when it finishes (that is what makes a reward affordable), so
    steps 3 and 4 show as running together rather than as an invented sequence.
    """
    progress(STEP_EXTRACT, "running", None)
    try:
        function_code = extract_function(source, function_name)
    except ExtractionError as exc:
        raise PipelineError(STEP_EXTRACT, str(exc)) from exc
    lines = len(function_code.splitlines())
    progress(STEP_EXTRACT, "completed", f"{function_name}, {lines} lines")

    progress(STEP_GENERATE, "running", "The model is writing tests on the CPU")
    task = build_task(function_code, function_name)
    prompt = PromptTemplate.from_yaml(settings.prompt_path)
    try:
        model = generator or LlamaCppServerGenerator(
            settings.server_url,
            lora=lora_scales(loaded_adapters(settings.server_url), settings.adapters),
        )
        generation = model.generate(prompt_messages(prompt, task), 1, settings.decoding)[0]
    except PromptError as exc:
        raise PipelineError(STEP_GENERATE, f"The prompt could not be built: {exc}") from exc
    except AdapterNotLoadedError as exc:
        raise PipelineError(STEP_GENERATE, str(exc)) from exc
    except Exception as exc:
        logger.warning("generation failed: %s", exc)
        message = "The model server did not respond. demo\\run_app.ps1 starts it."
        raise PipelineError(STEP_GENERATE, message) from exc
    progress(STEP_GENERATE, "completed", f"{generation.completion_tokens} tokens")

    if not sandbox_available():
        raise PipelineError(STEP_SANDBOX, "Docker is not reachable. Start Docker Desktop first.")

    planted: list[dict[str, Any]] = []

    def on_stage(stage: str, info: dict[str, Any]) -> None:
        if stage == "mutants_planted":
            planted.extend(mutant_changes(function_code, info["mutants"]))
            progress(STEP_MUTANTS, "running", f"{len(planted)} bugs planted")
        elif stage == "sandbox_started":
            progress(STEP_SANDBOX, "running", "Running inside the sandbox")

    try:
        with reward_factory() as reward:
            result = reward.score(
                generation.text,
                function_code=function_code,
                function_name=function_name,
                on_stage=on_stage,
            )
            test_code = extract_code(generation.text).code
            report = None
            # A timed-out suite would only time out again.
            if result.execution and result.execution.get("status") != "timeout":
                report = run_report(test_code, function_code, function_name, reward.executor)
    except Exception as exc:
        raise PipelineError(STEP_SANDBOX, f"The sandbox could not run: {exc}") from exc

    _report_sandbox(result, planted, progress)
    progress(STEP_REWARD, "running", None)
    progress(STEP_REWARD, "completed", f"{result.reward:.3f}")
    return {
        "function_name": function_name,
        "function_code": function_code,
        "prompt": prompt.name,
        "policy": settings.policy,
        "generation": generation.to_dict(),
        "test_code": test_code,
        "test_report": report,
        "reward": result.to_dict(),
        "mutants": planted,
        "model": {
            "label": settings.model_label,
            "build": settings.model_build,
            "state": settings.model_state,
        },
    }


def _report_sandbox(
    result: RewardResult, planted: Sequence[dict[str, Any]], progress: ProgressFn
) -> None:
    execution = result.execution
    if result.short_circuit_stage == STAGE_HARNESS:
        progress(STEP_SANDBOX, "failed", execution.get("detail") or "The measurement failed")
        progress(STEP_MUTANTS, "skipped", "No reliable measurement")
        return
    if not execution:
        reason = "The model's output contained no runnable tests"
        progress(STEP_SANDBOX, "skipped", reason)
        progress(STEP_MUTANTS, "skipped", reason)
        return
    progress(
        STEP_SANDBOX,
        "completed",
        f"{execution.get('passed', 0)} passed, {execution.get('failed', 0)} failed on your function",
    )
    mutation = result.mutation
    if mutation.get("scored"):
        progress(
            STEP_MUTANTS,
            "completed",
            f"{mutation.get('killed', 0)} of {mutation.get('scored', 0)} bugs caught",
        )
    else:
        progress(
            STEP_MUTANTS,
            "skipped",
            f"{len(planted)} planted, not run: the tests failed on your function first",
        )
