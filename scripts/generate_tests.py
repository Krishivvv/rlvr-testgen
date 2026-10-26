"""Generate and score a test suite for one function in a Python file (SRS M17, FR-UI-05).

    uv run python scripts/generate_tests.py path/to/module.py function_name

Extracts the function from the file (through the syntax tree, never executed
on the host), asks the model for a pytest suite, then RUNS the suite in the
sandbox and reports its measured branch coverage and mutation score
(FR-SR-02). The suite is returned with evidence attached, never unverified.

This is the command-line form of the serving component, the fallback the SRS
cut list allows (FR-SR-07). It needs Docker and, for the default backend, a
local llama-server (see docs/training_runbook.md).
"""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

from rlvr_testgen.data.schema import TestGenExample
from rlvr_testgen.eval.prompts import PromptTemplate
from rlvr_testgen.metrics.extraction import extract_code
from rlvr_testgen.models.generator import DecodingConfig, LlamaCppServerGenerator
from rlvr_testgen.rewards.composite import CompositeReward

REPO = Path(__file__).resolve().parent.parent


def function_source(path: Path, name: str) -> str:
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.name == name:
            segment = ast.get_source_segment(text, node)
            if segment:
                return segment + "\n"
    raise SystemExit(f"no top-level function {name!r} in {path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("function")
    parser.add_argument("--server", default="http://127.0.0.1:8089")
    parser.add_argument("--prompt", type=Path, default=REPO / "configs/prompts/zero_shot.yaml")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    args = parser.parse_args(argv)

    code = function_source(args.file, args.function)
    task = TestGenExample(
        id=f"user/{args.function}",
        source="real",
        function_code=code,
        function_name=args.function,
        docstring=None,
        reference_solution=code,
        reference_tests=None,
        imports=[],
    )
    prompt = PromptTemplate.from_yaml(args.prompt)
    generator = LlamaCppServerGenerator(args.server)
    decoding = DecodingConfig(
        temperature=0.2, top_p=0.95, max_new_tokens=args.max_new_tokens, seed=1
    )
    completion = generator.generate(prompt.messages(task), 1, decoding)[0]
    with CompositeReward() as reward:
        result = reward.score(completion.text, function_code=code, function_name=args.function)
    print(extract_code(completion.text).code)
    print("-" * 72, file=sys.stderr)
    print(result.summary(), file=sys.stderr)
    coverage = result.coverage.get("branch_coverage", 0.0)
    mutation = result.mutation.get("score", 0.0)
    print(f"\nbranch coverage {coverage:.2f}   mutation score {mutation:.2f}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
