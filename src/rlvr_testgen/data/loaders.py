"""Dataset loaders. One per source, all emitting :class:`TestGenExample`.

Callers must never be able to tell which benchmark an example came from apart
from reading ``example.source``. Every format difference is resolved here.

Convention for ``reference_tests``: it is pytest code that assumes the function
under test is already defined **in the same module**, with no import line. The
execution layer concatenates the implementation and the tests into one file, so
substituting a mutant later means replacing only the first half.
"""

from __future__ import annotations

import ast
import json
import logging
import textwrap
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from datasets import load_dataset

from rlvr_testgen.data.schema import (
    SchemaError,
    TestGenExample,
    defined_function_names,
    extract_docstring,
    extract_imports,
)

logger = logging.getLogger(__name__)

SkipHandler = Callable[[str, str], None]


def _default_on_skip(example_id: str, reason: str) -> None:
    logger.warning("skipped %s: %s", example_id, reason)


def load_mbpp(*, on_skip: SkipHandler | None = None) -> list[TestGenExample]:
    """Load MBPP (Mostly Basic Python Problems) across all splits.

    MBPP gives a natural-language description, a reference implementation, and
    a list of bare ``assert`` strings. It does not say which function is the
    target, so that has to be inferred.
    """
    skip = on_skip or _default_on_skip
    examples: list[TestGenExample] = []

    for split_name, split in load_dataset("google-research-datasets/mbpp", "full").items():
        revision = f"hf-fingerprint:{getattr(split, '_fingerprint', 'unknown')}"
        for row in split:
            example_id = f"mbpp/{row['task_id']}"
            code = str(row["code"])
            asserts = [str(line) for line in row["test_list"]]
            setup = str(row.get("test_setup_code") or "")

            function_name = _infer_mbpp_target(code, asserts)
            if function_name is None:
                skip(example_id, "could not identify the function under test")
                continue

            try:
                examples.append(
                    TestGenExample(
                        id=example_id,
                        source="mbpp",
                        function_code=code,
                        function_name=function_name,
                        # MBPP code rarely carries a docstring; `text` is the
                        # authoritative specification, so it is the fallback.
                        docstring=extract_docstring(code, function_name) or str(row["text"]),
                        reference_solution=code,
                        reference_tests=_mbpp_tests(function_name, asserts, setup),
                        imports=extract_imports(code),
                        difficulty=split_name,
                        origin=(
                            "huggingface:google-research-datasets/mbpp "
                            f"(config full, split {split_name}, task {row['task_id']})"
                        ),
                        licence="CC-BY-4.0",
                        source_revision=revision,
                        review_status="published benchmark; not individually reviewed",
                        tests_origin="supplied with the source (MBPP test_list)",
                    )
                )
            except SchemaError as exc:
                skip(example_id, str(exc))

    return examples


def load_humaneval(*, on_skip: SkipHandler | None = None) -> list[TestGenExample]:
    """Load HumanEval.

    HumanEval splits the function across two fields: ``prompt`` holds imports,
    signature and docstring, ``canonical_solution`` holds only the body. They
    are concatenated to recover a complete function.
    """
    skip = on_skip or _default_on_skip
    examples: list[TestGenExample] = []

    dataset = load_dataset("openai/openai_humaneval")["test"]
    revision = f"hf-fingerprint:{getattr(dataset, '_fingerprint', 'unknown')}"
    for row in dataset:
        example_id = str(row["task_id"]).replace("/", "-").lower()
        entry_point = str(row["entry_point"])
        solution = f"{row['prompt']}{row['canonical_solution']}"

        try:
            examples.append(
                TestGenExample(
                    id=example_id,
                    source="humaneval",
                    function_code=solution,
                    function_name=entry_point,
                    docstring=extract_docstring(solution, entry_point),
                    reference_solution=solution,
                    reference_tests=_humaneval_tests(entry_point, str(row["test"])),
                    imports=extract_imports(str(row["prompt"])),
                    difficulty=None,
                    origin=f"huggingface:openai/openai_humaneval (split test, {row['task_id']})",
                    licence="MIT",
                    source_revision=revision,
                    review_status="published benchmark; not individually reviewed",
                    tests_origin="supplied with the source (HumanEval check())",
                )
            )
        except SchemaError as exc:
            skip(example_id, str(exc))

    return examples


def load_real_functions(
    path: str | Path, *, on_skip: SkipHandler | None = None
) -> list[TestGenExample]:
    """Load the hand-curated real-world split from a JSONL file.

    This split is manual work and is not reproducible by any script, which is
    why it is tracked in git while every other data file is ignored.
    """
    skip = on_skip or _default_on_skip
    source = Path(path)
    if not source.is_file():
        logger.warning("real-functions file not found: %s", source)
        return []

    examples: list[TestGenExample] = []
    for line_number, payload in _read_jsonl(source):
        example_id = str(payload.get("id") or f"{source.name}:{line_number}")
        try:
            example = TestGenExample.from_dict({**payload, "source": "real"})
        except SchemaError as exc:
            skip(example_id, str(exc))
            continue
        examples.append(example)
    return examples


# Declared explicitly rather than inferred, so column order is stable and a
# column that happens to be all-null in one split does not change type.
_ARROW_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("source", pa.string()),
        ("function_code", pa.string()),
        ("function_name", pa.string()),
        ("docstring", pa.string()),
        ("reference_solution", pa.string()),
        ("reference_tests", pa.string()),
        ("imports", pa.list_(pa.string())),
        ("difficulty", pa.string()),
        ("origin", pa.string()),
        ("licence", pa.string()),
        ("source_revision", pa.string()),
        ("review_status", pa.string()),
        ("tests_origin", pa.string()),
    ]
)


def write_parquet(path: str | Path, examples: Iterable[TestGenExample]) -> int:
    """Cache a split to parquet. Second and subsequent loads skip the network."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    rows = [example.to_dict() for example in examples]
    pq.write_table(pa.Table.from_pylist(rows, schema=_ARROW_SCHEMA), destination)
    return len(rows)


def read_parquet(path: str | Path) -> list[TestGenExample]:
    """Load a cached split. Examples are re-validated on construction."""
    table = pq.read_table(Path(path))
    return [TestGenExample.from_dict(row) for row in table.to_pylist()]


def write_jsonl(path: str | Path, examples: Iterable[TestGenExample]) -> int:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with destination.open("w", encoding="utf-8", newline="\n") as handle:
        for example in examples:
            handle.write(json.dumps(example.to_dict(), ensure_ascii=False) + "\n")
            count += 1
    return count


def _read_jsonl(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    with path.open(encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, start=1):
            text = raw.strip()
            if not text or text.startswith("//"):
                continue
            try:
                payload = json.loads(text)
            except json.JSONDecodeError as exc:
                logger.warning("%s line %d: invalid JSON: %s", path, line_number, exc)
                continue
            if isinstance(payload, dict):
                yield line_number, payload


def _infer_mbpp_target(code: str, asserts: Iterable[str]) -> str | None:
    """Work out which defined function MBPP's tests are actually exercising.

    MBPP states no entry point. The reliable signal is the intersection of
    functions defined in the solution with functions called by the tests;
    helper functions are defined but never called directly by the asserts.
    """
    defined = defined_function_names(code)
    if not defined:
        return None

    called = _call_counts("\n".join(asserts))
    candidates = defined & called.keys()
    if len(candidates) == 1:
        return next(iter(candidates))
    if candidates:
        # Ambiguous: several defined functions are called. Prefer whichever the
        # tests call most often, which is the one under test.
        #
        # Counted from the AST, not by substring. A function named `a` would
        # otherwise match the `a` inside every `assert` and beat the real
        # target on any MBPP task with a single-letter helper.
        # `sorted` first so ties resolve deterministically.
        return max(sorted(candidates), key=lambda name: called[name])

    # No overlap - the tests may call through an alias. Fall back to the last
    # top-level definition, which is MBPP's usual layout for the target.
    top_level = _top_level_function_names(code)
    return top_level[-1] if top_level else None


def _call_counts(source: str) -> Counter[str]:
    """How many times each name is *called* in ``source``."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return Counter()
    counts: Counter[str] = Counter()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                counts[node.func.id] += 1
            elif isinstance(node.func, ast.Attribute):
                counts[node.func.attr] += 1
    return counts


def _top_level_function_names(code: str) -> list[str]:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    return [
        node.name for node in tree.body if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
    ]


def _mbpp_tests(function_name: str, asserts: Iterable[str], setup: str) -> str | None:
    """Wrap MBPP's bare assert strings into a runnable pytest function."""
    body = "\n".join(line.strip() for line in asserts if line.strip())
    if not body:
        return None
    parts = []
    if setup.strip():
        parts.append(setup.strip())
    parts.append(f"def test_{function_name}():\n{textwrap.indent(body, '    ')}")
    return "\n\n".join(parts) + "\n"


def _humaneval_tests(entry_point: str, test_code: str) -> str:
    """Turn HumanEval's ``check(candidate)`` harness into a pytest function."""
    return f"{test_code.strip()}\n\n\ndef test_{entry_point}():\n    check({entry_point})\n"
