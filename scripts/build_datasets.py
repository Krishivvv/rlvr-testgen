"""Build, verify and cache the three dataset splits.

    uv run python scripts/build_datasets.py                 # full run, verifies in the sandbox
    uv run python scripts/build_datasets.py --skip-verify    # fast, no Docker needed
    uv run python scripts/build_datasets.py --limit 40       # smoke run

Verification executes every reference solution against its reference tests in
the Day 2 sandbox and drops any that fail. That step needs Docker; everything
else does not.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import statistics
import textwrap
import tokenize
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from rlvr_testgen.data.loaders import (
    load_humaneval,
    load_mbpp,
    load_real_functions,
    write_parquet,
)
from rlvr_testgen.data.schema import TestGenExample
from rlvr_testgen.data.validation import VerificationReport, verify_examples
from rlvr_testgen.metrics.mutation import implementation_digest
from rlvr_testgen.sandbox.executor import SandboxExecutor, daemon_available

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REAL = REPO_ROOT / "data" / "real_functions.jsonl"
DEFAULT_OUT = REPO_ROOT / "data" / "processed"
DEFAULT_DOCS = REPO_ROOT / "docs" / "datasets.md"
DEFAULT_MANIFEST = REPO_ROOT / "docs" / "corpus_manifest.json"
CORPUS_VERSION = "1"

logger = logging.getLogger("build_datasets")

# Token types that carry no lexical content.
_STRUCTURAL_TOKENS = frozenset(
    {
        tokenize.ENCODING,
        tokenize.NL,
        tokenize.NEWLINE,
        tokenize.INDENT,
        tokenize.DEDENT,
        tokenize.ENDMARKER,
        tokenize.COMMENT,
    }
)


@dataclass(slots=True)
class SplitStats:
    name: str
    purpose: str
    loaded: int
    skipped: int
    verified: int
    dropped: int
    mean_lines: float
    median_lines: float
    mean_tokens: float
    median_tokens: float
    docstring_pct: float
    with_tests_pct: float
    top_imports: list[tuple[str, int]]


def count_python_tokens(source: str) -> int:
    """Lexical Python tokens, via the standard library tokenizer.

    These are *not* model subword tokens. No tokenizer exists in this
    environment until Day 6 brings the base model, and reporting a fabricated
    token count from a characters-divided-by-four heuristic would be worse than
    reporting an exact measurement of something well defined. Re-measure in
    model tokens on Day 6, when prompt budgets actually matter.
    """
    try:
        return sum(
            1
            for token in tokenize.generate_tokens(io.StringIO(source).readline)
            if token.type not in _STRUCTURAL_TOKENS
        )
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return 0


def summarise(
    name: str,
    purpose: str,
    examples: Sequence[TestGenExample],
    *,
    skipped: int,
    report: VerificationReport | None,
) -> SplitStats:
    lines = [len(e.function_code.splitlines()) for e in examples] or [0]
    tokens = [count_python_tokens(e.function_code) for e in examples] or [0]
    imports: Counter[str] = Counter()
    for example in examples:
        imports.update(example.imports)

    total = len(examples) or 1
    return SplitStats(
        name=name,
        purpose=purpose,
        loaded=len(examples) + (len(report.failed) if report else 0),
        skipped=skipped,
        verified=len(examples),
        dropped=len(report.failed) if report else 0,
        mean_lines=statistics.fmean(lines),
        median_lines=statistics.median(lines),
        mean_tokens=statistics.fmean(tokens),
        median_tokens=statistics.median(tokens),
        docstring_pct=100.0 * sum(1 for e in examples if e.docstring) / total,
        with_tests_pct=100.0 * sum(1 for e in examples if e.reference_tests) / total,
        top_imports=imports.most_common(8),
    )


def deduplicate(
    splits: Sequence[tuple[str, str, list[TestGenExample]]],
) -> tuple[list[tuple[str, str, list[TestGenExample]]], list[dict[str, str]]]:
    """SRS FR-CR-03: one record per normalised implementation digest, across all splits.

    Splits are visited in order (train, validation, test), so a function that
    appears in two splits stays in the earlier one and is dropped from the
    later one - keeping the held-out split free of anything seen in training.
    """
    seen: dict[str, str] = {}
    duplicates: list[dict[str, str]] = []
    result = []
    for name, purpose, examples in splits:
        kept = []
        for example in examples:
            digest = implementation_digest(example.reference_solution)
            if digest in seen:
                duplicates.append({"dropped": example.id, "duplicate_of": seen[digest]})
                continue
            seen[digest] = example.id
            kept.append(example)
        result.append((name, purpose, kept))
    return result, duplicates


def split_digest(examples: Sequence[TestGenExample]) -> str:
    """SRS FR-CR-08: digest over the ordered task identifiers of a split."""
    return hashlib.sha256("\n".join(e.id for e in examples).encode("utf-8")).hexdigest()


def render_provenance(examples: Sequence[TestGenExample]) -> list[str]:
    if not examples:
        return []
    lines = [
        "",
        "## Provenance of the `real` split",
        "",
        "Every function was copied verbatim from the installed source of a published",
        "package by `scripts/harvest_real_functions.py`; the line range, version and",
        "licence are recorded per record. **The selection was made by the AI",
        "assistant and is pending the student's manual review; the reference tests",
        "were written for this project (not taken from the packages) and are kept",
        "only because they pass against the real implementation in the sandbox.**",
        "",
        "| Id | Origin | Licence | Difficulty |",
        "| -- | ------ | ------- | ---------- |",
    ]
    for e in examples:
        lines.append(f"| `{e.id}` | {e.origin} | {e.licence} | {e.difficulty} |")
    return lines


def render_docs(stats: Sequence[SplitStats], *, verified: bool) -> str:
    stamp = datetime.now(UTC).isoformat(timespec="seconds")
    lines = [
        "# Datasets",
        "",
        "Generated by `scripts/build_datasets.py`. Do not edit by hand.",
        "",
        f"Built {stamp}.",
        "",
        "**Schema-rejected** means the example failed a static invariant: it did",
        "not parse, it did not define the named function, or the function was",
        "named `test*` and would therefore be collected by pytest as a test case",
        "rather than treated as the function under test. **Execution-dropped**",
        "means the reference tests did not pass against the reference solution",
        "when actually run in the sandbox.",
        "",
        "| Split | Purpose | Kept | Schema-rejected | Execution-dropped |",
        "| ----- | ------- | ---: | ---------------: | ----------------: |",
    ]
    for s in stats:
        dropped = str(s.dropped) if verified else "not checked"
        lines.append(f"| `{s.name}` | {s.purpose} | {s.verified} | {s.skipped} | {dropped} |")

    lines += [
        "",
        "## Function statistics",
        "",
        "Token counts are **Python lexical tokens** from the standard library",
        "tokenizer, not model subword tokens. Re-measure in model tokens on Day 6,",
        "when prompt budgets start to matter.",
        "",
        "| Split | Lines (mean/median) | Tokens (mean/median) | Has docstring | Has reference tests |",
        "| ----- | ------------------- | -------------------- | ------------: | ------------------: |",
    ]
    for s in stats:
        lines.append(
            f"| `{s.name}` | {s.mean_lines:.1f} / {s.median_lines:.0f} "
            f"| {s.mean_tokens:.1f} / {s.median_tokens:.0f} "
            f"| {s.docstring_pct:.0f}% | {s.with_tests_pct:.0f}% |"
        )

    lines += ["", "## Import distribution", ""]
    for s in stats:
        if not s.top_imports:
            lines.append(f"- **`{s.name}`** — no third-party or stdlib imports recorded")
            continue
        rendered = ", ".join(f"`{module}` ({count})" for module, count in s.top_imports)
        lines.append(f"- **`{s.name}`** — {rendered}")

    lines += [
        "",
        "## Known limitations",
        "",
        "**Benchmark contamination.** MBPP and HumanEval are public and almost",
        "certainly present in Qwen2.5-Coder's pretraining data. Results on them",
        "measure a mixture of capability and memorisation. The hand-curated `real`",
        "split exists precisely to give an uncontaminated comparison point, and",
        "conclusions about generalisation should rest on it.",
        "",
        "**The validation split is not a clean test set.** HumanEval is used for",
        "checkpoint selection during training, so the model is indirectly fitted",
        "to it. Only the `real` split is genuinely held out.",
        "",
        "**The `real` split is outside the benchmarks, not unseen code.** It is",
        "drawn from the CPython standard library and `requests`, which are almost",
        "certainly in the base model's pre-training data too. It bounds the",
        "benchmark-contamination problem (FR-CR-04); it does not remove it.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build and verify the dataset splits.")
    parser.add_argument("--skip-verify", action="store_true", help="skip sandbox execution")
    parser.add_argument("--limit", type=int, default=None, help="cap examples per split")
    parser.add_argument("--real", type=Path, default=DEFAULT_REAL)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--docs", type=Path, default=DEFAULT_DOCS)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    # HuggingFace's HTTP stack logs every request at INFO, which buries the
    # verification progress we actually want to watch.
    for noisy in ("httpx", "httpcore", "urllib3", "filelock", "fsspec", "datasets"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    skips: dict[str, int] = {"mbpp": 0, "humaneval": 0, "real": 0}

    def counter(split: str):
        def record(example_id: str, reason: str) -> None:
            skips[split] += 1
            logger.debug("skipped %s: %s", example_id, reason)

        return record

    splits: list[tuple[str, str, list[TestGenExample]]] = [
        ("mbpp", "Train — GRPO rollouts", load_mbpp(on_skip=counter("mbpp"))),
        ("humaneval", "Val — checkpoint selection", load_humaneval(on_skip=counter("humaneval"))),
        (
            "real",
            "Test — held out, real code",
            load_real_functions(args.real, on_skip=counter("real")),
        ),
    ]
    if args.limit:
        splits = [(name, purpose, items[: args.limit]) for name, purpose, items in splits]

    verify = not args.skip_verify
    if verify and not daemon_available():
        logger.error("Docker daemon unreachable. Re-run with --skip-verify, or start Docker.")
        return 1

    stats: list[SplitStats] = []
    executor: SandboxExecutor | None = None
    verified_splits: list[tuple[str, str, list[TestGenExample]]] = []
    reports: dict[str, VerificationReport | None] = {}
    try:
        if verify:
            executor = SandboxExecutor()
            executor.reap_orphans()
            executor.ensure_image()

        for name, purpose, examples in splits:
            report: VerificationReport | None = None
            kept = examples
            if verify and examples and executor is not None:
                report = verify_examples(examples, executor)
                kept = report.passed
                for example, reason in report.failed:
                    logger.warning("dropped %s: %s", example.id, reason)
            verified_splits.append((name, purpose, kept))
            reports[name] = report
    finally:
        if executor is not None:
            executor.close()

    deduped, duplicates = deduplicate(verified_splits)
    for item in duplicates:
        logger.warning("duplicate %s of %s dropped", item["dropped"], item["duplicate_of"])
    manifest_splits: dict[str, dict[str, object]] = {}
    real_examples: list[TestGenExample] = []
    for name, purpose, kept in deduped:
        written = write_parquet(args.out_dir / f"{name}.parquet", kept)
        logger.info("%s: wrote %d example(s)", name, written)
        stats.append(summarise(name, purpose, kept, skipped=skips[name], report=reports[name]))
        failed = reports[name]
        manifest_splits[name] = {
            "count": len(kept),
            "ordered_id_digest": split_digest(kept),
            "schema_rejected": skips[name],
            "execution_dropped": len(failed.failed) if failed else None,
        }
        if name == "real":
            real_examples = kept

    manifest = {
        "corpus_version": CORPUS_VERSION,
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "verified_in_sandbox": verify,
        "splits": manifest_splits,
        "cross_split_duplicates_dropped": duplicates,
        "disjoint": True,
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    args.docs.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        f"| `{name}` | {info['count']} | `{str(info['ordered_id_digest'])[:16]}...` |"
        for name, info in manifest_splits.items()
    ]
    docs = render_docs(stats, verified=verify)
    docs += "\n".join(
        [
            "",
            "## Corpus version and split digests (FR-CR-08)",
            "",
            f"Corpus version **{CORPUS_VERSION}**. Each digest is SHA-256 over the split's",
            "ordered task identifiers; the full record is in `docs/corpus_manifest.json`.",
            f"Cross-split duplicates dropped (FR-CR-03): {len(duplicates)}.",
            "",
            "| Split | Count | Ordered-id digest |",
            "| ----- | ----: | ----------------- |",
            *rows,
        ]
    )
    docs += "\n".join(render_provenance(real_examples)) + "\n"
    args.docs.write_text(docs, encoding="utf-8")

    print()
    for s in stats:
        detail = f"{s.verified} kept"
        if s.skipped:
            detail += f", {s.skipped} schema-rejected"
        if verify and s.dropped:
            detail += f", {s.dropped} execution-dropped"
        print(f"  {s.name:<10} {detail}")
    print(f"\nparquet -> {args.out_dir}\ndocs    -> {args.docs}")

    if not any(s.name == "real" and s.verified for s in stats):
        print(
            textwrap.dedent(f"""
            NOTE: the `real` split is empty. It is hand-curated and cannot be
            generated - see docs/curating_real_functions.md. Until it exists,
            every result is measured only on data the base model has very
            likely already seen ({args.real}).
            """).strip()
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
