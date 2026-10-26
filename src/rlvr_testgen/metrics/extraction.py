"""Recover candidate test code from a raw model completion (SRS FR-SA-01).

Models wrap code in markdown fences inconsistently: sometimes tagged
``python``, sometimes untagged, sometimes split across several blocks,
sometimes with an opening fence and no closing one, and sometimes with no
fence at all and a sentence of prose before or after. A parsing bug here looks
exactly like a model-quality problem downstream, so every case is handled
explicitly and the rule that applied is recorded.

This is the one place in the analyser that works on text: extraction precedes
parsing by definition. Everything after it works on the syntax tree.

Pure, deterministic, and total: any input, including ``None``-like empty
strings and enormous outputs, returns an :class:`Extraction`.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from typing import Final

RULE_EMPTY: Final = "empty"
RULE_FENCED_PYTHON: Final = "fenced_python"
RULE_FENCED_UNTAGGED: Final = "fenced_untagged"
RULE_FENCED_OTHER: Final = "fenced_other_language"
RULE_FENCED_MULTIPLE: Final = "fenced_multiple"
RULE_FENCED_UNCLOSED: Final = "fenced_unclosed"
RULE_UNFENCED: Final = "unfenced"
RULE_UNFENCED_TRIMMED: Final = "unfenced_trimmed"

_PYTHON_TAGS: Final = frozenset({"python", "py", "python3", "pytest"})

# An opening fence: three or more backticks, an optional info string, newline.
_FENCE: Final = re.compile(r"^[ \t]*```+[ \t]*([\w+.-]*)[^\n]*$", re.MULTILINE)

# Lines that plausibly begin Python test code, used to trim leading prose.
_CODE_START: Final = re.compile(r"^(import |from |def |async def |class |@|assert )")

#: Bound on the work done trimming unfenced prose, so pathological completions
#: cannot make extraction quadratic.
_MAX_LINES: Final = 4000
_MAX_TRAILING_TRIM: Final = 60


@dataclass(frozen=True, slots=True)
class Extraction:
    """The code recovered from a completion and how it was found."""

    code: str
    rule: str
    block_count: int = 0

    @property
    def is_empty(self) -> bool:
        return not self.code.strip()


def extract_code(completion: str | None) -> Extraction:
    """Return the candidate test code contained in ``completion``."""
    text = (completion or "").replace("\r\n", "\n")
    if not text.strip():
        return Extraction("", RULE_EMPTY)

    blocks, unclosed = _fenced_blocks(text)
    if blocks:
        return _choose_blocks(blocks)
    if unclosed is not None:
        return Extraction(unclosed.strip("\n") + "\n", RULE_FENCED_UNCLOSED, 1)
    return _unfenced(text)


def _fenced_blocks(text: str) -> tuple[list[tuple[str, str]], str | None]:
    """Split ``text`` into (language, body) fenced blocks.

    Returns the closed blocks, and the body after a final opening fence that
    was never closed (a truncated completion), if there is one.
    """
    blocks: list[tuple[str, str]] = []
    lines = text.split("\n")
    language: str | None = None
    body: list[str] = []
    for line in lines:
        match = _FENCE.match(line)
        if match is None:
            if language is not None:
                body.append(line)
            continue
        if language is None:
            language = match.group(1).lower()
            body = []
        else:
            blocks.append((language, "\n".join(body)))
            language = None
            body = []
    unclosed = "\n".join(body) if language is not None and any(s.strip() for s in body) else None
    return blocks, unclosed


def _choose_blocks(blocks: list[tuple[str, str]]) -> Extraction:
    tagged = [body for language, body in blocks if language in _PYTHON_TAGS]
    untagged = [body for language, body in blocks if language == ""]
    if tagged:
        chosen, rule = tagged, RULE_FENCED_PYTHON
    elif untagged:
        chosen, rule = untagged, RULE_FENCED_UNTAGGED
    else:
        chosen, rule = [body for _, body in blocks], RULE_FENCED_OTHER

    chosen = [body for body in chosen if body.strip()]
    if not chosen:
        return Extraction("", RULE_EMPTY, len(blocks))
    if len(chosen) > 1:
        # Tests are often split across blocks (imports, then tests). Joining
        # them in order is right far more often than picking one.
        return Extraction(
            "\n\n".join(body.strip("\n") for body in chosen) + "\n",
            RULE_FENCED_MULTIPLE,
            len(chosen),
        )
    return Extraction(chosen[0].strip("\n") + "\n", rule, 1)


def _parses(code: str) -> bool:
    try:
        ast.parse(code)
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        return False
    return True


def _unfenced(text: str) -> Extraction:
    if _parses(text):
        return Extraction(text.strip("\n") + "\n", RULE_UNFENCED)

    lines = text.split("\n")[:_MAX_LINES]
    start = next((i for i, line in enumerate(lines) if _CODE_START.match(line)), None)
    if start is None:
        # Nothing that looks like code: hand it on unchanged so the parse
        # stage records it as structurally invalid.
        return Extraction(text, RULE_UNFENCED)

    end = len(lines)
    for _ in range(_MAX_TRAILING_TRIM):
        if end <= start:
            break
        candidate = "\n".join(lines[start:end]).strip("\n")
        if candidate and _parses(candidate):
            return Extraction(candidate + "\n", RULE_UNFENCED_TRIMMED)
        end -= 1
    return Extraction("\n".join(lines[start:]).strip("\n") + "\n", RULE_UNFENCED_TRIMMED)
