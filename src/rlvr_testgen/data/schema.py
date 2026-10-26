"""The canonical example schema.

Three datasets arrive in three different shapes. They are normalised here
exactly once, so that no format-handling logic ever leaks into the metrics, the
reward function, or the training loop.

Validation runs in ``__post_init__``: an invalid example cannot be constructed,
so nothing downstream needs to re-check these invariants.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any, Final

SOURCES: Final = frozenset({"mbpp", "humaneval", "real"})

REQUIRED_FIELDS: Final = frozenset(
    {"id", "source", "function_code", "function_name", "reference_solution"}
)

_UNSAFE_MODULE_CHARS: Final = re.compile(r"\W+")


class SchemaError(ValueError):
    """An example violated an invariant the rest of the pipeline relies on."""


@dataclass(frozen=True, slots=True)
class TestGenExample:
    """One function to be tested, plus everything needed to score a test suite.

    ``function_code`` is what the model is shown; ``reference_solution`` is what
    gets executed to score the tests it writes. They are currently identical for
    every source, but they are kept separate because Day 6 prompt design may
    choose to show less than it executes (a signature and docstring rather than
    a full body), and because the mutation engine substitutes the executed
    implementation while the shown one stays fixed.
    """

    # Not a dataclass field: tells pytest not to try collecting this as a test
    # class, since the name unavoidably starts with "Test".
    __test__ = False

    id: str
    source: str
    function_code: str
    function_name: str
    docstring: str | None
    reference_solution: str
    reference_tests: str | None
    imports: list[str]
    difficulty: str | None = None
    # Provenance (SRS FR-CR-06): where the record came from, under which
    # licence, from which revision of the source, and whether a person has
    # reviewed it. `tests_origin` distinguishes tests supplied with the source
    # from tests written for this project.
    origin: str | None = None
    licence: str | None = None
    source_revision: str | None = None
    review_status: str | None = None
    tests_origin: str | None = None

    def __post_init__(self) -> None:
        _validate(self)

    @property
    def module_name(self) -> str:
        """Import-safe module name used when writing this example to a sandbox."""
        cleaned = _UNSAFE_MODULE_CHARS.sub("_", self.id).strip("_").lower()
        return f"ex_{cleaned}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> TestGenExample:
        missing = REQUIRED_FIELDS - set(payload.keys())
        if missing:
            raise SchemaError(f"missing required field(s): {sorted(missing)}")
        return cls(
            id=str(payload["id"]),
            source=str(payload["source"]),
            function_code=str(payload["function_code"]),
            function_name=str(payload["function_name"]),
            docstring=_optional_str(payload.get("docstring")),
            reference_solution=str(payload["reference_solution"]),
            reference_tests=_optional_str(payload.get("reference_tests")),
            imports=[str(item) for item in payload.get("imports") or []],
            difficulty=_optional_str(payload.get("difficulty")),
            origin=_optional_str(payload.get("origin")),
            licence=_optional_str(payload.get("licence")),
            source_revision=_optional_str(payload.get("source_revision")),
            review_status=_optional_str(payload.get("review_status")),
            tests_origin=_optional_str(payload.get("tests_origin")),
        )


def defined_function_names(source: str) -> set[str]:
    """Names of functions actually *defined* anywhere in ``source``.

    Nested and async definitions count; a bare mention in a call or comment
    does not.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()
    return {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
    }


def extract_imports(source: str) -> list[str]:
    """Top-level module names imported by ``source``, sorted and deduplicated.

    Only the root package is kept (``os.path`` becomes ``os``), which is what
    matters for deciding whether the sandbox image can satisfy an example.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            modules.add(node.module.split(".")[0])
    return sorted(modules)


def extract_docstring(source: str, function_name: str) -> str | None:
    """Docstring of ``function_name`` as defined in ``source``, if any."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.name == function_name:
            return ast.get_docstring(node)
    return None


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value)
    return text or None


def _validate(example: TestGenExample) -> None:
    if not example.id.strip():
        raise SchemaError("id must be non-empty")
    if example.source not in SOURCES:
        raise SchemaError(
            f"{example.id}: unknown source {example.source!r}; expected one of {sorted(SOURCES)}"
        )
    if not example.function_name.strip():
        raise SchemaError(f"{example.id}: function_name must be non-empty")

    # pytest's default `python_functions = test*` collects any module-level
    # callable whose name begins with "test". The implementation and its tests
    # share one module, so such a function is collected as a test case and then
    # fails resolving its own parameters as fixtures. Left unchecked this
    # surfaces during training as a permanently-zero reward for an example that
    # is otherwise perfectly good - indistinguishable from the model writing
    # bad tests. Three MBPP tasks hit this (19, 46, 801).
    if example.function_name.startswith("test"):
        raise SchemaError(
            f"{example.id}: function_name {example.function_name!r} begins with 'test', "
            "which pytest would collect as a test case rather than treat as the "
            "function under test"
        )

    for field_name, code in (
        ("function_code", example.function_code),
        ("reference_solution", example.reference_solution),
    ):
        try:
            ast.parse(code)
        except SyntaxError as exc:
            raise SchemaError(f"{example.id}: {field_name} does not parse: {exc}") from exc

        # Substring matching would accept a name appearing only in a comment or
        # a call site. The reward loop imports this function and mutates its
        # body, so the contract is that it is *defined* here.
        if example.function_name not in defined_function_names(code):
            raise SchemaError(
                f"{example.id}: {field_name} does not define a function "
                f"named {example.function_name!r}"
            )
