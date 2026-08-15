"""Data layer tests.

No network and no Docker: this covers the schema invariants, the MBPP/HumanEval
normalisation helpers, and serialisation round-trips. The loaders themselves are
exercised end-to-end by `scripts/build_datasets.py`.
"""

import ast

import pytest

from rlvr_testgen.data.loaders import (
    _humaneval_tests,
    _infer_mbpp_target,
    _mbpp_tests,
    read_parquet,
    write_parquet,
)
from rlvr_testgen.data.schema import (
    SchemaError,
    TestGenExample,
    defined_function_names,
    extract_docstring,
    extract_imports,
)
from rlvr_testgen.data.validation import build_check_module

ADD = "def add(a, b):\n    return a + b\n"

VALID = {
    "id": "real/add",
    "source": "real",
    "function_code": ADD,
    "function_name": "add",
    "docstring": None,
    "reference_solution": ADD,
    "reference_tests": "def test_add():\n    assert add(1, 2) == 3\n",
    "imports": [],
    "difficulty": None,
}


def example(**overrides: object) -> TestGenExample:
    return TestGenExample(**{**VALID, **overrides})  # type: ignore[arg-type]


class TestSchemaValidation:
    def test_accepts_a_well_formed_example(self) -> None:
        assert example().function_name == "add"

    def test_rejects_unparseable_reference_solution(self) -> None:
        with pytest.raises(SchemaError, match="does not parse"):
            example(reference_solution="def add(a, b:\n")

    def test_rejects_unparseable_function_code(self) -> None:
        with pytest.raises(SchemaError, match="does not parse"):
            example(function_code="def add(:\n")

    def test_rejects_name_that_is_merely_mentioned(self) -> None:
        """A name in a comment or a call site must not satisfy the contract.

        This is the case substring matching would wrongly accept. The reward
        loop imports and mutates the function, so it must be defined.
        """
        with pytest.raises(SchemaError, match="does not define"):
            example(function_code="# add() is documented elsewhere\ndef other():\n    pass\n")

    def test_rejects_target_named_like_a_pytest_test(self) -> None:
        """A function named test* is collected by pytest as a test case.

        Since the implementation and its tests share one module, such an
        example can never be scored correctly. Rejecting it here turns a
        permanently-zero reward during training into an explicit data error.
        """
        code = "def test_distinct(data):\n    return len(data) == len(set(data))\n"
        with pytest.raises(SchemaError, match="begins with 'test'"):
            example(
                function_code=code,
                reference_solution=code,
                function_name="test_distinct",
                reference_tests=None,
            )

    def test_rejects_unknown_source(self) -> None:
        with pytest.raises(SchemaError, match="unknown source"):
            example(source="synthetic")

    def test_rejects_empty_id(self) -> None:
        with pytest.raises(SchemaError, match="id must be non-empty"):
            example(id="   ")

    def test_from_dict_reports_missing_fields(self) -> None:
        with pytest.raises(SchemaError, match="missing required field"):
            TestGenExample.from_dict({"id": "x", "source": "real"})

    def test_module_name_is_import_safe(self) -> None:
        assert example(id="HumanEval/12").module_name == "ex_humaneval_12"


class TestAstHelpers:
    def test_defined_function_names_includes_nested(self) -> None:
        source = "def outer():\n    def inner():\n        pass\n    return inner\n"
        assert defined_function_names(source) == {"outer", "inner"}

    def test_defined_function_names_on_broken_source(self) -> None:
        assert defined_function_names("def (:") == set()

    def test_extract_imports_keeps_root_package_only(self) -> None:
        source = "import os.path\nfrom collections.abc import Mapping\nimport re\n"
        assert extract_imports(source) == ["collections", "os", "re"]

    def test_extract_imports_ignores_relative(self) -> None:
        assert extract_imports("from . import sibling\n") == []

    def test_extract_docstring_targets_the_named_function(self) -> None:
        source = 'def a():\n    """A."""\n\ndef b():\n    """B."""\n'
        assert extract_docstring(source, "b") == "B."

    def test_extract_docstring_absent(self) -> None:
        assert extract_docstring(ADD, "add") is None


class TestMbppNormalisation:
    def test_identifies_the_called_function(self) -> None:
        code = "def helper(x):\n    return x\n\ndef solve(n):\n    return helper(n)\n"
        asserts = ["assert solve(1) == 1", "assert solve(2) == 2"]
        assert _infer_mbpp_target(code, asserts) == "solve"

    def test_prefers_the_most_referenced_when_ambiguous(self) -> None:
        code = "def a(x):\n    return x\n\ndef b(x):\n    return x\n"
        asserts = ["assert b(1) == 1", "assert b(2) == 2", "assert a(3) == 3"]
        assert _infer_mbpp_target(code, asserts) == "b"

    def test_falls_back_to_last_top_level_definition(self) -> None:
        code = "def helper(x):\n    return x\n\ndef target(x):\n    return x\n"
        assert _infer_mbpp_target(code, ["assert aliased(1) == 1"]) == "target"

    def test_returns_none_when_nothing_is_defined(self) -> None:
        assert _infer_mbpp_target("x = 1\n", ["assert x == 1"]) is None

    def test_wrapped_asserts_form_a_parseable_test_module(self) -> None:
        rendered = _mbpp_tests("solve", ["assert solve(1) == 1", "assert solve(2) == 4"], "")
        assert rendered is not None
        ast.parse(rendered)
        assert "def test_solve():" in rendered
        assert "    assert solve(1) == 1" in rendered

    def test_setup_code_is_placed_at_module_level(self) -> None:
        rendered = _mbpp_tests("solve", ["assert solve(1) == 1"], "import math")
        assert rendered is not None
        ast.parse(rendered)
        assert rendered.index("import math") < rendered.index("def test_solve")

    def test_no_asserts_yields_no_tests(self) -> None:
        assert _mbpp_tests("solve", [], "") is None


class TestHumanEvalNormalisation:
    def test_check_harness_becomes_a_pytest_function(self) -> None:
        rendered = _humaneval_tests(
            "add", "def check(candidate):\n    assert candidate(1, 2) == 3\n"
        )
        ast.parse(rendered)
        assert "def test_add():" in rendered
        assert "check(add)" in rendered


class TestCheckModule:
    def test_module_is_parseable_and_self_contained(self) -> None:
        module = build_check_module(example())
        ast.parse(module)
        assert "def add" in module
        assert "def test_add" in module
        assert "import" not in module

    def test_falls_back_to_a_definedness_test(self) -> None:
        module = build_check_module(example(reference_tests=None))
        ast.parse(module)
        assert "callable(add)" in module


class TestRoundTrips:
    def test_parquet_preserves_every_field(self, tmp_path) -> None:
        original = [
            example(),
            example(id="real/two", docstring="Doc.", imports=["re", "os"], difficulty="train"),
        ]
        path = tmp_path / "split.parquet"
        assert write_parquet(path, original) == 2

        restored = read_parquet(path)
        assert [e.to_dict() for e in restored] == [e.to_dict() for e in original]

    def test_parquet_preserves_nulls(self, tmp_path) -> None:
        path = tmp_path / "split.parquet"
        write_parquet(path, [example(reference_tests=None, docstring=None, difficulty=None)])
        restored = read_parquet(path)[0]
        assert restored.reference_tests is None
        assert restored.docstring is None
        assert restored.difficulty is None

    def test_parquet_round_trip_revalidates(self, tmp_path) -> None:
        """Reading a cache reconstructs real objects, so corruption surfaces."""
        path = tmp_path / "split.parquet"
        write_parquet(path, [example()])
        assert isinstance(read_parquet(path)[0], TestGenExample)
