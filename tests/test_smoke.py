"""Scaffold validation.

Not a placeholder: pytest exits with code 5 when it collects zero tests, which
would make `make test` fail on an empty project. These tests also verify that
the src/ layout is genuinely installed - an import-resolution bug this project
cannot afford, since the reward signal depends on running pytest in subprocesses
where the working directory is not the repository root.
"""

import importlib
from pathlib import Path

import pytest

SUBPACKAGES = ["sandbox", "data", "metrics", "rewards", "models"]


def test_package_imports() -> None:
    import rlvr_testgen

    assert rlvr_testgen.__version__


def test_py_typed_marker_is_packaged() -> None:
    """mypy only honours inline types for packages shipping this marker."""
    import rlvr_testgen

    assert rlvr_testgen.__file__ is not None
    package_dir = Path(rlvr_testgen.__file__).parent
    assert (package_dir / "py.typed").is_file()


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackage_imports(name: str) -> None:
    module = importlib.import_module(f"rlvr_testgen.{name}")
    assert module.__doc__, f"{name} should document its purpose"
