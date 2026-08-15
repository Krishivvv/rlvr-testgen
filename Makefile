# Canonical task interface for rlvr-testgen.
#
# Recipes are plain `uv run ...` invocations with no shell builtins, so they
# behave identically under cmd.exe (Windows dev) and sh (WSL2 / Docker / Kaggle).
# `clean` delegates to a Python script for the same reason - `rm -rf` is not
# portable and this project will move between Windows and Linux.

.PHONY: install lint format test clean

install:
	uv sync
	uv run pre-commit install

# Reports only, never mutates. `make format` is the one that rewrites files,
# so a failing lint in CI can never be masked by an autofix.
lint:
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy src

format:
	uv run ruff check --fix .
	uv run ruff format .

test:
	uv run pytest

clean:
	uv run python scripts/clean.py
