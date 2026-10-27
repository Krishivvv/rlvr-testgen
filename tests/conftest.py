"""Shared pytest configuration.

When ``RLVR_REQUIRE_DOCKER=1`` (set in CI), a missing Docker daemon is an
ERROR, not a skip: a green run must never hide the fact that the sandbox,
metric and reward tests did not execute.
"""

import os

import pytest

from rlvr_testgen.sandbox.factory import backend_available


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if os.environ.get("RLVR_REQUIRE_DOCKER") != "1":
        return
    if any(item.get_closest_marker("docker") for item in items) and not backend_available():
        raise pytest.UsageError(
            "RLVR_REQUIRE_DOCKER=1 but the configured sandbox backend is unavailable: "
            "the Docker-backed tests would be skipped, which CI must not report as passing."
        )
