"""Kaggle task: verify the process sandbox ON KAGGLE before any GPU run uses it.

Runs the sandbox attack tests and the metric / mutation / reward / audit /
integration suites with ``RLVR_SANDBOX_BACKEND=process`` and
``RLVR_REQUIRE_DOCKER=1`` (a missing backend is an error, never a skip), then
measures reward latency on this host. Needs no GPU.

Outputs (/kaggle/working): environment.json, pytest.xml, pytest.txt,
reward_latency_process.json.
"""

from __future__ import annotations

import sys

from common import OUT, REPO, log, save_environment, setup, sh

SUITES = [
    "tests/test_sandbox_process.py",
    "tests/test_metrics.py",
    "tests/test_mutation.py",
    "tests/test_reward.py",
    "tests/test_reward_adversarial.py",
    "tests/test_integration.py",
    "tests/test_eval_batch.py",
    "tests/test_structure.py",
    "tests/test_training.py",
]


def main() -> int:
    env = setup()
    env["RLVR_REQUIRE_DOCKER"] = "1"
    save_environment()
    with (OUT / "pytest.txt").open("w", encoding="utf-8") as sink:
        status = sh(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-rs",
                f"--junitxml={OUT / 'pytest.xml'}",
                *SUITES,
            ],
            check=False,
            cwd=REPO,
            env=env,
            stdout=sink,
            stderr=sink,
        )
    print((OUT / "pytest.txt").read_text(encoding="utf-8")[-4000:])
    log(f"pytest exit status {status}")
    sh(
        [
            sys.executable,
            "scripts/profile_reward.py",
            "--tasks",
            "60",
            "--warm",
            "10",
            "--json",
            str(OUT / "reward_latency_process.json"),
        ],
        check=False,
        cwd=REPO,
        env=env,
    )
    return status


if __name__ == "__main__":
    raise SystemExit(main())
