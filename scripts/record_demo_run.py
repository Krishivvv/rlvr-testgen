"""Save one real run of the web pipeline, for the page's "Show recorded run" button.

Needs the model server and the sandbox, exactly as a live run does. The file holds what
the run produced, unedited, so a demo can still show a run if the laptop has a bad day.

    uv run python scripts/record_demo_run.py demo/shop.py shipping_band
"""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rlvr_testgen.serving.evidence import RECORDED_RUN
from rlvr_testgen.serving.jobs import Job, Step
from rlvr_testgen.serving.pipeline import STEPS, DemoSettings, run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("function")
    parser.add_argument("--policy", default=None, help="a web_policies key")
    args = parser.parse_args()

    settings = DemoSettings.load()
    source = args.path.read_text(encoding="utf-8")
    job = Job(id="recorded", kind="generate", steps={name: Step(name) for name in STEPS})
    result: dict[str, Any] = run(
        source,
        args.function,
        settings=settings.for_policy(args.policy or settings.default_policy),
        progress=job.progress,
    )
    commit = subprocess.run(
        ["git", "describe", "--always", "--dirty", "--abbrev=7"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    RECORDED_RUN.parent.mkdir(parents=True, exist_ok=True)
    RECORDED_RUN.write_text(
        json.dumps(
            {
                "recorded_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "commit": commit or None,
                "source": result["function_code"],
                "result": result,
                "steps": job.to_dict()["steps"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Saved {RECORDED_RUN}: reward {result['reward']['reward']:.3f}")


if __name__ == "__main__":
    main()
