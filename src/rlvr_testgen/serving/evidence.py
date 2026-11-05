"""Read-only access to the stored experimental evidence.

Nothing here writes, and nothing is filled in: a missing file or field stays
missing, so the UI can say so. Works with Docker and the model server off.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from rlvr_testgen.metrics.mutation import Mutant
from rlvr_testgen.serving.pipeline import REPO_ROOT, mutant_changes

EVIDENCE = REPO_ROOT / "docs" / "evidence"
RUNS = EVIDENCE / "runs"
LEDGER = REPO_ROOT / "docs" / "RUN_LEDGER.md"
RECORDED_RUN = EVIDENCE / "webapp" / "recorded_run.json"
RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.+-]*$")


def _read_json(path: Path) -> Any | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def comparison() -> Any | None:
    return _read_json(EVIDENCE / "training_comparison.json")


def audit() -> Any | None:
    return _read_json(EVIDENCE / "run_audit.json")


def recorded_run() -> Any | None:
    return _read_json(RECORDED_RUN)


def ledger() -> str | None:
    try:
        return LEDGER.read_text(encoding="utf-8")
    except OSError:
        return None


def coverage_gap() -> dict[str, Any] | None:
    """The stored anchoring experiment, with each mutant's changed line added."""
    data = _read_json(EVIDENCE / "anchoring_catalogue_v1.json")
    if not isinstance(data, dict):
        return None
    mutants = [
        Mutant(id=m["id"], operator=m["operator"], line=m.get("line"), source=m["source"])
        for m in data.get("mutants", [])
    ]
    return {**data, "mutants": mutant_changes(data["function"], mutants)}


def _config_of(run_id: str, table: dict[str, list[str]]) -> str | None:
    for config, ids in table.items():
        if run_id in ids:
            return config
    return None


def list_runs() -> list[dict[str, Any]]:
    """Every stored run, with the configuration it was reported under, if any."""
    if not RUNS.is_dir():
        return []
    stored = comparison() or {}
    reported = stored.get("runs") or {}
    checked = {row.get("run"): row for row in audit() or []}
    rows = []
    for directory in sorted(RUNS.iterdir()):
        summary = _read_json(directory / "summary.json")
        if not isinstance(summary, dict):
            continue
        check = checked.get(directory.name) or {}
        rows.append(
            {
                "run_id": directory.name,
                "baseline": summary.get("baseline"),
                "reported_as": _config_of(directory.name, reported),
                "records": check.get("records"),
                "audit_passed": check.get("passed"),
                "splits": sorted((summary.get("splits") or {}).keys()),
            }
        )
    return rows


def run_detail(run_id: str) -> dict[str, Any] | None:
    """A stored run's summary, manifest, incidence and recheck. ``None`` if unknown."""
    if not RUN_ID.fullmatch(run_id):
        return None
    directory = (RUNS / run_id).resolve()
    if directory.parent != RUNS.resolve() or not directory.is_dir():
        return None
    checked = {row.get("run"): row for row in audit() or []}
    return {
        "run_id": run_id,
        "summary": _read_json(directory / "summary.json"),
        "manifest": _read_json(directory / "manifest.json"),
        "incidence": _read_json(directory / "hacking_incidence.json"),
        "audit": checked.get(run_id),
    }
