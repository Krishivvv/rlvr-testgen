"""The local demo server (SRS M17): the web UI's API, and the built UI itself.

    uv run uvicorn rlvr_testgen.serving.app:app --host 127.0.0.1 --port 8000

A presentation layer only. It never executes pasted or model-written code: that
happens solely in the sandbox, through the same pipeline as the command line.
Bound to localhost, with no accounts and no outside services.
"""

from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
from starlette.middleware.trustedhost import TrustedHostMiddleware

from rlvr_testgen.sandbox.factory import backend_available, default_backend, make_executor
from rlvr_testgen.serving import coverage_gap, evidence, pipeline
from rlvr_testgen.serving.jobs import BusyError, JobManager

MAX_SOURCE_CHARS = 20_000
STATUS_CACHE_S = 3.0
FRONTEND = pipeline.REPO_ROOT / "frontend" / "dist"

app = FastAPI(title="RLVR-TestGen", docs_url=None, redoc_url=None)
# Reject requests addressed to any other host name (DNS rebinding). Cross-site
# forms cannot reach the API either: it only accepts JSON, which needs a CORS
# preflight, and no cross-origin access is granted.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])

logger = logging.getLogger(__name__)
jobs = JobManager()
_status_cache: tuple[float, dict[str, Any]] | None = None
_known_adapters: list[str] = []


class RunRequest(BaseModel):
    source: str = Field(min_length=1, max_length=MAX_SOURCE_CHARS)
    function_name: str = Field(min_length=1, max_length=200)
    policy: str | None = Field(default=None, max_length=40)
    sample: int = Field(default=0, ge=0, le=999)

    @field_validator("function_name")
    @classmethod
    def is_identifier(cls, value: str) -> str:
        if not value.isidentifier():
            msg = "must be a Python function name"
            raise ValueError(msg)
        return value


def _model_server(url: str) -> dict[str, Any]:
    info: dict[str, Any] = {"available": False, "url": url, "file": None, "adapters": []}
    try:
        with urllib.request.urlopen(f"{url}/health", timeout=1.0) as response:
            info["available"] = json.loads(response.read()).get("status") == "ok"
        with urllib.request.urlopen(f"{url}/v1/models", timeout=1.0) as response:
            models = json.loads(response.read()).get("data") or []
            if models:
                info["file"] = Path(str(models[0].get("id", ""))).name or None
    except (OSError, ValueError, urllib.error.URLError):
        return info
    info["adapters"] = _adapters(url)
    return info


def _adapters(url: str) -> list[str]:
    """What the server holds. A slow reply keeps the last answer: a busy laptop must not
    make policies vanish from the page mid-demo. The run itself checks again."""
    global _known_adapters
    try:
        _known_adapters = [row["name"] for row in pipeline.loaded_adapters(url, timeout=2.0)]
    except (KeyError, OSError, ValueError, urllib.error.URLError) as exc:
        logger.warning("could not list adapters: %s", exc)
    return _known_adapters


@app.get("/api/status")
def status() -> dict[str, Any]:
    """What is available right now. Cached briefly; polled by the header."""
    global _status_cache
    now = time.monotonic()
    if _status_cache is None or now - _status_cache[0] > STATUS_CACHE_S:
        settings = pipeline.DemoSettings.load()
        server = _model_server(settings.server_url)
        _status_cache = (
            now,
            {
                "sandbox": {"available": backend_available(), "backend": default_backend()},
                "model_server": server,
                "model": {
                    "label": settings.model_label,
                    "build": settings.model_build,
                    "short": settings.model_short,
                },
                "default_policy": settings.default_policy,
                "policies": [
                    {
                        "id": key,
                        "label": entry.label,
                        "name": entry.name,
                        "state": entry.state,
                        "detail": entry.detail,
                        "trained": bool(entry.adapters),
                    }
                    for key, entry in settings.policies.items()
                    if set(entry.adapters) <= set(server["adapters"])
                ],
            },
        )
    active = jobs.active
    return {**_status_cache[1], "active_job": active.id if active else None}


def _start(kind: str, steps: tuple[str, ...], work: Any) -> JSONResponse:
    try:
        job = jobs.start(kind, steps, work)
    except BusyError as exc:
        raise HTTPException(409, f"A run is already in progress ({exc}).") from exc
    return JSONResponse(job.to_dict(), status_code=202)


@app.post("/api/runs", status_code=202)
def start_run(request: RunRequest) -> JSONResponse:
    """Generate tests for a function and score them in the sandbox."""
    settings = pipeline.DemoSettings.load()
    key = request.policy or settings.default_policy
    if key not in settings.policies:
        raise HTTPException(422, f"Unknown policy: {key}")
    settings = settings.for_policy(key, sample=request.sample)

    def work(progress: pipeline.ProgressFn) -> dict[str, Any]:
        return pipeline.run(
            request.source, request.function_name, settings=settings, progress=progress
        )

    return _start("generate", pipeline.STEPS, work)


@app.post("/api/coverage-gap/run", status_code=202)
def start_coverage_gap() -> JSONResponse:
    """Measure the two hand-written suites live in the sandbox. No model involved."""

    def work(progress: pipeline.ProgressFn) -> dict[str, Any]:
        if not backend_available():
            raise pipeline.PipelineError(
                "thorough", "Docker is not reachable. Start Docker Desktop first."
            )
        executor = make_executor()
        try:
            return coverage_gap.run_live(executor, progress)
        finally:
            executor.close()

    return _start("coverage_gap", ("thorough", "hollow"), work)


@app.get("/api/runs/{job_id}")
def get_run(job_id: str) -> dict[str, Any]:
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "No such run.")
    return job.to_dict()


def _stored(value: Any, name: str) -> Any:
    if value is None:
        raise HTTPException(404, f"The stored {name} is unavailable.")
    return value


@app.get("/api/evidence/comparison")
def evidence_comparison() -> Any:
    return _stored(evidence.comparison(), "training comparison")


@app.get("/api/evidence/coverage-gap")
def evidence_coverage_gap() -> Any:
    return _stored(evidence.coverage_gap(), "coverage experiment")


@app.get("/api/evidence/audit")
def evidence_audit() -> Any:
    return _stored(evidence.audit(), "run audit")


@app.get("/api/evidence/ledger")
def evidence_ledger() -> dict[str, str]:
    return {"markdown": _stored(evidence.ledger(), "run ledger")}


@app.get("/api/evidence/recorded-run")
def evidence_recorded_run() -> Any:
    return _stored(evidence.recorded_run(), "recorded run")


@app.get("/api/evidence/runs")
def evidence_runs() -> list[dict[str, Any]]:
    return evidence.list_runs()


@app.get("/api/evidence/runs/{run_id}")
def evidence_run(run_id: str) -> Any:
    return _stored(evidence.run_detail(run_id), "run")


@app.get("/api/{rest:path}")
def unknown_api(rest: str) -> None:
    raise HTTPException(404, f"Unknown endpoint: {rest}")


if (FRONTEND / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=FRONTEND / "assets"), name="assets")


@app.get("/{rest:path}", include_in_schema=False)
def frontend(rest: str) -> FileResponse:
    """The single-page UI. Build it with ``npm run build`` in ``frontend/``."""
    index = FRONTEND / "index.html"
    if not index.is_file():
        raise HTTPException(
            503, "The UI is not built. Run: cd frontend; npm install; npm run build"
        )
    candidate = (FRONTEND / rest).resolve()
    if rest and candidate.is_file() and candidate.is_relative_to(FRONTEND.resolve()):
        return FileResponse(candidate)
    return FileResponse(index)
