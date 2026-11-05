"""One background job at a time, with its real progress.

Generation and the sandbox are exclusive: the model server has one slot, and
scoring must not be disturbed. A second start is refused, never queued. Jobs
cannot be cancelled from the UI, so a scoring run is never interrupted.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from rlvr_testgen.serving.pipeline import PipelineError

MAX_KEPT = 20


class BusyError(RuntimeError):
    """Another job is running."""


@dataclass(slots=True)
class Step:
    name: str
    state: str = "pending"
    detail: str | None = None
    started: float | None = None
    finished: float | None = None

    def to_dict(self, now: float) -> dict[str, Any]:
        end = self.finished if self.finished is not None else now
        return {
            "name": self.name,
            "state": self.state,
            "detail": self.detail,
            "elapsed_s": None if self.started is None else end - self.started,
        }


@dataclass(slots=True)
class Job:
    id: str
    kind: str
    steps: dict[str, Step]
    status: str = "running"
    result: Any = None
    error: str | None = None
    created: float = field(default_factory=time.monotonic)
    finished: float | None = None

    def progress(self, step: str, state: str, detail: str | None) -> None:
        now = time.monotonic()
        current = self.steps[step]
        if state == "running" and current.started is None:
            current.started = now
        if state in {"completed", "failed", "skipped"}:
            current.finished = now
            if current.started is None and state != "skipped":
                current.started = now
        current.state = state
        current.detail = detail

    def to_dict(self) -> dict[str, Any]:
        now = time.monotonic()
        end = self.finished if self.finished is not None else now
        return {
            "id": self.id,
            "kind": self.kind,
            "status": self.status,
            "elapsed_s": end - self.created,
            "steps": [step.to_dict(now) for step in self.steps.values()],
            "result": self.result,
            "error": self.error,
        }


class JobManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, Job] = {}
        self._active: str | None = None

    @property
    def active(self) -> Job | None:
        with self._lock:
            return self._jobs.get(self._active) if self._active else None

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def start(
        self,
        kind: str,
        steps: Sequence[str],
        work: Callable[[Callable[[str, str, str | None], None]], Any],
    ) -> Job:
        job = Job(id=uuid.uuid4().hex, kind=kind, steps={name: Step(name) for name in steps})
        with self._lock:
            if self._active is not None:
                raise BusyError(self._active)
            self._active = job.id
            self._jobs[job.id] = job
            while len(self._jobs) > MAX_KEPT:
                oldest = next(iter(self._jobs))
                if oldest == job.id:
                    break
                del self._jobs[oldest]
        threading.Thread(target=self._run, args=(job, work), daemon=True).start()
        return job

    def _run(self, job: Job, work: Callable[[Callable[[str, str, str | None], None]], Any]) -> None:
        try:
            job.result = work(job.progress)
            job.status = "completed"
        except PipelineError as exc:
            job.progress(exc.step, "failed", str(exc))
            job.error = str(exc)
            job.status = "failed"
        except Exception as exc:  # shown to the user; the server keeps running
            job.error = f"{type(exc).__name__}: {exc}"
            job.status = "failed"
            for step in job.steps.values():
                if step.state == "running":
                    job.progress(step.name, "failed", job.error)
        finally:
            job.finished = time.monotonic()
            with self._lock:
                self._active = None
