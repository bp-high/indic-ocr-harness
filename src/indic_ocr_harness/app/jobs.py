"""Jobs for the app: a queue run by one worker thread, one engine in memory at a time, jobs kept on disk.

The models are CPU and memory bound, and Patram alone needs most of a 16 GB machine, so jobs run one after
another, and switching to another engine spec closes the loaded one first.

On disk (``<data dir>/app/jobs/<id>/``): ``job.json`` (status), ``input.<ext>`` (the upload), ``result.json`` (the
page record). Jobs that were queued or running when the app stopped are marked ``failed`` ("interrupted") at the
next start.
"""

from __future__ import annotations

import json
import logging
import queue
import shutil
import threading
import time
import traceback
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..engines import EngineSpec
from ..errors import HarnessError, ReadCancelled

log = logging.getLogger(__name__)

QUEUED, RUNNING, DONE, FAILED, CANCELLED = "queued", "running", "done", "failed", "cancelled"
FINISHED = (DONE, FAILED, CANCELLED)
SCRIPTS = (None, "beng", "guru", "gujr", "orya")


@dataclass
class Job:
    id: str
    spec: dict[str, Any]
    filename: str
    input: str
    script: str | None = None
    status: str = QUEUED
    created: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None
    stage: str = ""
    message: str = ""
    tokens: int | None = None
    error: str | None = None
    summary: dict[str, Any] = field(default_factory=dict)

    def public(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("input")
        d["elapsed"] = round((self.finished or time.time()) - self.started, 1) if self.started else None
        return d


EngineFactory = Callable[[EngineSpec, Callable[[dict[str, Any]], None]], Any]
"""Builds an engine (an ``OCR``-like object with ``read``, ``cancel``, ``close``) for a spec and an event callback."""


class JobManager:
    """Queue, run and keep jobs.

    Args:
        root: directory for the job folders.
        engine_factory: builds an engine for a spec (the app passes one that creates ``OCR`` objects).
        max_queued: queued jobs beyond this are refused.
        keep: finished jobs beyond the newest ``keep`` are deleted.
    """

    def __init__(self, root: Path, engine_factory: EngineFactory, max_queued: int = 20, keep: int = 200) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.factory = engine_factory
        self.max_queued, self.keep = max_queued, keep
        self.jobs: dict[str, Job] = {}
        self._q: queue.Queue[str | None] = queue.Queue()
        self._lock = threading.RLock()
        self._engine: Any = None
        self._engine_spec: EngineSpec | None = None
        self._current: str | None = None
        self._load_existing()
        self._thread = threading.Thread(target=self._run, name="ocr-jobs", daemon=True)
        self._thread.start()

    # -- persistence ------------------------------------------------------------------------------------------ #
    def _dir(self, job_id: str) -> Path:
        return self.root / job_id

    def _save(self, job: Job) -> None:
        d = self._dir(job.id)
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / "job.json.tmp"
        tmp.write_text(json.dumps(asdict(job), ensure_ascii=False), encoding="utf-8")
        tmp.replace(d / "job.json")

    def _load_existing(self) -> None:
        for p in sorted(self.root.glob("*/job.json")):
            try:
                job = Job(**json.loads(p.read_text(encoding="utf-8")))
            except (OSError, ValueError, TypeError):
                log.warning("skipping unreadable job %s", p.parent.name)
                continue
            if job.status not in FINISHED:
                job.status, job.error, job.finished = (
                    FAILED,
                    "interrupted: the app stopped before this job finished",
                    time.time(),
                )
                self._save(job)
            self.jobs[job.id] = job

    # -- API -------------------------------------------------------------------------------------------------- #
    def submit(self, spec: EngineSpec, data: bytes, filename: str, suffix: str, script: str | None = None) -> Job:
        if script not in SCRIPTS:
            raise ValueError(f"script must be one of {[s for s in SCRIPTS if s]} or empty")
        with self._lock:
            if sum(j.status == QUEUED for j in self.jobs.values()) >= self.max_queued:
                raise OverflowError(f"{self.max_queued} jobs are already waiting; try again later")
            job_id = uuid.uuid4().hex[:12]
            d = self._dir(job_id)
            d.mkdir(parents=True)
            path = d / f"input{suffix}"
            path.write_bytes(data)
            job = Job(id=job_id, spec=spec.to_dict(), filename=filename, input=path.name, script=script)
            self.jobs[job_id] = job
            self._save(job)
            self._prune()
        self._q.put(job_id)
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self.jobs.get(job_id)

    def list(self, limit: int = 50) -> list[Job]:
        with self._lock:
            return sorted(self.jobs.values(), key=lambda j: j.created, reverse=True)[:limit]

    def input_path(self, job: Job) -> Path:
        return self._dir(job.id) / job.input

    def result(self, job: Job) -> dict[str, Any] | None:
        p = self._dir(job.id) / "result.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def cancel(self, job_id: str) -> Job | None:
        with self._lock:
            job = self.jobs.get(job_id)
            if job is None:
                return None
            if job.status == QUEUED:
                job.status, job.finished = CANCELLED, time.time()
                self._save(job)
            elif job.status == RUNNING and self._engine is not None:
                job.message = "cancelling"
                self._engine.cancel()
            return job

    def delete(self, job_id: str) -> bool:
        with self._lock:
            job = self.jobs.get(job_id)
            if job is None:
                return False
            if job.status == RUNNING:
                raise RuntimeError("cancel the job before deleting it")
            if job.status == QUEUED:
                job.status = CANCELLED
            del self.jobs[job_id]
            shutil.rmtree(self._dir(job_id), ignore_errors=True)
            return True

    def unload(self) -> bool:
        """Close the loaded engine (frees its memory) unless a job is running."""
        with self._lock:
            if self._current is not None:
                return False
            self._close_engine()
            return True

    def state(self) -> dict[str, Any]:
        with self._lock:
            return self._state()

    def _state(self) -> dict[str, Any]:
        return {
            "loaded": self._engine_spec.to_dict() if self._engine_spec else None,
            "running": self._current,
            "queued": sum(j.status == QUEUED for j in self.jobs.values()),
        }

    def shutdown(self, timeout: float = 10.0) -> None:
        self._q.put(None)
        with self._lock:
            if self._engine is not None:
                self._engine.cancel()
        self._thread.join(timeout)
        self._close_engine()

    # -- the worker thread ------------------------------------------------------------------------------------ #
    def _close_engine(self) -> None:
        if self._engine is not None:
            try:
                self._engine.close()
            except Exception:
                log.exception("closing the engine failed")
        self._engine, self._engine_spec = None, None

    def _engine_for(self, spec: EngineSpec, on_event: Callable[[dict[str, Any]], None]) -> Any:
        if self._engine_spec != spec:
            self._close_engine()
            self._engine = self.factory(spec, on_event)
            self._engine_spec = spec
        else:
            self._engine.on_event = on_event
        return self._engine

    def _run(self) -> None:
        while True:
            job_id = self._q.get()
            if job_id is None:
                return
            with self._lock:
                job = self.jobs.get(job_id)
                if job is None or job.status != QUEUED:
                    continue
                job.status, job.started, job.stage, job.message = RUNNING, time.time(), "starting", ""
                self._current = job_id
                self._save(job)
            try:
                self._execute(job)
            finally:
                with self._lock:
                    self._current = None

    def _execute(self, job: Job) -> None:
        spec_d = {k: job.spec[k] for k in ("engine", "harness", "precision", "device")}

        def on_event(e: dict[str, Any]) -> None:
            job.stage = e.get("stage", job.stage)
            if "message" in e:
                job.message = str(e["message"])
            if "tokens" in e:
                job.tokens = int(e["tokens"])

        try:
            spec = EngineSpec(**spec_d)
            engine = self._engine_for(spec, on_event)
            page = engine.read(str(self.input_path(job)), script=job.script, name=job.filename)
            record = page.to_record()
            (self._dir(job.id) / "result.json").write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
            job.summary = {
                "chars": len(page.text),
                "blocks": len(page.blocks),
                "recognizer_seconds": round(page.recognizer_seconds, 1),
                "flags": sorted(page.flags) if page.flags else [],
                "page_read": {k: page.page_read.get(k) for k in ("accepted", "why", "mode") if k in page.page_read}
                if page.page_read
                else None,
            }
            job.status = DONE
        except ReadCancelled:
            job.status = CANCELLED
        except HarnessError as e:
            job.status, job.error = FAILED, str(e)
            self._close_engine()  # a failed engine (e.g. a dead worker) is rebuilt for the next job
        except MemoryError:
            job.status, job.error = FAILED, "out of memory"
            self._close_engine()
        except Exception as e:
            log.exception("job %s failed", job.id)
            job.status, job.error = FAILED, f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}"
            self._close_engine()
        finally:
            job.finished = time.time()
            job.stage = job.status
            self._save(job)

    def _prune(self) -> None:
        done = sorted((j for j in self.jobs.values() if j.status in FINISHED), key=lambda j: j.created, reverse=True)
        for j in done[self.keep :]:
            self.jobs.pop(j.id, None)
            shutil.rmtree(self._dir(j.id), ignore_errors=True)
