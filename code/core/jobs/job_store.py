"""Shared async job store for MCP and Engine."""

from __future__ import annotations

import os
import signal
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple


JobRecord = Dict[str, Any]


@dataclass
class JobTicket:
    """Lightweight ticket for clients polling job status."""

    job_id: str
    status: str
    tool: str
    submitted_at: float
    note: str

    def as_dict(self) -> Dict[str, Any]:
        return {
            "job_id": self.job_id,
            "status": self.status,
            "tool": self.tool,
            "submitted_at": self.submitted_at,
            "note": self.note,
        }


class JobStore:
    """Thread-safe background job registry with TTL cleanup."""

    _instance: Optional["JobStore"] = None
    _instance_lock = threading.Lock()

    def __init__(
        self,
        max_workers: Optional[int] = None,
        ttl_seconds: Optional[int] = None,
        max_entries: Optional[int] = None,
        cleanup_interval_seconds: Optional[float] = None,
    ) -> None:
        self._executor = ThreadPoolExecutor(
            max_workers=int(max_workers or os.environ.get("AISP_MCP_JOB_WORKERS", "4") or "4")
        )
        self._store: Dict[str, JobRecord] = {}
        self._lock = threading.Lock()
        self._worker_context = threading.local()
        self._futures: Dict[str, Future[Any]] = {}
        self._active_owners: Dict[str, Callable[[signal.Signals], None]] = {}
        self._shutdown_signal: Optional[signal.Signals] = None
        self._shutdown_reason: Optional[str] = None
        self._shutdown_started = threading.Event()
        self._ttl_seconds = int(ttl_seconds or os.environ.get("AISP_MCP_JOB_TTL_SECONDS", "3600") or "3600")
        self._max_entries = int(max_entries or os.environ.get("AISP_MCP_JOB_MAX_ENTRIES", "1000") or "1000")
        self._cleanup_interval_seconds = float(
            cleanup_interval_seconds or os.environ.get("AISP_MCP_JOB_CLEANUP_INTERVAL_SECONDS", "30") or "30"
        )
        self._last_cleanup_ts = 0.0

    @classmethod
    def get(cls) -> "JobStore":
        """Return the singleton job store."""
        if cls._instance is None:
            with cls._instance_lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def cleanup(self, now: Optional[float] = None) -> None:
        """Evict old/completed jobs to keep the store bounded."""
        now = time.time() if now is None else now
        if now - self._last_cleanup_ts < self._cleanup_interval_seconds:
            return
        with self._lock:
            if now - self._last_cleanup_ts < self._cleanup_interval_seconds:
                return
            self._last_cleanup_ts = now

            expired: List[str] = []
            for job_id, record in list(self._store.items()):
                status = record.get("status")
                if status in {"running", "queued"}:
                    continue
                ts = record.get("finished_at") or record.get("submitted_at") or 0.0
                try:
                    age = now - float(ts)
                except (TypeError, ValueError):
                    age = 0.0
                if age > self._ttl_seconds:
                    expired.append(job_id)
            for job_id in expired:
                self._store.pop(job_id, None)

            if len(self._store) <= self._max_entries:
                return
            completed: List[Tuple[float, str]] = []
            for job_id, record in self._store.items():
                status = record.get("status")
                if status in {"running", "queued"}:
                    continue
                ts = record.get("finished_at") or record.get("submitted_at") or 0.0
                try:
                    completed.append((float(ts), job_id))
                except (TypeError, ValueError):
                    completed.append((0.0, job_id))
            completed.sort(key=lambda item: item[0])
            while len(self._store) > self._max_entries and completed:
                _, job_id = completed.pop(0)
                self._store.pop(job_id, None)

    def queue_job(
        self,
        tool_name: str,
        runner: Callable[[], Any],
        *,
        arguments: Optional[Dict[str, Any]] = None,
        run_metadata: Optional[Dict[str, Any]] = None,
        job_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run a task in the background and return a polling ticket."""
        self.cleanup()
        job_id = job_id or f"{tool_name}-{uuid.uuid4().hex[:10]}"
        submitted_at = time.time()
        record: JobRecord = {
            "job_id": job_id,
            "tool": tool_name,
            "status": "queued",
            "submitted_at": submitted_at,
            "arguments": arguments or {},
        }
        if run_metadata:
            for key, value in run_metadata.items():
                record[key] = str(value) if isinstance(value, Path) else value

        def _runner():
            started_at = time.time()
            with self._lock:
                if self._shutdown_signal is not None:
                    reason = self._shutdown_reason or "Job owner is shutting down."
                    record.update(
                        {
                            "status": "error",
                            "result": {"error": reason, "success": False},
                            "finished_at": started_at,
                            "duration_ms": int((started_at - submitted_at) * 1000),
                            "note": "Job did not start because its owner was shutting down.",
                        }
                    )
                    return
                record.update(
                    {
                        "status": "running",
                        "started_at": started_at,
                    }
                )
                self._worker_context.job_id = job_id
            try:
                result = runner()
                result_is_error = (
                    isinstance(result, dict)
                    and (bool(result.get("error")) or result.get("success") is False)
                )
                status = "error" if result_is_error else "completed"
                error = None
            except BaseException as exc:  # pragma: no cover - defensive
                status = "error"
                error = {"error": str(exc)}
                result = None
            finished_at = time.time()
            with self._lock:
                cancellation = record.get("cancellation")
                if isinstance(cancellation, dict) and cancellation.get("source") == "owner_shutdown":
                    status = "error"
                    if isinstance(result, dict):
                        result = dict(result)
                        result.setdefault("error", self._shutdown_reason or "Job owner stopped.")
                        result["success"] = False
                    elif result is not None:
                        result = {
                            "error": self._shutdown_reason or "Job owner stopped.",
                            "partial_result": result,
                            "success": False,
                        }
                record.update(
                    {
                        "status": status,
                        "result": result if result is not None else error,
                        "finished_at": finished_at,
                        "duration_ms": int((finished_at - submitted_at) * 1000),
                    }
                )
                self._active_owners.pop(job_id, None)
                self._worker_context.job_id = None

        with self._lock:
            if self._shutdown_signal is not None:
                raise RuntimeError(self._shutdown_reason or "Job owner is shutting down.")
            if len(self._store) >= self._max_entries:
                raise RuntimeError(
                    f"Job queue is full ({len(self._store)} >= {self._max_entries}). "
                    "Poll existing jobs or increase AISP_MCP_JOB_MAX_ENTRIES."
                )
            if job_id in self._store:
                raise RuntimeError(f"Job id already exists: {job_id}")
            self._store[job_id] = record
            try:
                future = self._executor.submit(_runner)
            except Exception:
                self._store.pop(job_id, None)
                raise
            self._futures[job_id] = future

        def forget_future(completed: Future[Any]) -> None:
            with self._lock:
                if self._futures.get(job_id) is completed:
                    self._futures.pop(job_id, None)

        future.add_done_callback(forget_future)
        ticket = JobTicket(
            job_id=job_id,
            status="queued",
            tool=tool_name,
            submitted_at=submitted_at,
            note="Poll job status to track completion.",
        ).as_dict()
        if run_metadata:
            for key, value in run_metadata.items():
                ticket[key] = str(value) if isinstance(value, Path) else value
        return ticket

    def register_current_owner(
        self,
        cancel: Callable[[signal.Signals], None],
        **metadata: Any,
    ) -> None:
        """Register the cooperative process owned by the current background job."""
        job_id = getattr(self._worker_context, "job_id", None)
        if not job_id:
            return
        with self._lock:
            record = self._store.get(job_id)
            if record is None:
                return
            self._active_owners[job_id] = cancel
            record["owner_process"] = {
                **metadata,
                "cleanup_status": "running",
            }
            shutdown_signal = self._shutdown_signal
            if shutdown_signal is not None:
                record["cancellation"] = {
                    "source": "owner_shutdown",
                    "signal": shutdown_signal.name,
                    "requested_at": time.time(),
                    "cleanup_status": "waiting_for_owner_cleanup",
                }
                record["note"] = "Owner shutdown requested. Waiting for process cleanup."
        if shutdown_signal is not None:
            cancel(shutdown_signal)

    def update_current_owner(self, **fields: Any) -> None:
        """Publish owner state for the current background job."""
        job_id = getattr(self._worker_context, "job_id", None)
        if not job_id:
            return
        self.update_job(job_id, **fields)

    @property
    def shutdown_event(self) -> threading.Event:
        """Expose the shutdown notification for cancellable queue waits."""
        return self._shutdown_started

    def current_shutdown_request(self) -> Optional[Tuple[signal.Signals, str]]:
        """Return the active owner-shutdown request, if any."""
        with self._lock:
            if self._shutdown_signal is None:
                return None
            return (
                self._shutdown_signal,
                self._shutdown_reason or "Job owner is shutting down.",
            )

    def wait_for_completion(self) -> None:
        """Wait for submitted jobs without requesting cancellation."""
        while True:
            with self._lock:
                futures = [future for future in self._futures.values() if not future.done()]
            if not futures:
                return
            wait(futures)

    def update_current_owner_process(self, **fields: Any) -> None:
        """Publish process details after the current owner starts."""
        job_id = getattr(self._worker_context, "job_id", None)
        if not job_id:
            return
        with self._lock:
            record = self._store.get(job_id)
            if record is None:
                return
            owner = record.get("owner_process")
            if isinstance(owner, dict):
                owner.update(fields)

    def publish_current_owner_state(self, state: str, details: Dict[str, Any]) -> None:
        """Map cooperative process state onto the current background job."""
        if state == "starting":
            owner = dict(details)
            cancel = owner.pop("cancel")
            self.register_current_owner(cancel, **owner)
            return
        if state == "started":
            owner = dict(details)
            owner.pop("cancel", None)
            self.update_current_owner_process(**owner)
            return
        if state == "deadline_reached":
            self.update_current_owner(
                deadline={
                    **details,
                    "reached": True,
                    "cleanup_status": "waiting_for_owner_cleanup",
                },
                note="MCP deadline reached. Waiting for owned process cleanup.",
            )
            return
        if state == "cleanup_completed":
            self.complete_current_owner(**details)

    def complete_current_owner(self, **metadata: Any) -> None:
        """Record cleanup completion and forget the current owner's cancel handle."""
        job_id = getattr(self._worker_context, "job_id", None)
        if not job_id:
            return
        cleanup_status = "not_started" if metadata.get("launch_skipped") else "completed"
        with self._lock:
            self._active_owners.pop(job_id, None)
            record = self._store.get(job_id)
            if record is None:
                return
            owner = record.get("owner_process")
            if isinstance(owner, dict):
                owner.update(metadata)
                owner["cleanup_status"] = cleanup_status
            deadline = record.get("deadline")
            if isinstance(deadline, dict) and deadline.get("reached") is True:
                deadline["cleanup_status"] = cleanup_status
            cancellation = record.get("cancellation")
            if isinstance(cancellation, dict):
                cancellation["cleanup_status"] = cleanup_status

    def wait_for_owner_cleanup(
        self,
        signum: signal.Signals,
        *,
        reason: str,
    ) -> None:
        """Cancel owned processes cooperatively and wait for current jobs to settle."""
        requested_at = time.time()
        with self._lock:
            self._shutdown_signal = signum
            self._shutdown_reason = reason
            self._shutdown_started.set()
            futures = list(self._futures.items())
            owners = list(self._active_owners.items())
            for job_id, _cancel in owners:
                record = self._store.get(job_id)
                if record is not None:
                    record["cancellation"] = {
                        "source": "owner_shutdown",
                        "signal": signum.name,
                        "requested_at": requested_at,
                        "cleanup_status": "waiting_for_owner_cleanup",
                    }
                    record["note"] = "Owner shutdown requested. Waiting for process cleanup."

        running_futures = []
        for job_id, future in futures:
            if not future.cancel():
                running_futures.append(future)
                continue
            finished_at = time.time()
            with self._lock:
                record = self._store.get(job_id)
                if record is not None:
                    record.update(
                        {
                            "status": "error",
                            "result": {"error": reason, "success": False},
                            "finished_at": finished_at,
                            "duration_ms": int(
                                (finished_at - float(record.get("submitted_at") or finished_at))
                                * 1000
                            ),
                            "note": "Queued job was cancelled before it started.",
                            "cancellation": {
                                "source": "owner_shutdown",
                                "signal": signum.name,
                                "requested_at": requested_at,
                                "cleanup_status": "not_started",
                            },
                        }
                    )

        for job_id, cancel in owners:
            try:
                cancel(signum)
            except Exception as exc:
                with self._lock:
                    record = self._store.get(job_id)
                    if record is not None:
                        cancellation = record.get("cancellation")
                        if isinstance(cancellation, dict):
                            cancellation["cleanup_status"] = "request_failed"
                            cancellation["error"] = f"{type(exc).__name__}: {exc}"

        wait(running_futures)
        with self._lock:
            self._shutdown_signal = None
            self._shutdown_reason = None
            self._shutdown_started.clear()

    def update_job(self, job_id: str, **fields: Any) -> None:
        """Update an existing job record in-place."""
        with self._lock:
            record = self._store.get(job_id)
            if not record:
                return
            record.update(fields)

    def get_status(self, job_id: str) -> Optional[JobRecord]:
        """Return the stored job record, if present."""
        with self._lock:
            record = self._store.get(job_id)
            return dict(record) if record else None

    def list_jobs(self, tool: Optional[str] = None) -> List[JobRecord]:
        """List all jobs, optionally filtered by tool name."""
        with self._lock:
            records = list(self._store.values())
        if tool:
            records = [record for record in records if record.get("tool") == tool]
        return [dict(record) for record in records]
