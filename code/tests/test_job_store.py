from __future__ import annotations

import signal
import threading
import time
from pathlib import Path

import pytest

from core.jobs.job_store import JobStore


def _wait_for_job(store: JobStore, job_id: str, timeout: float = 2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        record = store.get_status(job_id)
        if record and record.get("status") not in {"queued", "running"}:
            return record
        time.sleep(0.01)
    return store.get_status(job_id)


def test_job_store_queue_and_complete():
    store = JobStore(max_workers=1, ttl_seconds=60, max_entries=10, cleanup_interval_seconds=0)

    def runner():
        return {"ok": True}

    ticket = store.queue_job(
        "test",
        runner,
        run_metadata={"artifact": Path("artifacts/test.json")},
    )
    assert ticket["status"] == "queued"
    assert ticket["tool"] == "test"
    assert ticket["artifact"] == "artifacts/test.json"

    record = _wait_for_job(store, ticket["job_id"])
    assert record is not None
    assert record["status"] == "completed"
    assert record["result"] == {"ok": True}
    assert record["tool"] == "test"


def test_job_store_list_jobs_filter():
    store = JobStore(max_workers=1, ttl_seconds=60, max_entries=10, cleanup_interval_seconds=0)

    def runner():
        return "done"

    ticket_a = store.queue_job("tool_a", runner)
    ticket_b = store.queue_job("tool_b", runner)

    record_a = _wait_for_job(store, ticket_a["job_id"])
    record_b = _wait_for_job(store, ticket_b["job_id"])
    assert record_a is not None
    assert record_b is not None

    all_jobs = store.list_jobs()
    assert len(all_jobs) >= 2

    tool_a_jobs = store.list_jobs(tool="tool_a")
    assert tool_a_jobs
    assert all(job["tool"] == "tool_a" for job in tool_a_jobs)


def test_job_store_marks_error_status_when_runner_returns_error_payload():
    store = JobStore(max_workers=1, ttl_seconds=60, max_entries=10, cleanup_interval_seconds=0)

    def runner():
        return {"success": False, "error": "boom"}

    ticket = store.queue_job("tool_error", runner)
    record = _wait_for_job(store, ticket["job_id"])
    assert record is not None
    assert record["status"] == "error"
    assert isinstance(record.get("result"), dict)
    assert record["result"].get("error") == "boom"


def test_shutdown_cancels_owner_registered_after_shutdown_snapshot() -> None:
    store = JobStore(max_workers=1, ttl_seconds=60, max_entries=10, cleanup_interval_seconds=0)
    runner_started = threading.Event()
    allow_owner_registration = threading.Event()
    owner_cancelled = threading.Event()
    received_signals: list[signal.Signals] = []

    def runner():
        runner_started.set()
        allow_owner_registration.wait()

        def cancel(signum: signal.Signals) -> None:
            received_signals.append(signum)
            owner_cancelled.set()

        store.register_current_owner(cancel, process_id=123, process_group_id=123)
        owner_cancelled.wait()
        store.complete_current_owner(finished_at=time.time(), returncode=23)
        return {"returncode": 23}

    ticket = store.queue_job("late-owner", runner)
    runner_started.wait()
    cleanup = threading.Thread(
        target=store.wait_for_owner_cleanup,
        args=(signal.SIGTERM,),
        kwargs={"reason": "test owner stopped"},
    )
    cleanup.start()
    store._shutdown_started.wait()
    try:
        with pytest.raises(RuntimeError, match="test owner stopped"):
            store.queue_job("rejected-owner", lambda: None)
    finally:
        allow_owner_registration.set()
    cleanup.join()

    record = store.get_status(ticket["job_id"])
    assert record is not None
    assert received_signals == [signal.SIGTERM]
    assert record["status"] == "error"
    assert record["owner_process"]["cleanup_status"] == "completed"
    assert record["cancellation"]["cleanup_status"] == "completed"


def test_shutdown_cancels_queued_job_before_it_starts() -> None:
    store = JobStore(max_workers=1, ttl_seconds=60, max_entries=10, cleanup_interval_seconds=0)
    owner_registered = threading.Event()
    owner_cancelled = threading.Event()
    queued_runner_called = threading.Event()

    def active_runner():
        def cancel(_signum: signal.Signals) -> None:
            owner_cancelled.set()

        store.register_current_owner(cancel, process_id=456, process_group_id=456)
        owner_registered.set()
        owner_cancelled.wait()
        store.complete_current_owner(finished_at=time.time(), returncode=23)
        return {"returncode": 23}

    def queued_runner():
        queued_runner_called.set()
        return {"returncode": 0}

    active = store.queue_job("active-owner", active_runner)
    owner_registered.wait()
    queued = store.queue_job("queued-owner", queued_runner)

    store.wait_for_owner_cleanup(signal.SIGTERM, reason="test owner stopped")

    assert not queued_runner_called.is_set()
    assert store.get_status(active["job_id"])["status"] == "error"
    queued_record = store.get_status(queued["job_id"])
    assert queued_record is not None
    assert queued_record["status"] == "error"
    assert queued_record["note"] == "Queued job was cancelled before it started."
    assert queued_record["cancellation"]["cleanup_status"] == "not_started"
