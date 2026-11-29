"""Inspect and drain children identified by a unique launch marker."""

from __future__ import annotations

import os
import signal
import time
import uuid

import psutil


# Keep the existing environment key for consumers that track detached ranks.
LAUNCH_OWNER_ENV = "AISP_TORCHRUN_OWNER_ID"
_LAUNCH_ANCESTORS_ENV = "AISP_BENCHMARK_LAUNCH_ANCESTORS"


def mark_launch_environment(env: dict[str, str]) -> str:
    """Give an owned launch a fresh ID and preserve any enclosing launch IDs."""
    parent = env.get(LAUNCH_OWNER_ENV)
    if parent:
        ancestors = env.get(_LAUNCH_ANCESTORS_ENV, "")
        env[_LAUNCH_ANCESTORS_ENV] = f"{ancestors},{parent}" if ancestors else parent
    marker = uuid.uuid4().hex
    env[LAUNCH_OWNER_ENV] = marker
    return marker


def _owner_marked_processes(
    owner_marker: str,
    *,
    excluded_pids: set[int],
) -> list[psutil.Process]:
    """Find live processes from one launch without trusting a reused PID."""
    owned: list[psutil.Process] = []
    for process in psutil.process_iter(["pid", "status"]):
        try:
            if process.pid in excluded_pids:
                continue
            if process.info.get("status") in {psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD}:
                continue
            env = process.environ()
            if (
                env.get(LAUNCH_OWNER_ENV) != owner_marker
                and owner_marker not in env.get(_LAUNCH_ANCESTORS_ENV, "").split(",")
            ):
                continue
            if not process.is_running():
                continue
            owned.append(process)
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess, OSError):
            continue
    return owned


def terminate_marked_launch_processes(
    owner_marker: str,
    *,
    excluded_pids: set[int],
    grace_seconds: float,
    owner_label: str,
) -> list[str]:
    """Drain processes that inherited one launch's marker, including late ranks."""
    errors: list[str] = []
    grace = max(float(grace_seconds), 0.0)
    signaled: set[tuple[int, float]] = set()

    def signal_owned(sig: signal.Signals) -> list[psutil.Process]:
        candidates = _owner_marked_processes(
            owner_marker,
            excluded_pids=excluded_pids,
        )
        for candidate in candidates:
            try:
                identity = (candidate.pid, candidate.create_time())
                if identity in signaled and sig == signal.SIGTERM:
                    continue
                candidate.send_signal(sig)
                signaled.add(identity)
            except psutil.NoSuchProcess:
                continue
            except psutil.AccessDenied:
                detail = (
                    f"Could not send {sig.name} to {owner_label} PID {candidate.pid}"
                )
                if detail not in errors:
                    errors.append(detail)
        return candidates

    signal_owned(signal.SIGTERM)
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline:
        if not signal_owned(signal.SIGTERM):
            return errors
        time.sleep(0.05)

    signal_owned(signal.SIGKILL)
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline:
        remaining = signal_owned(signal.SIGKILL)
        if not remaining:
            return errors
        time.sleep(0.05)

    for candidate in _owner_marked_processes(
        owner_marker,
        excluded_pids=excluded_pids,
    ):
        errors.append(
            f"{owner_label} PID {candidate.pid} is still running after owner-marker cleanup"
        )
    return errors


def reap_remaining_launch_processes(owner_marker: str, *, owner_label: str) -> list[str]:
    """Report and drain live marked children after the launcher exits."""
    excluded = {os.getpid()}
    remaining = _owner_marked_processes(owner_marker, excluded_pids=excluded)
    if not remaining:
        return []
    pids = ", ".join(str(pid) for pid in sorted(process.pid for process in remaining))
    return [
        f"{owner_label} left live owned processes after exit: {pids}",
        *terminate_marked_launch_processes(
            owner_marker,
            excluded_pids=excluded,
            grace_seconds=2.0,
            owner_label=owner_label,
        ),
    ]
