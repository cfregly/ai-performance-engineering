"""Run an owned process and let its cancellation cleanup finish."""

from __future__ import annotations

import os
import shlex
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any


PROCESS_TERMINATION_SIGNALS = tuple(
    getattr(signal, name) for name in ("SIGTERM", "SIGHUP") if hasattr(signal, name)
)


class CooperativeProcessInterrupted(KeyboardInterrupt):
    """Cancellation with the completed child's output and ownership receipt."""

    def __init__(self, result: dict[str, Any]):
        super().__init__("Cancelled after the owned process completed cleanup")
        self.result = result


@contextmanager
def unwind_on_process_termination():
    """Allow cleanup for termination signals that use the default action."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    terminating = False

    def terminate(signum, _frame):
        nonlocal terminating
        if terminating:
            return
        terminating = True
        raise SystemExit(128 + signum)

    installed = []
    try:
        for signum in PROCESS_TERMINATION_SIGNALS:
            if signal.getsignal(signum) == signal.SIG_DFL:
                installed.append(signum)
                signal.signal(signum, terminate)
        yield
    finally:
        for signum in reversed(installed):
            signal.signal(signum, signal.SIG_DFL)


@contextmanager
def defer_process_signals():
    """Finish owned cleanup before delivering a pending process interrupt."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    previous_handlers = {}
    received = []

    def record(signum, frame):
        received.append((signum, frame))

    try:
        for name in ("SIGINT", "SIGTERM", "SIGHUP", "SIGALRM"):
            signum = getattr(signal, name, None)
            if signum is None:
                continue
            previous = signal.getsignal(signum)
            if previous is not None and previous != signal.SIG_IGN:
                previous_handlers[signum] = signal.signal(signum, record)
        yield
    finally:
        for signum, previous in previous_handlers.items():
            signal.signal(signum, previous)
        active_error = sys.exc_info()[1]
        if received and (active_error is None or isinstance(active_error, Exception)):
            signum, frame = received[0]
            previous = previous_handlers[signum]
            if callable(previous):
                previous(signum, frame)
            else:
                signal.raise_signal(signum)


def run_cooperative_process(
    command: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    cwd: str | Path | None = None,
    start_new_session: bool = True,
    cancellation_signal: signal.Signals = signal.SIGINT,
    interrupt_signals: Sequence[signal.Signals] = (signal.SIGINT,),
) -> dict[str, Any]:
    """Capture output and reap an owned child before propagating cancellation."""
    if os.name != "posix":
        raise RuntimeError("SKIPPED: cooperative subprocess execution requires POSIX process groups")
    if isinstance(command, (str, bytes)) or not command or any(not isinstance(value, str) for value in command):
        raise ValueError("command must be a nonempty argument vector of strings")
    argv = list(command)
    started = time.perf_counter()
    process: subprocess.Popen[str] | None = None
    received_signals: list[int] = []
    pending_forward = {"signal": cancellation_signal}
    signal_forwarded = False

    def forward_cancellation() -> None:
        nonlocal signal_forwarded
        if process is None or not received_signals:
            return
        # Claim the signal before dispatch. A repeat can arrive inside this handler.
        signum = pending_forward.pop("signal", None)
        if signum is None:
            return
        try:
            if start_new_session:
                os.killpg(process.pid, signum)
            else:
                # The group belongs to the caller. Only the launcher owns its job.
                process.send_signal(signum)
            signal_forwarded = True
        except ProcessLookupError:
            pass

    def receive_interrupt(signum: int, _frame: Any) -> None:
        received_signals.append(signum)
        forward_cancellation()

    previous_handlers = {}
    try:
        if threading.current_thread() is threading.main_thread():
            for signum in dict.fromkeys(interrupt_signals):
                previous = signal.getsignal(signum)
                if previous is not None and previous != signal.SIG_IGN:
                    previous_handlers[signum] = previous
                    # Defer exceptions until the launcher is available and reaped.
                    signal.signal(signum, receive_interrupt)
        process = subprocess.Popen(
            argv,
            cwd=cwd,
            env=None if env is None else dict(env),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=start_new_session,
        )
        while True:
            try:
                forward_cancellation()
                stdout, stderr = process.communicate()
                break
            except KeyboardInterrupt:
                # Keep the explicit exception route for callers outside the main thread.
                receive_interrupt(signal.SIGINT, None)
    finally:
        for signum, previous in previous_handlers.items():
            signal.signal(signum, previous)

    process_group_id = process.pid if start_new_session else os.getpgrp()
    result = {
        "command": shlex.join(argv),
        "returncode": process.returncode,
        "stdout": stdout or "", "stderr": stderr or "",
        "duration_seconds": time.perf_counter() - started,
        "timeout_seconds": None, "timeout_hit": False,
        "cancelled": bool(received_signals),
        "execution": {
            "process_id": process.pid, "process_group_id": process_group_id,
            "start_new_session": start_new_session,
        },
    }
    if received_signals:
        result["cancellation"] = {
            "signal": cancellation_signal.name,
            "received_signal": signal.Signals(received_signals[0]).name,
            "process_group_id": process_group_id,
            "status": "cleanup_completed",
            "repeated_interrupts": len(received_signals) - 1,
            "signal_forwarded": signal_forwarded,
        }
        raise CooperativeProcessInterrupted(result)
    return result
