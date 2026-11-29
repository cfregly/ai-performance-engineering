"""Run an owned process and let its cancellation cleanup finish."""

from __future__ import annotations

import os
import shlex
import signal
import subprocess
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


class CooperativeProcessInterrupted(KeyboardInterrupt):
    """Cancellation with the completed child's output and ownership receipt."""

    def __init__(self, result: dict[str, Any]):
        super().__init__("Cancelled after the owned process completed cleanup")
        self.result = result


def run_cooperative_process(
    command: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    cwd: str | Path | None = None,
    start_new_session: bool = True,
    cancellation_signal: signal.Signals = signal.SIGINT,
) -> dict[str, Any]:
    """Capture output without a deadline and forward one signal on cancellation."""
    if os.name != "posix":
        raise RuntimeError("SKIPPED: cooperative subprocess execution requires POSIX process groups")
    if isinstance(command, (str, bytes)) or not command or any(not isinstance(value, str) for value in command):
        raise ValueError("command must be a nonempty argument vector of strings")
    argv = list(command)
    started = time.perf_counter()
    process = subprocess.Popen(
        argv,
        cwd=cwd,
        env=None if env is None else dict(env),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=start_new_session,
    )
    process_group_id = process.pid if start_new_session else os.getpgrp()
    cancellation = None
    try:
        stdout, stderr = process.communicate()
    except KeyboardInterrupt:
        cancellation = {
            "signal": cancellation_signal.name, "process_group_id": process_group_id,
            "status": "waiting_for_cleanup", "repeated_interrupts": 0,
        }
        try:
            if start_new_session:
                os.killpg(process_group_id, cancellation_signal)
            else:
                # The group belongs to the caller. Only the launcher owns its job.
                process.send_signal(cancellation_signal)
            cancellation["signal_forwarded"] = True
        except ProcessLookupError:
            cancellation["signal_forwarded"] = False
        while True:
            try:
                stdout, stderr = process.communicate()
                break
            except KeyboardInterrupt:
                # Another interrupt must not kill a child that is cleaning up.
                cancellation["repeated_interrupts"] += 1
        cancellation["status"] = "cleanup_completed"
    result = {
        "command": shlex.join(argv),
        "returncode": process.returncode,
        "stdout": stdout or "", "stderr": stderr or "",
        "duration_seconds": time.perf_counter() - started,
        "timeout_seconds": None, "timeout_hit": False,
        "cancelled": cancellation is not None,
        "execution": {
            "process_id": process.pid, "process_group_id": process_group_id,
            "start_new_session": start_new_session,
        },
    }
    if cancellation is not None:
        result["cancellation"] = cancellation
        raise CooperativeProcessInterrupted(result)
    return result
