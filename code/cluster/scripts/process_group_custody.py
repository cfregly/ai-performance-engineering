"""Own wrapper signals and process groups until hardware state is restored."""

from __future__ import annotations

import os
import signal
import sys
import time
import traceback
from typing import Any, Callable

from core.harness.benchmark_harness import (
    _live_process_group_members,
    _process_group_has_live_members,
)
from core.utils.cooperative_subprocess import (
    PROCESS_QUIT_SIGNALS,
    PROCESS_TERMINATION_SIGNALS,
)


CLOCK_CUSTODY_SIGNALS = tuple(
    dict.fromkeys((signal.SIGINT, *PROCESS_TERMINATION_SIGNALS, *PROCESS_QUIT_SIGNALS))
)


def finalize_clock_custody_streams() -> None:
    """Prevent a failed final stream flush from replacing the wrapper result."""
    for stream in (sys.stdout, sys.stderr):
        if stream is None:
            continue
        try:
            stream.flush()
            continue
        except (OSError, ValueError):
            pass

        try:
            stream_fd = stream.fileno()
            with open(os.devnull, "w", encoding="utf-8") as sink:
                os.dup2(sink.fileno(), stream_fd)
            stream.flush()
        except (AttributeError, OSError, ValueError):
            pass


def run_clock_custody_entrypoint(main: Callable[[], int]) -> int:
    """Render an uncaught wrapper error before returning its receipt status."""
    try:
        return main()
    except Exception:
        try:
            traceback.print_exc()
        except (OSError, ValueError):
            pass
        finalize_clock_custody_streams()
        return 1


def normalize_subprocess_returncode(returncode: int) -> int:
    """Map a native signal result to its shell-compatible exit status."""
    return 128 - returncode if returncode < 0 else returncode


class ClockSignalOwner:
    """Keep clock cleanup and its terminal receipt under one signal owner."""

    def __init__(self, on_acquisition_signal) -> None:
        self._on_acquisition_signal = on_acquisition_signal
        self._acquiring = True
        self._installed = {}
        self.received: signal.Signals | None = None

    def __enter__(self):
        for signum in CLOCK_CUSTODY_SIGNALS:
            previous = signal.getsignal(signum)
            if previous == signal.SIG_IGN:
                continue
            self._installed[signum] = previous
            signal.signal(signum, self._receive)
        return self

    def __exit__(self, _exc_type, _exc, _traceback) -> None:
        for signum, previous in reversed(self._installed.items()):
            signal.signal(signum, previous)

    def _receive(self, signum, _frame) -> None:
        received = signal.Signals(signum)
        first_signal = self.received is None
        if first_signal:
            self.received = received
        if self._acquiring and first_signal:
            self._on_acquisition_signal(received)
            raise SystemExit(128 + received)

    def acquisition_complete(self) -> None:
        self._acquiring = False

    def record_child_state(self, state: str, details: dict[str, Any]) -> None:
        if state != "starting" or self.received is None:
            return
        cancel = details.get("cancel")
        if callable(cancel):
            cancel(self.received)


def _member_receipts(process_group_id: int) -> tuple[list[dict[str, Any]], bool]:
    members, complete = _live_process_group_members(process_group_id)
    receipts = []
    for process in members:
        try:
            name = process.name()
        except Exception:
            name = "unknown"
        receipts.append({"pid": process.pid, "name": name})
    receipts.sort(key=lambda item: item["pid"])
    return receipts, complete


def drain_owned_process_group(result: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Wait for a launched command's group and flag unexpected normal survivors.

    Cancellation already signals the dedicated group through the cooperative
    launcher. A surviving group after a normal direct-child exit is signaled once
    and reported as a custody error. In either case the wrapper keeps its hardware
    state until the marked group has no live members.
    """
    execution = result.get("execution")
    process_group_id = execution.get("process_group_id") if isinstance(execution, dict) else None
    if not isinstance(process_group_id, int) or process_group_id <= 0:
        return {
            "process_group_id": process_group_id,
            "status": "not_recorded",
            "survivors_after_direct_child": [],
        }, False

    survivors, scan_complete = _member_receipts(process_group_id)
    group_live = bool(survivors) or _process_group_has_live_members(process_group_id)
    if not group_live:
        return {
            "process_group_id": process_group_id,
            "status": "empty",
            "group_scan_complete": scan_complete,
            "survivors_after_direct_child": [],
        }, False

    interrupted = isinstance(result.get("cancellation"), dict)
    signal_sent = None
    if not interrupted:
        try:
            os.killpg(process_group_id, signal.SIGTERM)
            signal_sent = signal.SIGTERM.name
        except ProcessLookupError:
            pass

    while _process_group_has_live_members(process_group_id):
        time.sleep(0.05)

    return {
        "process_group_id": process_group_id,
        "status": (
            "drained_after_forwarded_signal"
            if interrupted
            else "custody_error_drained"
        ),
        "group_scan_complete": scan_complete,
        "survivors_after_direct_child": survivors,
        "signal_sent_after_direct_child": signal_sent,
    }, not interrupted
