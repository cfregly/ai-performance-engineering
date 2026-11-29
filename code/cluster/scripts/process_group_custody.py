"""Drain a wrapper-owned process group before releasing shared hardware state."""

from __future__ import annotations

import os
import signal
import time
from typing import Any

from core.harness.benchmark_harness import (
    _live_process_group_members,
    _process_group_has_live_members,
)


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

    cancellation = result.get("cancellation")
    interrupted = isinstance(cancellation, dict)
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
