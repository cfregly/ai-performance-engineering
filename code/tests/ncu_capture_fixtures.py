"""Process inspection for synthetic NCU receipt tests."""

from __future__ import annotations

import errno
import os
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

from core.profiling import ncu_torchrun_capture as capture


def fixture_marked_pids(
    marker: str,
    proc_root: Path = Path("/proc"),
    *,
    owned_candidates: set[int] | frozenset[int] = frozenset(),
    preexisting_identities: frozenset[tuple[int, int]] = frozenset(),
    exit_deadlines: dict[int, float] | None = None,
) -> tuple[set[int], str | None]:
    """Isolate synthetic orchestration from inaccessible host processes.

    Only synthetic receipt tests use this view. Check every readable exact
    owner token and reject any unreadable live worker.
    """

    del preexisting_identities
    token = f"AISP_NCU_TORCHRUN_CAPTURE_ID={marker}".encode()
    try:
        entries = sorted(proc_root.iterdir(), key=lambda entry: entry.name)
    except OSError as exc:
        return set(), f"fixture process inspection failed: {exc}"
    found: set[int] = set()
    for entry in entries:
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        try:
            environment = capture._proc_environment(
                entry, exit_deadline=exit_deadlines.get(pid) if exit_deadlines else None
            )
        except (FileNotFoundError, ProcessLookupError):
            continue
        except OSError as exc:
            if (
                exc.errno in (errno.EACCES, errno.EPERM)
                and pid not in owned_candidates
            ):
                continue
            return found, f"fixture process inspection failed for pid {pid}: {exc}"
        if token in environment.split(b"\0") and pid != os.getpid():
            found.add(pid)
    return found, None


def run_receipt_cli() -> int:
    """Exercise the real CLI with CPU workers and isolated host inspection."""
    with (
        patch.object(capture, "_capture_clock_scope", return_value=nullcontext()),
        patch.object(capture, "_marked_pids", fixture_marked_pids),
    ):
        return capture.main()


if __name__ == "__main__":
    raise SystemExit(run_receipt_cli())
