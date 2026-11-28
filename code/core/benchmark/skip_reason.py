"""Recognize explicit benchmark capability skips in error messages."""

from collections.abc import Iterable
import json
import os
import re
import sys


_SKIP_MARKER = re.compile(
    r"^(?:\[rank\d+\]:\s*)?(?:(?:RuntimeError|NotImplementedError|Benchmark execution failed|"
    r"Setup failed|Warmup failed):\s*)*SKIPPED:\s*(.*)$",
)
_FAILURE_MARKER = re.compile(
    r"\bfail fast:|\b(?:subprocess|torchrun) exited with code\b|\bsubprocess stdin closed early:",
    re.IGNORECASE,
)
_TORCHRUN_SKIP_PREFIX = "AISP_TORCHRUN_SKIP_V1 "
TORCHRUN_SKIP_EXIT_CODE = 3
_TORCHRUN_FAILURE = re.compile(
    r"^[ \t]*rank[ \t]*:[ \t]*(\d+) \(local_rank:[ \t]*\d+\)\n"
    r"[ \t]*exitcode[ \t]*:[ \t]*(-?\d+) \(pid:[ \t]*\d+\)",
    re.MULTILINE,
)


def has_benchmark_failure_marker(messages: Iterable[str]) -> bool:
    """Identify explicit execution failures that take priority over capability messages."""
    for message in messages:
        primary, _, details = message.lstrip().partition("\n")
        if primary.startswith(("Traceback:", "Traceback (")):
            continue
        if _FAILURE_MARKER.search(primary):
            return True
        for detail in details.splitlines():
            detail = detail.lstrip()
            if detail.startswith(("Traceback:", "Traceback (")):
                break
            if _FAILURE_MARKER.match(detail):
                return True
    return False


def extract_benchmark_skip_reason(messages: Iterable[str]) -> str | None:
    """Read the primary message of each error for a capability skip."""
    messages = tuple(messages)
    if has_benchmark_failure_marker(messages):
        return None
    for message in messages:
        first_line = message.lstrip().partition("\n")[0]
        match = _SKIP_MARKER.fullmatch(first_line.strip())
        if match:
            return match[1].strip() or "Benchmark reported SKIPPED"
    return None


def extract_native_skip_reason(stdout: str, stderr: str, *, exit_code: int) -> str | None:
    """Read a capability record from a native process that used the reserved exit code."""
    if exit_code != 3:
        return None
    lines = stdout.splitlines() + stderr.splitlines()
    if any(line.lstrip().startswith("ERROR:") for line in lines) or has_benchmark_failure_marker(lines):
        return None
    return extract_benchmark_skip_reason(line for line in lines if line.lstrip().startswith("SKIPPED:"))


def torchrun_skip_record(rank: int, reason: str) -> str:
    return _TORCHRUN_SKIP_PREFIX + json.dumps({"rank": rank, "reason": reason})


def emit_torchrun_skip_record(rank: int, reason: str) -> None:
    """Write one complete capability record to the launcher output pipe."""
    record = torchrun_skip_record(rank, reason)
    os.write(sys.stdout.fileno(), (record + "\n").encode())


def extract_torchrun_skip_reason(
    stdout: str, stderr: str, *, exit_code: int, used_elastic: bool,
) -> str | None:
    """Accept a capability skip only from the worker reporting the actual exit."""
    if used_elastic:
        _, marker, summary = stderr.rpartition("ChildFailedError:")
        if not marker or "Root Cause (first observed failure):" not in summary:
            return None
        failures = _TORCHRUN_FAILURE.findall(summary)
        if not failures or any(int(code) != TORCHRUN_SKIP_EXIT_CODE for _, code in failures):
            return None
        failed_ranks = {int(rank) for rank, _ in failures}
    else:
        if exit_code != TORCHRUN_SKIP_EXIT_CODE:
            return None
        failed_ranks = {0}

    reasons: dict[int, str] = {}
    for line in stdout.splitlines():
        if not line.startswith(_TORCHRUN_SKIP_PREFIX):
            continue
        try:
            record = json.loads(line.removeprefix(_TORCHRUN_SKIP_PREFIX))
        except json.JSONDecodeError:
            return None
        if not isinstance(record, dict):
            return None
        rank = record.get("rank")
        reason = record.get("reason")
        if (
            type(rank) is not int or rank in reasons
            or not isinstance(reason, str) or not reason.strip()
        ):
            return None
        reasons[rank] = reason.strip()
    if not failed_ranks <= reasons.keys():
        return None
    return " | ".join(dict.fromkeys(reasons[rank] for rank in sorted(failed_ranks)))
