"""Recognize explicit benchmark capability skips in error messages."""

from collections.abc import Iterable
import re


_SKIP_MARKER = re.compile(
    r"^(?:\[rank\d+\]:\s*)?(?:(?:RuntimeError|NotImplementedError|Benchmark execution failed|"
    r"Setup failed|Warmup failed|Stderr|WARNING):\s*)*SKIPPED:\s*(.*)$",
)


def extract_benchmark_skip_reason(messages: Iterable[str]) -> str | None:
    """Return the first explicit SKIPPED marker and its optional reason."""
    for message in messages:
        for line in message.splitlines():
            match = _SKIP_MARKER.fullmatch(line.strip())
            if match:
                return match[1].strip() or "Benchmark reported SKIPPED"
    return None
