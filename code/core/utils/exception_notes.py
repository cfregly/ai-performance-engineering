"""Retain exception diagnostics across the supported Python versions."""

from __future__ import annotations


def add_exception_note(error: BaseException, detail: str) -> None:
    """Attach a diagnostic without replacing the original exception."""
    add_note = getattr(error, "add_note", None)
    if callable(add_note):
        add_note(detail)
    else:
        setattr(error, "__notes__", [*getattr(error, "__notes__", ()), detail])
