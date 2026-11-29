"""Retain exception diagnostics across the supported Python versions."""

from __future__ import annotations


def add_exception_note(error: BaseException, detail: str) -> None:
    """Attach a diagnostic without replacing the original exception."""
    add_note = getattr(error, "add_note", None)
    if callable(add_note):
        add_note(detail)
    else:
        setattr(error, "__notes__", [*getattr(error, "__notes__", ()), detail])


def exception_notes(error: BaseException) -> list[str]:
    """Collect diagnostics from the error and its visible cause chain."""
    notes: list[str] = []
    visited: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in visited:
        visited.add(id(current))
        notes.extend(note for note in getattr(current, "__notes__", ()) if isinstance(note, str))
        if current.__cause__ is not None:
            current = current.__cause__
        elif current.__suppress_context__:
            break
        else:
            current = current.__context__
    return list(dict.fromkeys(notes))
