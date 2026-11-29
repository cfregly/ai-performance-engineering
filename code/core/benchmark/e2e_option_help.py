"""Shared option help for the CLI and MCP run-e2e interfaces."""

from __future__ import annotations

from typing import Final


RUN_E2E_AUTO_RESUME_HELP_TEXT: Final[str] = (
    "Resume eligible interrupted E2E runs using the stored contract"
)
RUN_E2E_MAX_AUTO_RESUMES_HELP_TEXT: Final[str] = "Maximum automatic resume attempts"
RUN_E2E_WATCH_POLL_INTERVAL_HELP_TEXT: Final[str] = "Watcher polling interval in seconds"
