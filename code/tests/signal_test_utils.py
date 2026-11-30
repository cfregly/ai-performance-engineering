"""Signal helpers for custody tests launched under non-interactive shells.

Non-interactive shells, `nohup`, and background schedulers may launch pytest
with `SIGHUP` (or `SIGINT`/`SIGQUIT`) set to `SIG_IGN`. POSIX shells and
cooperative custody wrappers preserve `SIG_IGN`, so tests that explicitly
verify default signal handling must restore `SIG_DFL` inside the test scope
or in the spawned child before `exec`.
"""

from __future__ import annotations

import contextlib
import signal
from collections.abc import Callable, Iterator


DEFAULT_TEST_SIGNALS: tuple[signal.Signals, ...] = tuple(
    getattr(signal, name)
    for name in ("SIGINT", "SIGTERM", "SIGHUP", "SIGQUIT")
    if hasattr(signal, name)
)


def reset_child_signals_preexec(
    *signals: signal.Signals,
) -> Callable[[], None]:
    """Return a `preexec_fn` that restores `SIG_DFL` for the given signals."""
    targets = signals or DEFAULT_TEST_SIGNALS

    def _reset() -> None:
        for signum in targets:
            signal.signal(signum, signal.SIG_DFL)

    return _reset


@contextlib.contextmanager
def default_signal_dispositions(*signals: signal.Signals) -> Iterator[None]:
    """Temporarily restore `SIG_DFL` for in-process signal delivery tests."""
    targets = signals or DEFAULT_TEST_SIGNALS
    previous = {signum: signal.getsignal(signum) for signum in targets}
    try:
        for signum in targets:
            signal.signal(signum, signal.SIG_DFL)
        yield
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
