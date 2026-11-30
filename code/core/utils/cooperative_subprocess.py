"""Run an owned process and let its cancellation cleanup finish."""

from __future__ import annotations

import os
import shlex
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from core.harness.suite_deadline import SuiteDeadlineExceeded


PROCESS_TERMINATION_SIGNALS = tuple(
    getattr(signal, name) for name in ("SIGTERM", "SIGHUP") if hasattr(signal, name)
)
PROCESS_QUIT_SIGNALS = tuple(
    getattr(signal, name) for name in ("SIGQUIT",) if hasattr(signal, name)
)


def normalize_subprocess_returncode(returncode: int) -> int:
    """Map a native signal result to its shell-compatible exit status."""
    return 128 - returncode if returncode < 0 else returncode


def reset_child_termination_signals(*, include_sigint: bool = False) -> None:
    """Restore default signal actions in an owned child before it executes."""
    for signum in PROCESS_TERMINATION_SIGNALS:
        signal.signal(signum, signal.SIG_DFL)
    if include_sigint:
        signal.signal(signal.SIGINT, signal.SIG_DFL)


@contextmanager
def restore_benchmark_owner_env() -> Iterator[None]:
    """Snapshot and restore benchmark owner environment markers on scope exit."""
    keys = ("AISP_BENCHMARK_OWNER_RUN_ID", "AISP_BENCHMARK_OWNER_PID")
    previous = {key: os.environ.get(key) for key in keys}
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


class CooperativeProcessInterrupted(KeyboardInterrupt):
    """Cancellation with the completed child's output and ownership receipt."""

    def __init__(self, result: dict[str, Any]):
        super().__init__("Cancelled after the owned process completed cleanup")
        self.result = result


class _ProcessTermination(SystemExit):
    """Stop the process after its owned resources have been released."""


class CooperativePopenOwner:
    """Publish and atomically cancel one directly managed ``Popen`` child."""

    def __init__(
        self,
        *,
        state_callback: Callable[[str, dict[str, Any]], None] | None = None,
        cancellation_signal: signal.Signals | None = None,
        start_new_session: bool = True,
    ) -> None:
        self._state_callback = state_callback
        self._cancellation_signal = cancellation_signal
        self._start_new_session = start_new_session
        self._lock = threading.RLock()
        self._process: subprocess.Popen[str] | None = None
        self.received_signal: signal.Signals | None = None
        self.forwarded_signal: signal.Signals | None = None

    def _notify(self, state: str, **details: Any) -> None:
        if self._state_callback is not None:
            self._state_callback(state, details)

    def cancel(self, signum: signal.Signals) -> None:
        """Record cancellation and signal the child once it exists."""
        received = signal.Signals(signum)
        requested = self._cancellation_signal or received
        with self._lock:
            if self.received_signal is None:
                self.received_signal = received
            if self._process is None or self.forwarded_signal is not None:
                return
            try:
                if self._start_new_session:
                    os.killpg(self._process.pid, requested)
                else:
                    self._process.send_signal(requested)
                self.forwarded_signal = requested
            except ProcessLookupError:
                pass

    def start(
        self,
        command: Sequence[str],
        spawn: Callable[[], subprocess.Popen[str]],
    ) -> subprocess.Popen[str] | None:
        """Start the child unless cancellation was registered first."""
        self._notify(
            "starting",
            command=shlex.join(command),
            start_new_session=self._start_new_session,
            cancel=self.cancel,
        )
        with self._lock:
            if self.received_signal is not None:
                return None
            process = spawn()
            self._process = process
            if self.received_signal is not None:
                self.cancel(self.received_signal)
        self._notify(
            "started",
            process_id=process.pid,
            process_group_id=process.pid if self._start_new_session else None,
            start_new_session=self._start_new_session,
            cancel=self.cancel,
        )
        return process

    def complete(self) -> None:
        """Publish that the managed child no longer owns process state."""
        process = self._process
        self._notify(
            "cleanup_completed",
            process_id=process.pid if process is not None else None,
            returncode=process.poll() if process is not None else None,
            launch_skipped=process is None,
            finished_at=time.time(),
        )


@contextmanager
def unwind_on_process_termination(*, include_sigint: bool = False):
    """Allow cleanup for termination signals and an optional default Ctrl-C."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    owner_pid = os.getpid()

    def terminate(signum, _frame):
        if os.getpid() != owner_pid:
            os._exit(128 + signum)
        if not isinstance(sys.exc_info()[1], _ProcessTermination):
            raise _ProcessTermination(128 + signum)

    signals = (*PROCESS_TERMINATION_SIGNALS, signal.SIGINT) if include_sigint else PROCESS_TERMINATION_SIGNALS
    installed = {}
    try:
        for signum in signals:
            previous = signal.getsignal(signum)
            if previous == signal.SIG_DFL or (
                signum == signal.SIGINT and previous is signal.default_int_handler
            ):
                installed[signum] = previous
                signal.signal(signum, terminate)
        yield
    finally:
        for signum, previous in reversed(installed.items()):
            signal.signal(signum, previous)


@contextmanager
def defer_process_signals():
    """Finish owned cleanup before delivering a pending process interrupt."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    previous_handlers = {}
    received = []

    def record(signum, frame):
        received.append((signum, frame))

    try:
        for name in ("SIGINT", "SIGTERM", "SIGHUP", "SIGALRM"):
            signum = getattr(signal, name, None)
            if signum is None:
                continue
            previous = signal.getsignal(signum)
            if previous is not None and previous != signal.SIG_IGN:
                previous_handlers[signum] = signal.signal(signum, record)
        yield
    finally:
        for signum, previous in previous_handlers.items():
            signal.signal(signum, previous)
        active_error = sys.exc_info()[1]
        deadline_signal = getattr(signal, "SIGALRM", None)
        exit_request = next((event for event in received if event[0] != deadline_signal), None)
        pending = None
        if received and (active_error is None or isinstance(active_error, Exception)):
            pending = exit_request or received[0]
        elif isinstance(active_error, SuiteDeadlineExceeded):
            # An explicit abort during restoration must stop the enclosing sweep.
            pending = exit_request
        if pending is not None:
            signum, frame = pending
            previous = previous_handlers[signum]
            if callable(previous):
                previous(signum, frame)
            else:
                signal.raise_signal(signum)


def run_cooperative_process(
    command: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    cwd: str | Path | None = None,
    start_new_session: bool = True,
    capture_output: bool = True,
    timeout_seconds: float | None = None,
    cancellation_signal: signal.Signals | None = signal.SIGINT,
    signal_forward_map: Mapping[signal.Signals, signal.Signals] | None = None,
    deadline_signal: signal.Signals = signal.SIGTERM,
    interrupt_signals: Sequence[signal.Signals] = (signal.SIGINT, *PROCESS_TERMINATION_SIGNALS),
    state_callback: Callable[[str, dict[str, Any]], None] | None = None,
    pass_fds: Sequence[int] = (),
) -> dict[str, Any]:
    """Reap an owned child, giving its cleanup time to finish after cancellation."""
    if start_new_session and os.name != "posix":
        raise RuntimeError("SKIPPED: cooperative subprocess execution requires POSIX process groups")
    if isinstance(command, (str, bytes)) or not command or any(not isinstance(value, str) for value in command):
        raise ValueError("command must be a nonempty argument vector of strings")
    inherited_fds = tuple(pass_fds)
    if any(type(fd) is not int or fd < 0 for fd in inherited_fds):
        raise ValueError("pass_fds must contain nonnegative integer file descriptors")
    if inherited_fds and os.name != "posix":
        raise RuntimeError("SKIPPED: explicit file descriptor inheritance requires POSIX")
    argv = list(command)
    forward_map = {
        signal.Signals(received): signal.Signals(forwarded)
        for received, forwarded in (signal_forward_map or {}).items()
    }
    started = time.perf_counter()
    deadline = started + timeout_seconds if timeout_seconds is not None else None
    hard_deadline = deadline_signal == getattr(signal, "SIGKILL", None)
    process: subprocess.Popen[str] | None = None
    received_signals: list[int] = []
    owner_signals: list[int] = []
    pending_forward = {"pending": True}
    pending_forward_signal: signal.Signals | None = None
    forwarded_signal: signal.Signals | None = None
    timeout_hit = False
    interrupted_error: Exception | None = None
    state_callback_errors: list[str] = []
    process_lock = threading.RLock()
    stdout = ""
    stderr = ""

    def notify_state(state: str, *, fail_closed: bool = False, **details: Any) -> None:
        if state_callback is None:
            return
        try:
            state_callback(state, details)
        except Exception as exc:
            if fail_closed:
                raise
            state_callback_errors.append(f"{state}: {type(exc).__name__}: {exc}")

    def signal_child(child: subprocess.Popen[str], signum: signal.Signals) -> bool:
        try:
            if start_new_session:
                os.killpg(child.pid, signum)
            else:
                # The group belongs to the caller. Only signal the owned job.
                child.send_signal(signum)
            return True
        except ProcessLookupError:
            return False

    def forward_once(signum: signal.Signals) -> None:
        nonlocal forwarded_signal, pending_forward_signal
        with process_lock:
            if not pending_forward.get("pending", False):
                return
            if process is None:
                pending_forward_signal = signum
                return
            pending_forward.pop("pending", False)
            if signal_child(process, signum):
                forwarded_signal = signum

    def deadline_is_active() -> bool:
        return deadline is not None and not timeout_hit and (
            hard_deadline or not (received_signals or owner_signals)
        )

    def signal_deadline(child: subprocess.Popen[str]) -> None:
        nonlocal timeout_hit
        timeout_hit = True
        notify_state(
            "deadline_reached",
            timeout_seconds=timeout_seconds,
            signal=deadline_signal.name,
            reached_at=time.time(),
        )
        with process_lock:
            if hard_deadline and forwarded_signal is not None:
                if forwarded_signal != deadline_signal:
                    signal_child(child, deadline_signal)
            else:
                forward_once(deadline_signal)

    def mapped_cancellation(signum: signal.Signals) -> signal.Signals:
        return forward_map.get(signum, cancellation_signal or signum)

    def request_owner_cancellation(signum: signal.Signals) -> None:
        received = signal.Signals(signum)
        owner_signals.append(received)
        forward_once(mapped_cancellation(received))

    def active_interrupt() -> signal.Signals:
        deadline_interrupt = getattr(signal, "SIGALRM", None)
        interruptions = [*received_signals, *owner_signals]
        return signal.Signals(next(
            (signum for signum in interruptions if signum != deadline_interrupt),
            interruptions[0],
        ))

    def forward_cancellation() -> None:
        if received_signals:
            received = active_interrupt()
            forward_once(mapped_cancellation(received))

    def receive_interrupt(signum: int, _frame: Any) -> None:
        received_signals.append(signum)
        forward_cancellation()

    previous_handlers = {}
    try:
        if threading.current_thread() is threading.main_thread():
            for signum in dict.fromkeys(interrupt_signals):
                previous = signal.getsignal(signum)
                if previous is not None and previous != signal.SIG_IGN:
                    previous_handlers[signum] = previous
                    # Defer exceptions until the launcher is available and reaped.
                    signal.signal(signum, receive_interrupt)
        inherited_ignore = os.name == "posix" and any(
            signal.getsignal(signum) == signal.SIG_IGN for signum in PROCESS_TERMINATION_SIGNALS
        )
        popen_options: dict[str, Any] = {}
        if inherited_fds:
            popen_options["pass_fds"] = inherited_fds
        notify_state(
            "starting",
            fail_closed=True,
            command=shlex.join(argv),
            start_new_session=start_new_session,
            cancel=request_owner_cancellation,
        )
        with process_lock:
            if pending_forward_signal is None:
                process = subprocess.Popen(
                    argv,
                    cwd=cwd,
                    env=None if env is None else dict(env),
                    stdout=subprocess.PIPE if capture_output else None,
                    stderr=subprocess.PIPE if capture_output else None,
                    text=True,
                    start_new_session=start_new_session,
                    preexec_fn=reset_child_termination_signals if inherited_ignore else None,
                    **popen_options,
                )
                if pending_forward_signal is not None:
                    forward_once(pending_forward_signal)
        if process is not None:
            notify_state(
                "started",
                process_id=process.pid,
                process_group_id=process.pid if start_new_session else None,
                start_new_session=start_new_session,
                cancel=request_owner_cancellation,
            )
            while True:
                try:
                    forward_cancellation()
                    if deadline is not None and deadline_is_active():
                        stdout, stderr = process.communicate(timeout=max(0, deadline - time.perf_counter()))
                    else:
                        stdout, stderr = process.communicate()
                    break
                except subprocess.TimeoutExpired:
                    if deadline_is_active():
                        signal_deadline(process)
                except KeyboardInterrupt:
                    # Keep the explicit exception route for callers outside the main thread.
                    receive_interrupt(signal.SIGINT, None)
    except BaseException as exc:
        if process is not None and process.poll() is None:
            with defer_process_signals():
                forward_once(cancellation_signal or signal.SIGTERM)
                if hard_deadline and deadline is not None and deadline_is_active():
                    try:
                        stdout, stderr = process.communicate(timeout=max(0, deadline - time.perf_counter()))
                    except subprocess.TimeoutExpired:
                        signal_deadline(process)
                        stdout, stderr = process.communicate()
                else:
                    stdout, stderr = process.communicate()
        if not isinstance(exc, Exception) or not any(
            signum in PROCESS_TERMINATION_SIGNALS for signum in (*received_signals, *owner_signals)
        ):
            raise
        interrupted_error = exc
    finally:
        for signum, previous in previous_handlers.items():
            signal.signal(signum, previous)
        returncode = process.poll() if process is not None else None
        if process is None or returncode is not None:
            notify_state(
                "cleanup_completed",
                process_id=process.pid if process is not None else None,
                returncode=returncode,
                launch_skipped=process is None,
                finished_at=time.time(),
            )

    process_group_id = (
        process.pid
        if process is not None and start_new_session
        else os.getpgrp()
        if process is not None and os.name == "posix"
        else None
    )
    interruptions = [*received_signals, *owner_signals]
    result = {
        "command": shlex.join(argv),
        "returncode": process.returncode if process is not None else None,
        "stdout": stdout or "", "stderr": stderr or "",
        "duration_seconds": time.perf_counter() - started,
        "timeout_seconds": timeout_seconds, "timeout_hit": timeout_hit,
        "cancelled": bool(interruptions),
        "execution": {
            "process_id": process.pid if process is not None else None,
            "process_group_id": process_group_id,
            "start_new_session": start_new_session,
            "launch_skipped": process is None,
        },
    }
    if state_callback_errors:
        result["state_callback_errors"] = state_callback_errors
    if interruptions:
        received_signal = active_interrupt()
        requested_signal = forwarded_signal or pending_forward_signal or mapped_cancellation(received_signal)
        result["cancellation"] = {
            "signal": requested_signal.name,
            "received_signal": received_signal.name,
            "process_group_id": process_group_id,
            "status": "cleanup_completed" if process is not None else "not_started",
            "repeated_interrupts": len(interruptions) - 1,
            "signal_forwarded": forwarded_signal is not None,
        }
        if len(interruptions) > 1:
            result["cancellation"]["received_signals"] = [
                signal.Signals(signum).name for signum in interruptions
            ]
        if interrupted_error is not None:
            result["owner_error"] = {
                "type": type(interrupted_error).__name__,
                "message": str(interrupted_error),
                "notes": list(getattr(interrupted_error, "__notes__", ())),
            }
            raise CooperativeProcessInterrupted(result) from interrupted_error
        raise CooperativeProcessInterrupted(result)
    return result


def run_interactive_cooperative_process(
    command: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    cwd: str | Path | None = None,
) -> int:
    """Wait for interactive child cleanup and report a shell-compatible exit status."""

    try:
        result = run_cooperative_process(
            command,
            env=env,
            cwd=cwd,
            start_new_session=os.name == "posix",
            capture_output=False,
            cancellation_signal=None,
            signal_forward_map={signum: signal.SIGTERM for signum in PROCESS_QUIT_SIGNALS},
            interrupt_signals=(
                signal.SIGINT,
                *PROCESS_TERMINATION_SIGNALS,
                *PROCESS_QUIT_SIGNALS,
            ),
        )
    except CooperativeProcessInterrupted as exc:
        received = signal.Signals[exc.result["cancellation"]["received_signal"]]
        raise SystemExit(128 + received) from None
    return normalize_subprocess_returncode(int(result["returncode"]))
