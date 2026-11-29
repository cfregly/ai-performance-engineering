"""Exercise native subprocess cancellation with real local processes."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from contextlib import redirect_stderr, redirect_stdout, suppress
from io import StringIO
from pathlib import Path

import pytest

from core.benchmark.cuda_binary_benchmark import (
    CudaBinaryBenchmark,
    _run_subprocess_capture,
)

pytestmark = pytest.mark.skipif(
    os.name != "posix" or not hasattr(signal, "SIGUSR1"),
    reason="requires POSIX owner signals and process groups",
)


class _NativeCancellation(BaseException):
    """Stand in for a suite-level cancellation."""


class _LegacyNativeCancellation(BaseException):
    """Stand in for Python 3.10, where BaseException has no add_note()."""

    add_note = None


class _ClosedOwnerStream:
    def write(self, _content: str) -> None:
        raise ValueError("owner stream is closed")

    def flush(self) -> None:
        raise ValueError("owner stream is closed")


def _pid_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_native_interrupt_during_spawn_reaps_child_and_retains_streams(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    original_popen = subprocess.Popen
    ready = tmp_path / "ready"
    processes = []

    def spawn(*args, **kwargs):
        child = original_popen(*args, **kwargs)
        processes.append(child)
        with ready.open("r", encoding="utf-8") as handshake:
            assert handshake.read() == "ready"
        signal.raise_signal(signal.SIGINT)
        return child

    os.mkfifo(ready)
    stand_in = (
        "import os, signal, sys; "
        "print('retained stdout', flush=True); "
        "print('retained stderr', file=sys.stderr, flush=True); "
        "fd = os.open(sys.argv[1], os.O_WRONLY); os.write(fd, b'ready'); os.close(fd); signal.pause()"
    )
    monkeypatch.setattr(subprocess, "Popen", spawn)
    try:
        with pytest.raises(KeyboardInterrupt) as caught:
            _run_subprocess_capture(
                [sys.executable, "-c", stand_in, str(ready)], cwd=tmp_path, timeout=None,
            )
        assert not _pid_exists(processes[0].pid)
        receipt = caught.value.native_subprocess_receipt
        assert receipt.stdout == "retained stdout\n"
        assert receipt.stderr == "retained stderr\n"
    finally:
        for child in processes:
            if child.poll() is None:
                child.kill()
                child.wait()


def test_native_cancellation_retains_streams_and_original_interrupt(tmp_path: Path) -> None:
    pid_path = tmp_path / "native-stand-in.pid"
    stand_in = tmp_path / "native-stand-in"
    owner_stdout_path = tmp_path / "owner.stdout.log"
    owner_stderr_path = tmp_path / "owner.stderr.log"
    cancellation = _NativeCancellation("cancel native stand-in")
    stand_in.write_text(
        "\n".join(
            (
                f"#!{sys.executable}",
                "import os",
                "import signal",
                "import sys",
                "from pathlib import Path",
                f"pid_path = Path({str(pid_path)!r})",
                "def finish(_signum, _frame):",
                "    print('stdout-during-cancellation', flush=True)",
                "    print('stderr-during-cancellation', file=sys.stderr, flush=True)",
                "    raise SystemExit(0)",
                "signal.signal(signal.SIGTERM, finish)",
                "pid_path.write_text(str(os.getpid()), encoding='utf-8')",
                "print('stdout-before-cancellation', flush=True)",
                "print('stderr-before-cancellation', file=sys.stderr, flush=True)",
                "os.kill(os.getppid(), signal.SIGUSR1)",
                "signal.pause()",
            )
        )
        + "\n",
        encoding="utf-8",
    )
    stand_in.chmod(0o755)

    benchmark = object.__new__(CudaBinaryBenchmark)
    benchmark.exec_path = stand_in
    benchmark.run_args = []
    benchmark.chapter_dir = tmp_path
    benchmark.timeout_seconds = 30
    benchmark.capture_spec = None

    def cancel_owner(_signum: int, _frame: object) -> None:
        raise cancellation

    previous_handler = signal.signal(signal.SIGUSR1, cancel_owner)
    child_pid: int | None = None
    try:
        with (
            owner_stdout_path.open("w", encoding="utf-8") as owner_stdout,
            owner_stderr_path.open("w", encoding="utf-8") as owner_stderr,
            redirect_stdout(owner_stdout),
            redirect_stderr(owner_stderr),
            pytest.raises(_NativeCancellation) as caught,
        ):
            benchmark._run_once()
        child_pid = int(pid_path.read_text(encoding="utf-8"))
        receipt = caught.value.native_subprocess_receipt

        assert caught.value is cancellation
        assert isinstance(receipt, subprocess.CompletedProcess)
        assert receipt.args == [str(stand_in)]
        assert receipt.returncode == 0
        assert receipt.stdout.splitlines() == [
            "stdout-before-cancellation",
            "stdout-during-cancellation",
        ]
        assert receipt.stderr.splitlines() == [
            "stderr-before-cancellation",
            "stderr-during-cancellation",
        ]
        assert owner_stdout_path.read_text(encoding="utf-8").splitlines() == [
            "stdout-before-cancellation",
            "stdout-during-cancellation",
        ]
        assert owner_stderr_path.read_text(encoding="utf-8").splitlines() == [
            "stderr-before-cancellation",
            "stderr-during-cancellation",
        ]
        assert not _pid_exists(child_pid)
    finally:
        signal.signal(signal.SIGUSR1, previous_handler)
        if child_pid is None and pid_path.exists():
            child_pid = int(pid_path.read_text(encoding="utf-8"))
        if child_pid is not None and _pid_exists(child_pid):
            with suppress(ProcessLookupError):
                os.kill(child_pid, signal.SIGKILL)


def test_closed_owner_stream_preserves_original_cancellation(tmp_path: Path) -> None:
    pid_path = tmp_path / "legacy-native-stand-in.pid"
    cancellation = _LegacyNativeCancellation("legacy cancellation")
    child_code = "\n".join(
        (
            "import os",
            "import signal",
            "import sys",
            "from pathlib import Path",
            f"pid_path = Path({str(pid_path)!r})",
            "def finish(_signum, _frame):",
            "    print('legacy-stdout-during-cancellation', flush=True)",
            "    print('legacy-stderr-during-cancellation', file=sys.stderr, flush=True)",
            "    raise SystemExit(0)",
            "signal.signal(signal.SIGTERM, finish)",
            "pid_path.write_text(str(os.getpid()), encoding='utf-8')",
            "print('legacy-stdout-before-cancellation', flush=True)",
            "print('legacy-stderr-before-cancellation', file=sys.stderr, flush=True)",
            "os.kill(os.getppid(), signal.SIGUSR1)",
            "signal.pause()",
        )
    )

    def cancel_owner(_signum: int, _frame: object) -> None:
        raise cancellation

    previous_handler = signal.signal(signal.SIGUSR1, cancel_owner)
    owner_stderr = StringIO()
    child_pid: int | None = None
    try:
        with (
            redirect_stdout(_ClosedOwnerStream()),
            redirect_stderr(owner_stderr),
            pytest.raises(_LegacyNativeCancellation) as caught,
        ):
            _run_subprocess_capture(
                [sys.executable, "-c", child_code],
                cwd=tmp_path,
                timeout=30,
            )
        child_pid = int(pid_path.read_text(encoding="utf-8"))

        assert caught.value is cancellation
        assert caught.value.native_subprocess_receipt.returncode == 0
        assert caught.value.native_subprocess_log_errors == (
            "Could not retain native subprocess stdout: ValueError: owner stream is closed",
        )
        assert owner_stderr.getvalue().splitlines() == [
            "legacy-stderr-before-cancellation",
            "legacy-stderr-during-cancellation",
        ]
        assert not _pid_exists(child_pid)
    finally:
        signal.signal(signal.SIGUSR1, previous_handler)
        if child_pid is None and pid_path.exists():
            child_pid = int(pid_path.read_text(encoding="utf-8"))
        if child_pid is not None and _pid_exists(child_pid):
            with suppress(ProcessLookupError):
                os.kill(child_pid, signal.SIGKILL)
