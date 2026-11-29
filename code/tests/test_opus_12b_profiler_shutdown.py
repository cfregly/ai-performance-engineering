"""Exercise profiler and elastic-rank shutdown with real local processes."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

import psutil
import pytest

from core.harness.benchmark_harness import _cleanup_process_group, _terminate_torchrun
from core.harness.run_benchmarks import _run_profile_subprocess
from core.profiling.ncu_torchrun_capture import (
    _run_all_matching_report_import,
    _run_clock_owned_capture,
)
from core.profiling.nsight_automation import NsightAutomation
from tests.test_ncu_torchrun_capture import _application_plan, _plan, _torchrun_command

pytestmark = pytest.mark.skipif(
    os.name != "posix",
    reason="requires POSIX signal inheritance and process groups",
)

_TORCHRUN_OWNER_ENV = "AISP_TORCHRUN_OWNER_ID"


@contextmanager
def _ignored_parent_signals(*signals: signal.Signals) -> Iterator[None]:
    previous = {signum: signal.signal(signum, signal.SIG_IGN) for signum in signals}
    try:
        yield
        for signum in signals:
            assert signal.getsignal(signum) == signal.SIG_IGN
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def _write_signal_reporter(path: Path, marker: Path, *, nsys: bool = False) -> Path:
    lines = [
        f"#!{sys.executable}",
        "import json",
        "import os",
        "import signal",
        "import sys",
        "from pathlib import Path",
        "def state(signum):",
        "    handler = signal.getsignal(signum)",
        "    if handler == signal.SIG_DFL:",
        "        return 'default'",
        "    if handler == signal.SIG_IGN:",
        "        return 'ignored'",
        "    return 'callable'",
        f"Path({str(marker)!r}).write_text(json.dumps({{'SIGINT': state(signal.SIGINT), 'SIGTERM': state(signal.SIGTERM)}}), encoding='utf-8')",
    ]
    if nsys:
        lines.extend(
            [
                "if sys.argv[1:] == ['--version']:",
                "    print('Nsight Systems fixture')",
                "    os._exit(0)",
                "output = Path(sys.argv[sys.argv.index('--output') + 1])",
                "output.write_bytes(b'nsys fixture report')",
            ]
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def _wait_for_path(path: Path) -> None:
    deadline = time.monotonic() + 5.0
    while not path.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert path.exists(), f"process did not create {path}"


def _process_is_live(pid: int) -> bool:
    try:
        process = psutil.Process(pid)
        return process.is_running() and process.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def _wait_until_not_live(pid: int) -> None:
    deadline = time.monotonic() + 5.0
    while _process_is_live(pid) and time.monotonic() < deadline:
        time.sleep(0.01)


def _stop_process(process: subprocess.Popen[bytes] | subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        process.wait()
        return
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    process.wait(timeout=5)


def test_profile_subprocess_resets_sigterm_without_changing_owner(tmp_path: Path) -> None:
    marker = tmp_path / "profile-signals.json"
    child_code = (
        "import json,signal; from pathlib import Path; "
        f"Path({str(marker)!r}).write_text(json.dumps({{'SIGTERM': "
        "'default' if signal.getsignal(signal.SIGTERM) == signal.SIG_DFL else 'ignored'}))"
    )

    with _ignored_parent_signals(signal.SIGTERM):
        result = _run_profile_subprocess(
            command=[sys.executable, "-c", child_code],
            cwd=tmp_path,
            env=os.environ.copy(),
            timeout_seconds=5.0,
            log_base=tmp_path / "profile",
            terminate_reason="signal-policy-test",
            capture_output=True,
            timeout_collect_error_message="unexpected timeout",
            wait_error_message="unexpected wait failure",
        )

    assert result.process.returncode == 0
    assert json.loads(marker.read_text(encoding="utf-8")) == {"SIGTERM": "default"}


def test_nsys_resets_sigint_and_sigterm_without_changing_owner(tmp_path: Path) -> None:
    marker = tmp_path / "nsys-signals.json"
    _write_signal_reporter(tmp_path / "nsys", marker, nsys=True)
    environment_path = os.environ.get("PATH", "")
    os.environ["PATH"] = str(tmp_path) + os.pathsep + environment_path
    try:
        with _ignored_parent_signals(signal.SIGINT, signal.SIGTERM):
            automation = NsightAutomation(tmp_path / "artifacts")
            report = automation.profile_nsys(
                command=[sys.executable, "-c", "raise AssertionError('fixture must not run')"],
                output_name="capture",
                trace_cuda=False,
                trace_nvtx=False,
                trace_osrt=False,
                timeout_seconds=5.0,
                sanitize_python_startup=False,
            )
    finally:
        os.environ["PATH"] = environment_path

    assert report == tmp_path / "artifacts" / "capture.nsys-rep"
    signal_state = json.loads(marker.read_text(encoding="utf-8"))
    assert signal_state["SIGINT"] != "ignored"
    assert signal_state["SIGTERM"] == "default"


@pytest.mark.parametrize("launch_path", ["report-import", "parent-application", "rank-capture"])
def test_ncu_launches_reset_sigterm_without_changing_owner(
    tmp_path: Path,
    launch_path: str,
) -> None:
    case_root = tmp_path / launch_path
    (case_root / "code").mkdir(parents=True)
    marker = case_root / "ncu-signals.json"
    fake_ncu = _write_signal_reporter(case_root / "ncu", marker)

    with _ignored_parent_signals(signal.SIGTERM):
        if launch_path == "report-import":
            result = _run_all_matching_report_import([str(fake_ncu)], timeout_seconds=5.0)
            assert result.started
            assert result.returncode == 0
        else:
            if launch_path == "parent-application":
                command = _torchrun_command(case_root / "target.py")
                plan = _application_plan(
                    case_root,
                    command=command,
                    ncu_path=fake_ncu,
                )
            else:
                fake_launcher = _write_signal_reporter(
                    case_root / "python-launcher",
                    marker,
                )
                command = _torchrun_command(
                    case_root / "target.py",
                    interpreter=str(fake_launcher),
                )
                plan = _plan(case_root, command=command, ncu_path=fake_ncu)
            result = _run_clock_owned_capture(plan, os.environ.copy(), {})
            assert result.returncode == 0

    assert json.loads(marker.read_text(encoding="utf-8"))["SIGTERM"] == "default"


def test_torchrun_cleanup_reaps_only_late_rank_from_same_launch(tmp_path: Path) -> None:
    owner_marker = f"opus-12b-{uuid.uuid4().hex}"
    broad_owner = {
        "AISP_BENCHMARK_OWNER_RUN_ID": "shared-run",
        "AISP_BENCHMARK_OWNER_PID": str(os.getpid()),
    }
    shared_environment = dict(
        os.environ,
        **broad_owner,
        **{_TORCHRUN_OWNER_ENV: owner_marker},
    )
    preexisting = subprocess.Popen(
        [sys.executable, "-c", "import signal; signal.pause()"],
        env=shared_environment,
        start_new_session=True,
    )
    launcher = None
    unrelated = None
    owned_child_pid = None
    try:
        preexisting_started = psutil.Process(preexisting.pid).create_time()
        time.sleep(0.05)
        ready_path = tmp_path / "launcher.ready"
        child_path = tmp_path / "late-rank.json"
        child_code = (
            "import json,os,signal,time; from pathlib import Path; import psutil; "
            "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            f"Path({str(child_path)!r}).write_text(json.dumps({{'pid': os.getpid(), 'created': psutil.Process().create_time()}})); "
            "time.sleep(60)"
        )
        launcher_code = "\n".join(
            (
                "import os, signal, subprocess, sys, time",
                "from pathlib import Path",
                f"ready = Path({str(ready_path)!r})",
                f"child_path = Path({str(child_path)!r})",
                "def stop(_signum, _frame):",
                f"    child = subprocess.Popen([sys.executable, '-c', {child_code!r}], env=os.environ.copy(), start_new_session=True)",
                "    deadline = time.monotonic() + 2.0",
                "    while not child_path.exists() and time.monotonic() < deadline:",
                "        time.sleep(0.01)",
                "    raise SystemExit(0)",
                "signal.signal(signal.SIGTERM, stop)",
                "ready.write_text('ready')",
                "signal.pause()",
            )
        )
        launcher = subprocess.Popen(
            [sys.executable, "-c", launcher_code],
            env=shared_environment,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        _wait_for_path(ready_path)
        launcher_started = psutil.Process(launcher.pid).create_time()
        assert preexisting_started < launcher_started

        unrelated_environment = dict(shared_environment)
        unrelated_environment[_TORCHRUN_OWNER_ENV] = f"unrelated-{uuid.uuid4().hex}"
        unrelated = subprocess.Popen(
            [sys.executable, "-c", "import signal; signal.pause()"],
            env=unrelated_environment,
            start_new_session=True,
        )

        errors = _terminate_torchrun(launcher, grace_seconds=0.2)
        _wait_for_path(child_path)
        owned_child_pid = int(json.loads(child_path.read_text(encoding="utf-8"))["pid"])
        _wait_until_not_live(owned_child_pid)

        assert errors == []
        assert not _process_is_live(owned_child_pid)
        assert _process_is_live(preexisting.pid)
        assert _process_is_live(unrelated.pid)
    finally:
        if owned_child_pid is not None:
            with suppress(ProcessLookupError):
                os.kill(owned_child_pid, signal.SIGKILL)
        if launcher is not None:
            _stop_process(launcher)
        if unrelated is not None:
            _stop_process(unrelated)
        _stop_process(preexisting)


def test_cleanup_process_group_does_not_spend_grace_on_zombie_leader() -> None:
    process = subprocess.Popen(
        [sys.executable, "-c", "import os; os._exit(0)"],
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 5.0
        while psutil.Process(process.pid).status() != psutil.STATUS_ZOMBIE:
            assert time.monotonic() < deadline
            time.sleep(0.01)

        started = time.monotonic()
        _cleanup_process_group(process.pid, grace_seconds=1.0)
        elapsed = time.monotonic() - started

        assert elapsed < 0.3
    finally:
        process.wait(timeout=5)


def test_cleanup_process_group_keeps_grace_for_live_group_member(tmp_path: Path) -> None:
    child_path = tmp_path / "group-child.pid"
    child_code = (
        "import os,signal,time; from pathlib import Path; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        f"Path({str(child_path)!r}).write_text(str(os.getpid())); time.sleep(60)"
    )
    launcher_code = "\n".join(
        (
            "import os, subprocess, sys, time",
            "from pathlib import Path",
            f"child_path = Path({str(child_path)!r})",
            f"child = subprocess.Popen([sys.executable, '-c', {child_code!r}])",
            "deadline = time.monotonic() + 2.0",
            "while not child_path.exists() and time.monotonic() < deadline:",
            "    time.sleep(0.01)",
            "os._exit(0)",
        )
    )
    process = subprocess.Popen(
        [sys.executable, "-c", launcher_code],
        start_new_session=True,
    )
    child_pid = None
    try:
        _wait_for_path(child_path)
        child_pid = int(child_path.read_text(encoding="utf-8"))
        deadline = time.monotonic() + 5.0
        while psutil.Process(process.pid).status() != psutil.STATUS_ZOMBIE:
            assert time.monotonic() < deadline
            time.sleep(0.01)

        started = time.monotonic()
        _cleanup_process_group(process.pid, grace_seconds=0.4)
        elapsed = time.monotonic() - started
        _wait_until_not_live(child_pid)

        assert elapsed >= 0.3
        assert not _process_is_live(child_pid)
    finally:
        if child_pid is not None:
            with suppress(ProcessLookupError):
                os.kill(child_pid, signal.SIGKILL)
        process.wait(timeout=5)
