"""Exercise profiler and elastic-rank shutdown with real local processes."""

from __future__ import annotations

import importlib.util
import json
import os
import signal
import subprocess
import sys
import textwrap
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

import psutil
import pytest
import torch

from core.benchmark.cuda_binary_benchmark import _run_subprocess_capture
from core.harness.benchmark_harness import (
    BenchmarkConfig,
    BenchmarkHarness,
    ExecutionMode,
    _cleanup_process_group,
    _live_process_group_members,
    _terminate_torchrun,
)
from core.harness.run_benchmarks import _run_profile_subprocess
from core.profiling.ncu_torchrun_capture import (
    _run_all_matching_report_import,
    _run_clock_owned_capture,
)
from core.profiling.nsight_automation import NsightAutomation
from core.utils.launch_ownership import mark_launch_environment, reap_remaining_launch_processes
from tests.test_ncu_torchrun_capture import _application_plan, _plan, _torchrun_command
from tests.test_torchrun_reported_timing import _CpuTorchrunTarget, _cpu_harness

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


def test_torchrun_cleanup_reaps_only_late_rank_from_same_launch(tmp_path: Path, monkeypatch) -> None:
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
        env={**shared_environment, _TORCHRUN_OWNER_ENV: uuid.uuid4().hex},
        start_new_session=True,
    )
    launcher = None
    unrelated = None
    owned_child_pid = None
    try:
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
        unrelated_environment = dict(shared_environment)
        unrelated_environment[_TORCHRUN_OWNER_ENV] = f"unrelated-{uuid.uuid4().hex}"
        unrelated = subprocess.Popen(
            [sys.executable, "-c", "import signal; signal.pause()"],
            env=unrelated_environment,
            start_new_session=True,
        )

        original_create_time = psutil.Process.create_time

        def skewed_create_time(process):
            value = original_create_time(process)
            return value + 1.0 if process.pid == launcher.pid else value

        monkeypatch.setattr(psutil.Process, "create_time", skewed_create_time)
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


def test_a_vanished_pid_does_not_make_the_process_group_scan_incomplete(monkeypatch) -> None:
    from types import SimpleNamespace

    def vanished(_pid):
        raise ProcessLookupError

    monkeypatch.setattr(psutil, "process_iter", lambda _attrs: [SimpleNamespace(pid=42)])
    monkeypatch.setattr(os, "getpgid", vanished)
    assert _live_process_group_members(42) == ([], True)


@pytest.mark.parametrize("launcher", ["native", "profiler", "nsys", "torchrun", "isolated", "isolated-direct"])
def test_launcher_accounts_for_descendants_on_normal_exit(tmp_path: Path, launcher: str, monkeypatch) -> None:
    child_path = tmp_path / "detached.pid"
    owner_code = (
        "import subprocess, sys\n"
        "from pathlib import Path\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import signal; signal.pause()'], "
        "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, "
        "start_new_session=True)\n"
        f"Path({str(child_path)!r}).write_text(str(child.pid))\n"
        "print('launcher completed', flush=True)\n"
    )
    command = [sys.executable, "-c", owner_code]
    try:
        if launcher == "native":
            with pytest.raises(RuntimeError, match="left live owned") as failure:
                _run_subprocess_capture(command, cwd=tmp_path, timeout=None)
            receipt = failure.value.native_subprocess_receipt
            assert receipt.returncode == 0
            assert "launcher completed" in receipt.stdout
        elif launcher == "profiler":
            result = _run_profile_subprocess(
                command=command,
                cwd=tmp_path,
                env=os.environ.copy(),
                timeout_seconds=None,
                log_base=tmp_path / "capture",
                terminate_reason="profiler fixture",
                capture_output=True,
                timeout_collect_error_message="unexpected timeout",
                wait_error_message="unexpected wait error",
            )
            assert result.process.returncode == 0
            assert "left live owned" in (result.failure_warning or "")
            assert "launcher completed" in result.stdout_log.read_text()
        elif launcher == "nsys":
            nsys = tmp_path / "nsys"
            nsys.write_text(
                f"#!{sys.executable}\n"
                "import sys\n"
                "if sys.argv[1:] == ['--version']:\n"
                "    print('Nsight Systems fixture')\n"
                "    raise SystemExit(0)\n"
                + owner_code
                + 'Path(sys.argv[sys.argv.index("--output") + 1]).write_bytes(b"captured report")\n',
            )
            nsys.chmod(0o700)
            monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
            automation = NsightAutomation(tmp_path / "artifacts")
            report = automation.profile_nsys(
                command=[sys.executable, "-c", "raise AssertionError('fixture must not run')"],
                output_name="capture",
                trace_cuda=False,
                trace_nvtx=False,
                trace_osrt=False,
                sanitize_python_startup=False,
            )
            assert report is None
            assert automation.last_run["returncode"] == 0
            assert "left live owned" in (automation.last_error or "")
            assert "launcher completed" in automation.last_run["stdout"]
        elif launcher == "torchrun":
            script = tmp_path / "worker.py"
            script.write_text(
                owner_code
                + "from time import perf_counter_ns\n"
                + "start = perf_counter_ns()\n"
                + "assert sum(index * index for index in range(1000)) > 0\n"
                + 'print(f"rank0 time_per_iter_ms: {(perf_counter_ns() - start) / 1e6}", flush=True)\n',
            )
            harness, config = _cpu_harness(iterations=1)
            result = harness._benchmark_with_torchrun(
                _CpuTorchrunTarget(script, timing_iterations_per_sample=1), config,
            )
            assert any("left live owned" in error for error in result.errors)
        else:
            script = tmp_path / "worker.py"
            teardown_code = (
                textwrap.indent(owner_code, "        ") if launcher == "isolated-direct"
                else f"        subprocess.run([sys.executable, '-c', {owner_code!r}], check=True)\n"
            )
            script.write_text(
                "import subprocess\n"
                "import sys\n"
                "import torch\n"
                "from core.harness.benchmark_harness import BaseBenchmark\n"
                "class DetachedChildBenchmark(BaseBenchmark):\n"
                "    allow_cpu = True\n"
                "    def setup(self):\n"
                "        self.input = torch.arange(16, dtype=torch.float32)\n"
                "    def benchmark_fn(self):\n"
                "        self.output = self.input * 2\n"
                "    def get_verify_inputs(self):\n"
                '        return {"input": self.input}\n'
                "    def get_verify_output(self):\n"
                "        return self.output\n"
                "    def get_input_signature(self):\n"
                '        return {"shape": tuple(self.input.shape), "dtype": str(self.input.dtype)}\n'
                "    def get_output_tolerance(self):\n"
                "        return (0.0, 0.0)\n"
                "    def teardown(self):\n"
                + teardown_code,
            )
            spec = importlib.util.spec_from_file_location("detached_child_benchmark", script)
            assert spec and spec.loader
            module = importlib.util.module_from_spec(spec)
            monkeypatch.setitem(sys.modules, spec.name, module)
            spec.loader.exec_module(module)
            config = BenchmarkConfig(
                device=torch.device("cpu"),
                iterations=1,
                warmup=5,
                execution_mode=ExecutionMode.SUBPROCESS,
                validity_profile="portable",
                enforce_environment_validation=False,
                enable_profiling=False,
                enable_memory_tracking=False,
            )
            result = BenchmarkHarness(config=config).benchmark(module.DetachedChildBenchmark())
            if launcher == "isolated-direct":
                child_pid = int(child_path.read_text())
                assert result.errors == []
                receipt = json.loads(result.model_dump_json())["worker_exit_cleanup"]
                assert receipt["live_descendant_pids"] == [child_pid]
                assert receipt["process_names"].get(str(child_pid))
                assert receipt["errors"] == []
            else:
                assert any("left live owned" in error for error in result.errors)
        assert not _process_is_live(int(child_path.read_text()))
    finally:
        if child_path.exists():
            child_pid = int(child_path.read_text())
            if _process_is_live(child_pid):
                with suppress(ProcessLookupError):
                    os.kill(child_pid, signal.SIGKILL)


def test_enclosing_launch_still_owns_children_with_a_nested_marker() -> None:
    env = os.environ.copy()
    enclosing = mark_launch_environment(env)
    nested = mark_launch_environment(env)
    assert enclosing != nested
    child = subprocess.Popen(
        [sys.executable, "-c", "import signal; signal.pause()"],
        env=env,
        start_new_session=True,
    )
    try:
        cleanup_errors = reap_remaining_launch_processes(enclosing, owner_label="test launcher")
        assert str(child.pid) in cleanup_errors[0]
        assert child.wait() == -signal.SIGTERM
    finally:
        _stop_process(child)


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
