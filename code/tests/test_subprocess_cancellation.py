"""Cancel real CPU child processes through the profiler and harness owners."""

import contextlib
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import psutil
import pytest
from tests.signal_test_utils import reset_child_signals_preexec

CODE_ROOT = Path(__file__).resolve().parents[1]

WAITING_CHILD = """
import json
import os
import signal
import socket
import subprocess
import sys

connection = socket.socket(socket.AF_UNIX)
connection.connect(os.environ["AISP_CANCEL_TEST_SOCKET"])

def shutdown(signum, frame):
    os.write(1, b"owned child stopped\\n")
    os.write(2, b"owned child stderr stopped\\n")
    if os.environ.get("AISP_CANCEL_TEST_PY_STDOUT"):
        print("owned child Python stdout stopped", end="")
    connection.close()
    raise SystemExit(0)

signal.signal(signal.SIGINT, shutdown)
signal.signal(signal.SIGTERM, shutdown)
os.write(1, b"owned child ready\\n")
os.write(2, b"owned child stderr ready\\n")
if os.environ.get("AISP_CANCEL_TEST_PY_STDOUT"):
    print("owned child Python stdout ready", flush=True)
detached_pid = None
if os.environ.get("AISP_CANCEL_TEST_DETACHED"):
    detached_pid = subprocess.Popen(
        [sys.executable, "-c", "import signal; signal.pause()"],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        start_new_session=True,
    ).pid
connection.sendall(json.dumps({
    "pid": os.getpid(), "pgid": os.getpgrp(), "detached_pid": detached_pid,
}).encode())
signal.pause()
"""


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX signals and process groups")
@pytest.mark.parametrize(
    ("interrupt_signal", "e2e_abort", "expected_exit", "expected_message"),
    [
        (signal.SIGINT, False, 130, "cancellation"),
        (signal.SIGALRM, False, 124, "suite deadline"),
        (signal.SIGTERM, False, 143, "termination"),
        (signal.SIGHUP, False, 129, "termination"),
        (signal.SIGHUP, True, 129, "e2e abort"),
    ],
)
@pytest.mark.parametrize(
    "owner", ["captured_profiler", "streamed_profiler", "nsys", "isolated"],
)
def test_process_interrupt_reaps_owned_child_and_retains_logs(
    tmp_path: Path, owner: str, interrupt_signal: int, e2e_abort: bool,
    expected_exit: int, expected_message: str,
) -> None:
    child = tmp_path / "waiting_child.py"
    child.write_text(textwrap.dedent(WAITING_CHILD), encoding="utf-8")
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(CODE_ROOT)
    if owner != "isolated" and interrupt_signal == signal.SIGHUP:
        environment["AISP_CANCEL_TEST_DETACHED"] = "1"

    if owner.endswith("profiler"):
        capture_output = owner == "captured_profiler"
        invocation = f"""
from core.harness.run_benchmarks import _run_profile_subprocess
_run_profile_subprocess(
    command=[sys.executable, {str(child)!r}],
    cwd=Path({str(tmp_path)!r}), env=dict(os.environ), timeout_seconds=None,
    log_base=artifacts / "capture", terminate_reason="owned-cancellation-test",
    capture_output={capture_output!r},
    timeout_collect_error_message="unused timeout path", wait_error_message="wait failed",
)
"""
        stdout_log = artifacts / "capture.stdout.log"
        stderr_log = artifacts / "capture.stderr.log"
        receipt = artifacts / "capture.command.json"
    elif owner == "nsys":
        executable = tmp_path / "nsys"
        executable.write_text(
            f"#!{sys.executable}\n"
            "import runpy, sys\n"
            "if '--version' in sys.argv:\n"
            "    print('CPU cancellation fixture')\n"
            "    raise SystemExit(0)\n"
            f"runpy.run_path({str(child)!r}, run_name='__main__')\n",
            encoding="utf-8",
        )
        executable.chmod(0o755)
        environment["PATH"] = str(tmp_path) + os.pathsep + environment.get("PATH", "")
        invocation = """
from core.profiling.nsight_automation import NsightAutomation
automation = NsightAutomation(artifacts)
automation.profile_nsys(
    command=[sys.executable, "-c", "raise AssertionError('capture must be cancelled')"],
    output_name="capture", trace_cuda=False, trace_nvtx=False, trace_osrt=False,
    timeout_seconds=None, sanitize_python_startup=False,
)
"""
        stdout_log = artifacts / "capture.stdout.log"
        stderr_log = artifacts / "capture.stderr.log"
        receipt = artifacts / "capture.command.json"
    else:
        environment["AISP_CANCEL_TEST_PY_STDOUT"] = "1"
        fixture = tmp_path / "cancellation_benchmark.py"
        fixture.write_text(
            "import os\n"
            "if str(os.getpid()) != os.environ['AISP_CANCEL_TEST_OWNER_PID']:\n"
            "    import runpy\n"
            f"    runpy.run_path({str(child)!r}, run_name='__main__')\n"
            "from core.harness.benchmark_harness import BaseBenchmark\n"
            "class CancellationBenchmark(BaseBenchmark):\n"
            "    allow_cpu = True\n"
            "    def benchmark_fn(self):\n"
            "        raise AssertionError('benchmark must be cancelled before execution')\n",
            encoding="utf-8",
        )
        invocation = f"""
import importlib.util
import torch
from core.harness.benchmark_harness import BenchmarkConfig, BenchmarkHarness
os.environ["AISP_CANCEL_TEST_OWNER_PID"] = str(os.getpid())
spec = importlib.util.spec_from_file_location("cancellation_benchmark", {str(fixture)!r})
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
config = BenchmarkConfig(device=torch.device("cpu"), subprocess_stderr_dir=str(artifacts))
harness = BenchmarkHarness(config=config)
harness._benchmark_with_subprocess(module.CancellationBenchmark(), config)
"""
        stdout_log = artifacts / "CancellationBenchmark_subprocess.stdout.log"
        stderr_log = artifacts / "CancellationBenchmark_subprocess.stderr.log"
        receipt = None

    worker = tmp_path / "worker.py"
    worker.write_text(
        "import os, signal, sys\nfrom pathlib import Path\n"
        "from core.benchmark.bench_commands import _apply_suite_timeout\n"
        "from core.benchmark.e2e_sweep import _E2EAbort\n"
        "from core.harness.suite_deadline import SuiteDeadlineExceeded\n"
        f"artifacts = Path({str(artifacts)!r})\n"
        f"restore_alarm = _apply_suite_timeout({60 if interrupt_signal == signal.SIGALRM else None})\n"
        "signal.alarm(0)  # The test delivers its alarm once the child reports readiness.\n"
        "def stop_e2e(signum, _frame):\n"
        "    raise _E2EAbort(signal.Signals(signum).name)\n"
        f"if {e2e_abort!r}:\n"
        f"    signal.signal({int(interrupt_signal)}, stop_e2e)\n"
        "try:\n"
        + textwrap.indent(textwrap.dedent(invocation).strip(), "    ")
        + "\nexcept KeyboardInterrupt:\n"
        "    print('owner propagated cancellation', flush=True)\n"
        "    raise SystemExit(130)\n"
        "except SuiteDeadlineExceeded:\n"
        "    print('owner propagated suite deadline', flush=True)\n"
        "    raise SystemExit(124)\n"
        "except SystemExit:\n"
        "    print('owner propagated termination', flush=True)\n"
        "    raise\n"
        "except _E2EAbort:\n"
        "    print('owner propagated e2e abort', flush=True)\n"
        f"    raise SystemExit(128 + {int(interrupt_signal)})\n"
        "finally:\n"
        "    restore_alarm()\n"
        "raise AssertionError('owner did not propagate cancellation')\n",
        encoding="utf-8",
    )

    with tempfile.TemporaryDirectory(prefix="aisp-cancel-", dir="/tmp") as socket_directory:
        socket_path = str(Path(socket_directory) / "ready.sock")
        environment["AISP_CANCEL_TEST_SOCKET"] = socket_path
        with socket.socket(socket.AF_UNIX) as server:
            server.bind(socket_path)
            server.listen(1)
            process = subprocess.Popen(
                [sys.executable, str(worker)], cwd=CODE_ROOT, env=environment,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                start_new_session=True,
                preexec_fn=reset_child_signals_preexec(),
            )
            connection = None
            child_pid = None
            detached = None
            try:
                connection, _ = server.accept()
                ready = json.loads(connection.recv(4096))
                child_pid = ready["pid"]
                if ready["detached_pid"] is not None:
                    detached = psutil.Process(ready["detached_pid"])
                    assert os.getpgid(detached.pid) == detached.pid
                assert ready["pgid"] == child_pid
                os.kill(process.pid, interrupt_signal)
                stdout, stderr = process.communicate()

                assert process.returncode == expected_exit, stdout + stderr
                assert f"owner propagated {expected_message}" in stdout
                with pytest.raises(ProcessLookupError):
                    os.kill(child_pid, 0)
                if detached is not None:
                    assert not detached.is_running() or detached.status() == psutil.STATUS_ZOMBIE
                assert "owned child ready" in stdout_log.read_text()
                assert "owned child stopped" in stdout_log.read_text()
                assert "owned child stderr ready" in stderr_log.read_text()
                assert "owned child stderr stopped" in stderr_log.read_text()
                if owner.startswith("isolated"):
                    assert "owned child Python stdout ready" in stdout_log.read_text()
                    assert "owned child Python stdout stopped" in stdout_log.read_text()
                if receipt is not None:
                    record = json.loads(receipt.read_text())
                    assert record["status"] == "cancelled"
                    assert record.get("command") or record.get("cmd")
                assert not list(artifacts.glob("*.nsys-rep"))
            finally:
                if detached is not None:
                    with contextlib.suppress(psutil.NoSuchProcess):
                        detached.kill()
                if child_pid is not None:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(child_pid, signal.SIGTERM)
                if connection is not None:
                    connection.recv(4096)
                    connection.close()
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.communicate()
