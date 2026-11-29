"""Verify that optional Nsight metrics preserve benchmark cancellation."""

from __future__ import annotations

import os
import signal
import subprocess
import sys

import pytest

from core.profiling import extract_nsys_summary, metrics_extractor
from core.utils.cooperative_subprocess import PROCESS_TERMINATION_SIGNALS, unwind_on_process_termination


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX process groups")
def test_nsys_stats_job_is_killed_at_its_existing_deadline(tmp_path):
    marker = tmp_path / "term-handler"
    child_script = (
        "import signal\n"
        "from pathlib import Path\n"
        "def terminate(*_):\n"
        f"    Path({str(marker)!r}).touch()\n"
        "    raise SystemExit(7)\n"
        "signal.signal(signal.SIGTERM, terminate)\n"
        "print('stats started', flush=True)\n"
        "signal.pause()\n"
    )

    with pytest.raises(subprocess.TimeoutExpired) as timeout:
        extract_nsys_summary.run_nsys_stats([sys.executable, "-c", child_script], timeout=1)
    assert timeout.value.stdout.strip() == "stats started"
    assert not marker.exists()


@pytest.mark.parametrize("signum", PROCESS_TERMINATION_SIGNALS, ids=lambda signum: signum.name)
def test_nvtx_harvest_does_not_swallow_termination(monkeypatch, tmp_path, signum):
    report = tmp_path / "capture.nsys-rep"
    report.touch()
    monkeypatch.setenv("PATH", str(tmp_path))

    def interrupt(_report):
        signal.raise_signal(signum)
        pytest.fail("The termination handler was not active during stats extraction")

    monkeypatch.setattr(extract_nsys_summary, "harvest", interrupt)
    with unwind_on_process_termination():
        with pytest.raises(SystemExit) as error:
            metrics_extractor.extract_nsys_metrics(report)
    assert error.value.code == 128 + signum


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX process groups")
@pytest.mark.parametrize("phase", ["cuda_gpu_sum", "nvtx_sum"])
@pytest.mark.parametrize("signum", PROCESS_TERMINATION_SIGNALS, ids=lambda signum: signum.name)
def test_live_nsys_stats_is_reaped_before_coordinator_exit(tmp_path, phase, signum):
    import contextlib
    from pathlib import Path
    import socket
    import tempfile

    from tests.test_trace_replay_launcher_cancellation import _ready_or_exit

    report = tmp_path / "capture.nsys-rep"
    report.touch()
    term_handler_ran = tmp_path / "term-handler"
    fake_nsys = tmp_path / "nsys"
    fake_nsys.write_text(
        f"#!{sys.executable}\n"
        "import json, os, signal, socket, sys\n"
        "from pathlib import Path\n"
        "if os.environ['AISP_STATS_TEST_PHASE'] not in sys.argv:\n"
        "    sys.exit(0)\n"
        "def terminate(*_):\n"
        f"    Path({str(term_handler_ran)!r}).touch()\n"
        "    raise SystemExit(7)\n"
        "signal.signal(signal.SIGTERM, terminate)\n"
        "with socket.socket(socket.AF_UNIX) as client:\n"
        "    client.connect(os.environ['AISP_STATS_TEST_SOCKET'])\n"
        "    client.sendall((json.dumps({'pid': os.getpid(), 'pgid': os.getpgrp()}) + '\\n').encode())\n"
        "    signal.pause()\n",
        encoding="utf-8",
    )
    fake_nsys.chmod(0o755)
    coordinator = (
        "from pathlib import Path\n"
        "from core.profiling.metrics_extractor import extract_nsys_metrics\n"
        "from core.utils.cooperative_subprocess import unwind_on_process_termination\n"
        "import sys\n"
        "with unwind_on_process_termination():\n"
        "    extract_nsys_metrics(Path(sys.argv[1]))\n"
    )
    code_root = Path(__file__).resolve().parents[1]
    env = {
        **os.environ,
        "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
        "PYTHONPATH": str(code_root),
        "AISP_STATS_TEST_PHASE": phase,
    }
    child_pid = None
    with tempfile.TemporaryDirectory(prefix="nsys-metrics-", dir="/tmp") as directory:
        env["AISP_STATS_TEST_SOCKET"] = str(Path(directory) / "ready.sock")
        with socket.socket(socket.AF_UNIX) as server:
            server.bind(env["AISP_STATS_TEST_SOCKET"])
            server.listen(1)
            process = subprocess.Popen(
                [sys.executable, "-c", coordinator, str(report)],
                cwd=code_root, env=env, text=True, start_new_session=True,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )
            try:
                ready = _ready_or_exit(server, process)
                child_pid = ready["pid"]
                assert ready["pgid"] == child_pid
                os.kill(process.pid, signum)
                stdout, stderr = process.communicate()
                assert process.returncode == 128 + signum, (stdout, stderr)
                assert not term_handler_ran.exists()
                with pytest.raises(ProcessLookupError):
                    os.kill(child_pid, 0)
                child_pid = None
            finally:
                if child_pid is not None:
                    with contextlib.suppress(ProcessLookupError):
                        os.kill(child_pid, signal.SIGTERM)
                if process.poll() is None:
                    process.terminate()
                    process.communicate()
