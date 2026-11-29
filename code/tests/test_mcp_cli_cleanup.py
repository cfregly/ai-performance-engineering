"""Exercise explicit MCP timeouts with a live, cooperatively managed child."""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from core.jobs.job_store import JobStore
from mcp import mcp_server


@pytest.mark.skipif(os.name != "posix", reason="Cooperative cancellation uses POSIX signals")
@pytest.mark.parametrize("launcher", ["_run_bench_cli", "_run_cli"])
def test_mcp_cli_timeout_keeps_cleanup_streams_and_results(monkeypatch, tmp_path, launcher):
    script = tmp_path / "coordinator.py"
    state = tmp_path / "device-state.txt"
    results = tmp_path / "benchmark_test_results.json"
    script.write_text(
        """
from pathlib import Path
import signal
import sys

from core.utils.cooperative_subprocess import unwind_on_process_termination

state, results = map(Path, sys.argv[1:3])

with unwind_on_process_termination():
    state.write_text("changed")
    print("coordinator ready", flush=True)
    try:
        signal.pause()
    finally:
        state.write_text("restored")
        results.write_text('{"interrupted": true}')
        print(f"Partial results saved to {results}", file=sys.stderr, flush=True)
        print("coordinator restored state", file=sys.stderr, flush=True)
""",
        encoding="utf-8",
    )
    spawn = subprocess.Popen
    head, module = (
        ("bench", "core.benchmark.bench_commands") if launcher == "_run_bench_cli" else ("aisp", "cli.aisp")
    )

    def spawn_fixture(args, *positional, **kwargs):
        assert args == [sys.executable, "-m", module, head]
        return spawn([sys.executable, str(script), str(state), str(results)], *positional, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", spawn_fixture)
    result = getattr(mcp_server, launcher)([head], timeout=1)
    assert result["timeout_hit"] is True
    assert result["returncode"] == 124
    assert state.read_text() == "restored"
    assert "coordinator ready" in result["stdout"]
    assert "coordinator restored state" in result["stderr"]
    assert mcp_server._extract_bench_results_json(result) == results
    assert json.loads(results.read_text()) == {"interrupted": True}
    assert result["process_returncode"] == 143


@pytest.mark.skipif(os.name != "posix", reason="Cooperative cancellation uses POSIX signals")
def test_async_job_publishes_deadline_while_owner_cleanup_is_pending(monkeypatch, tmp_path):
    script = tmp_path / "deadline_owner.py"
    script.write_text(
        "import signal, socket, sys\n"
        "connection = socket.socket(socket.AF_UNIX)\n"
        "connection.connect(sys.argv[1])\n"
        "def cleanup(signum, frame):\n"
        "    connection.sendall(b'cleanup-pending\\n')\n"
        "    connection.recv(1)\n"
        "    raise SystemExit(23)\n"
        "signal.signal(signal.SIGTERM, cleanup)\n"
        "connection.sendall(b'ready\\n')\n"
        "signal.pause()\n",
        encoding="utf-8",
    )
    store = JobStore(max_workers=1, ttl_seconds=60, max_entries=10, cleanup_interval_seconds=0)
    monkeypatch.setattr(mcp_server, "JOB_STORE", store)

    with tempfile.TemporaryDirectory(prefix="aisp-mcp-deadline-", dir="/tmp") as socket_dir:
        socket_path = str(Path(socket_dir) / "owner.sock")
        with socket.socket(socket.AF_UNIX) as server:
            server.bind(socket_path)
            server.listen(1)
            ticket = store.queue_job(
                "deadline-owner",
                lambda: mcp_server._run_cooperative_cli(
                    [sys.executable, str(script), socket_path],
                    1,
                ),
            )
            connection, _ = server.accept()
            with connection:
                stream = connection.makefile("rb")
                assert stream.readline() == b"ready\n"
                assert stream.readline() == b"cleanup-pending\n"

                pending = store.get_status(ticket["job_id"])
                assert pending is not None
                assert pending["status"] == "running"
                assert pending["deadline"] == {
                    "timeout_seconds": 1,
                    "signal": signal.SIGTERM.name,
                    "reached_at": pending["deadline"]["reached_at"],
                    "reached": True,
                    "cleanup_status": "waiting_for_owner_cleanup",
                }
                with store._lock:
                    future = store._futures[ticket["job_id"]]
                connection.sendall(b"x")
                future.result()

    completed = store.get_status(ticket["job_id"])
    assert completed is not None
    assert completed["status"] == "error"
    assert completed["deadline"]["cleanup_status"] == "completed"
