from __future__ import annotations

import contextlib
import json
import os
import selectors
import signal
import socket
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import pytest

from core.utils import cooperative_subprocess
from core.utils.cooperative_subprocess import CooperativeProcessInterrupted
from core.jobs.job_store import JobStore
from mcp import mcp_server
from tests.signal_test_utils import reset_child_signals_preexec


CODE_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM, signal.SIGHUP])
def test_owner_cleanup_signal_preserves_cooperative_interrupt(signum: signal.Signals) -> None:
    interruption = CooperativeProcessInterrupted(
        {"cancellation": {"received_signal": signum.name}}
    )

    assert mcp_server._owner_cleanup_signal(interruption) == signum


def test_shutdown_snapshot_prevents_profiler_child_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = JobStore(max_workers=1, ttl_seconds=60, max_entries=10, cleanup_interval_seconds=0)
    starting_callback_entered = threading.Event()
    allow_owner_registration = threading.Event()
    spawned = threading.Event()

    def reject_spawn(*_args, **_kwargs):
        spawned.set()
        raise AssertionError("profiler child must not start after owner shutdown")

    def publish(state: str, details: dict[str, object]) -> None:
        if state == "starting":
            starting_callback_entered.set()
            allow_owner_registration.wait()
        mcp_server._publish_job_owner_state(state, details)

    def runner():
        return cooperative_subprocess.run_cooperative_process(
            ["profiler-child-must-not-start"],
            cancellation_signal=None,
            state_callback=publish,
        )

    monkeypatch.setattr(mcp_server, "JOB_STORE", store)
    monkeypatch.setattr(cooperative_subprocess.subprocess, "Popen", reject_spawn)
    ticket = store.queue_job("profile_nsys", runner, job_id="profile-startup-race")
    starting_callback_entered.wait()

    cleanup = threading.Thread(
        target=store.wait_for_owner_cleanup,
        args=(signal.SIGTERM,),
        kwargs={"reason": "test MCP owner stopped"},
    )
    cleanup.start()
    store.shutdown_event.wait()
    allow_owner_registration.set()
    cleanup.join()

    record = store.get_status(ticket["job_id"])
    assert record is not None
    assert not spawned.is_set()
    assert record["status"] == "error"
    assert record["owner_process"]["launch_skipped"] is True
    assert record["owner_process"]["cleanup_status"] == "not_started"
    assert record["cancellation"]["signal"] == signal.SIGTERM.name
    assert record["cancellation"]["cleanup_status"] == "not_started"


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX process sessions")
def test_clean_stdio_eof_waits_for_async_owner_without_cancelling(tmp_path: Path) -> None:
    marker = tmp_path / "owner-disposition.txt"
    status_receipt = tmp_path / "job-status.json"
    fixture = tmp_path / "async_owner.py"
    fixture.write_text(
        "import json, os, signal, socket, time\n"
        "from pathlib import Path\n"
        "connection = socket.socket(socket.AF_UNIX)\n"
        "connection.connect(os.environ['AISP_MCP_CUSTODY_SOCKET'])\n"
        "def cancel(signum, frame):\n"
        "    Path(os.environ['AISP_MCP_CUSTODY_MARKER']).write_text('cancelled')\n"
        "    raise SystemExit(23)\n"
        "for signum in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM):\n"
        "    signal.signal(signum, cancel)\n"
        "connection.sendall((json.dumps({'pid': os.getpid()}) + '\\n').encode())\n"
        "time.sleep(0.55)\n"
        "Path(os.environ['AISP_MCP_CUSTODY_MARKER']).write_text('completed')\n",
        encoding="utf-8",
    )
    owner = (
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "from mcp import mcp_server\n"
        "command = [sys.executable, os.environ['AISP_MCP_CUSTODY_FIXTURE']]\n"
        "mcp_server._queue_job(\n"
        "    'async-eof-test',\n"
        "    lambda: mcp_server._run_cooperative_cli(command, None),\n"
        ")\n"
        "sys.argv = ['mcp_server', '--serve']\n"
        "mcp_server.main()\n"
        "records = mcp_server.JOB_STORE.list_jobs(tool='async-eof-test')\n"
        "Path(os.environ['AISP_MCP_CUSTODY_STATUS']).write_text(json.dumps(records))\n"
    )
    environment = os.environ.copy()
    environment.update(
        PYTHONPATH=str(CODE_ROOT),
        AISP_MCP_CUSTODY_FIXTURE=str(fixture),
        AISP_MCP_CUSTODY_MARKER=str(marker),
        AISP_MCP_CUSTODY_STATUS=str(status_receipt),
    )
    child_pid = None
    with tempfile.TemporaryDirectory(prefix="aisp-mcp-eof-", dir="/tmp") as socket_dir:
        environment["AISP_MCP_CUSTODY_SOCKET"] = str(Path(socket_dir) / "ready.sock")
        with socket.socket(socket.AF_UNIX) as server:
            server.bind(environment["AISP_MCP_CUSTODY_SOCKET"])
            server.listen(1)
            process = subprocess.Popen(
                [sys.executable, "-c", owner],
                cwd=CODE_ROOT,
                env=environment,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
                preexec_fn=reset_child_signals_preexec(),
            )
            try:
                assert process.stderr is not None
                startup = process.stderr.readline()
                assert "AISP MCP Server" in startup
                connection, _ = server.accept()
                with connection:
                    payload = b""
                    while not payload.endswith(b"\n"):
                        payload += connection.recv(4096)
                child_pid = int(json.loads(payload)["pid"])

                assert process.stdin is not None
                process.stdin.close()
                assert process.wait() == 0

                assert marker.read_text(encoding="utf-8") == "completed"
                records = json.loads(status_receipt.read_text(encoding="utf-8"))
                assert len(records) == 1
                assert records[0]["status"] == "completed"
                assert "cancellation" not in records[0]
                with pytest.raises(ProcessLookupError):
                    os.kill(child_pid, 0)
            finally:
                if child_pid is not None:
                    with contextlib.suppress(ProcessLookupError):
                        os.kill(child_pid, signal.SIGKILL)
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.communicate()


def test_owner_shutdown_stops_queue_idle_wait_before_profiler_launch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = JobStore(max_workers=1, ttl_seconds=60, max_entries=10, cleanup_interval_seconds=0)
    idle_observed = threading.Event()
    capture_started = threading.Event()

    def active_process_snapshot():
        idle_observed.set()
        return [{"pid": 999999, "ppid": 1, "cmd": "nsys profile fixture"}]

    monkeypatch.setattr(mcp_server, "JOB_STORE", store)
    monkeypatch.setattr(mcp_server, "_ensure_queue_artifacts", lambda: True)
    monkeypatch.setattr(mcp_server, "_append_queue_script", lambda _entry: None)
    monkeypatch.setattr(mcp_server, "_snapshot_processes", active_process_snapshot)
    monkeypatch.setattr(mcp_server, "fcntl", None)

    ticket = store.queue_job(
        "profile_nsys",
        lambda: mcp_server._run_with_queue(
            "profile_nsys",
            lambda: capture_started.set() or {"success": True},
            job_id="profile-queue-wait",
        ),
        job_id="profile-queue-wait",
    )
    idle_observed.wait()

    store.wait_for_owner_cleanup(signal.SIGTERM, reason="test MCP owner stopped")

    record = store.get_status(ticket["job_id"])
    assert record is not None
    assert not capture_started.is_set()
    assert record["status"] == "error"
    assert record["note"] == "Job did not launch because its owner was shutting down."
    assert record["cancellation"]["signal"] == signal.SIGTERM.name
    assert record["cancellation"]["cleanup_status"] == "not_started"


def test_owner_shutdown_stops_in_process_queue_lock_wait(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = JobStore(max_workers=1, ttl_seconds=60, max_entries=10, cleanup_interval_seconds=0)
    queue_wait_started = threading.Event()
    capture_started = threading.Event()

    def queued_runner():
        queue_wait_started.set()
        return mcp_server._run_with_queue(
            "profile_nsys",
            lambda: capture_started.set() or {"success": True},
            job_id="profile-in-process-queue-wait",
        )

    monkeypatch.setattr(mcp_server, "JOB_STORE", store)
    monkeypatch.setattr(mcp_server, "_ensure_queue_artifacts", lambda: True)
    monkeypatch.setattr(mcp_server, "_append_queue_script", lambda _entry: None)
    monkeypatch.setattr(mcp_server, "fcntl", None)

    mcp_server._QUEUE_LOCK.acquire()
    try:
        ticket = store.queue_job(
            "profile_nsys",
            queued_runner,
            job_id="profile-in-process-queue-wait",
        )
        queue_wait_started.wait()

        store.wait_for_owner_cleanup(signal.SIGTERM, reason="test MCP owner stopped")
    finally:
        mcp_server._QUEUE_LOCK.release()

    record = store.get_status(ticket["job_id"])
    assert record is not None
    assert not capture_started.is_set()
    assert record["status"] == "error"
    assert record["note"] == "Job did not launch because its owner was shutting down."
    assert record["cancellation"]["signal"] == signal.SIGTERM.name
    assert record["cancellation"]["cleanup_status"] == "not_started"


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX process sessions")
@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGHUP], ids=["SIGTERM", "SIGHUP"])
def test_sync_ncu_reaps_the_profiler_before_stdio_server_exits(
    tmp_path: Path, signum: signal.Signals,
) -> None:
    marker = tmp_path / "ncu-cleanup.txt"
    fake_ncu = tmp_path / "ncu"
    fake_ncu.write_text(
        f"#!{sys.executable}\n"
        "import json, os, signal, socket, sys\n"
        "from pathlib import Path\n"
        "if sys.argv[1:] == ['--version']:\n"
        "    print('Nsight Compute fixture')\n"
        "    raise SystemExit(0)\n"
        "if sys.argv[1:] == ['--list-sets']:\n"
        "    print('full Full metrics')\n"
        "    raise SystemExit(0)\n"
        "if '--export' not in sys.argv:\n"
        "    raise SystemExit(f'Unsupported fixture command: {sys.argv[1:]}')\n"
        "def restore(signum, frame):\n"
        "    Path(os.environ['AISP_NCU_MARKER']).write_text(signal.Signals(signum).name)\n"
        "    print('ncu cleanup stdout ' + 'x' * 131_072, flush=True)\n"
        "    print('ncu cleanup stderr', file=sys.stderr, flush=True)\n"
        "    raise SystemExit(23)\n"
        "for signum in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM):\n"
        "    signal.signal(signum, restore)\n"
        "with socket.socket(socket.AF_UNIX) as ready:\n"
        "    ready.connect(os.environ['AISP_NCU_READY'])\n"
        "    ready.sendall((json.dumps({'pid': os.getpid(), 'argv': sys.argv[1:]}) + '\\n').encode())\n"
        "signal.pause()\n",
        encoding="utf-8",
    )
    fake_ncu.chmod(0o755)
    owner = (
        "import os, sys\n"
        "from pathlib import Path\n"
        "from mcp import mcp_server\n"
        "queue_dir = Path(os.environ['AISP_NCU_QUEUE_DIR'])\n"
        "mcp_server._QUEUE_DIR = queue_dir\n"
        "mcp_server._QUEUE_SCRIPT_PATH = queue_dir / 'bench_queue.sh'\n"
        "mcp_server._QUEUE_LOG_PATH = queue_dir / 'queue.log'\n"
        "mcp_server._cuda_precheck = lambda: {'ok': True}\n"
        "mcp_server._snapshot_processes = lambda: []\n"
        "sys.argv = ['mcp_server', '--serve']\n"
        "mcp_server.main()\n"
    )
    request = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "profile_ncu",
            "arguments": {
                "command": [sys.executable, "-c", "raise SystemExit(0)"],
                "output_dir": str(tmp_path / "profiles"),
                "run_id": "sync-ncu-custody",
                "force_lineinfo": False,
            },
        },
    }
    child_pid = None
    with (
        tempfile.TemporaryDirectory(prefix="aisp-sync-ncu-", dir="/tmp") as socket_dir,
        socket.socket(socket.AF_UNIX) as ready,
        selectors.DefaultSelector() as events,
        (tmp_path / "server-stderr.log").open("w+", encoding="utf-8") as stderr,
    ):
        environment = os.environ.copy()
        environment.update(
            PATH=str(tmp_path) + os.pathsep + environment.get("PATH", ""),
            PYTHONPATH=str(CODE_ROOT),
            AISP_NCU_READY=str(Path(socket_dir) / "ready.sock"),
            AISP_NCU_MARKER=str(marker),
            AISP_NCU_QUEUE_DIR=str(tmp_path / "queue"),
        )
        ready.bind(environment["AISP_NCU_READY"])
        ready.listen(1)
        process = subprocess.Popen(
            [sys.executable, "-c", owner],
            cwd=CODE_ROOT,
            env=environment,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=stderr,
            text=True,
            start_new_session=True,
            preexec_fn=reset_child_signals_preexec(),
        )
        try:
            assert process.stdin is not None and process.stdout is not None
            events.register(ready, selectors.EVENT_READ)
            events.register(process.stdout, selectors.EVENT_READ)
            process.stdin.write(json.dumps(request) + "\n")
            process.stdin.flush()
            ready_events = [key.fileobj for key, _ in events.select()]
            if ready not in ready_events:
                line = process.stdout.readline()
                response = json.loads(line) if line else {}
                content = (response.get("result") or {}).get("content") or []
                problem = json.loads(content[0]["text"]) if content else response
                pytest.fail(f"Profiler did not launch: {problem.get('result') or problem.get('error')}")
            connection, _ = ready.accept()
            with connection, connection.makefile("r", encoding="utf-8") as ready_stream:
                capture = json.loads(ready_stream.readline())
            child_pid = int(capture["pid"])
            assert "--export" in capture["argv"]

            process.send_signal(signum)
            exit_code = process.wait()
            stderr.seek(0)
            server_log = stderr.read()
            assert exit_code == 128 + signum, server_log
            assert marker.exists(), f"Profiler did not receive {signum.name}"
            assert marker.read_text(encoding="utf-8") == signum.name
            event, = [
                json.loads(line) for line in server_log.splitlines()
                if line.startswith('{"event": "owned_process_interrupted"')
            ]
            receipt = json.loads(Path(event["receipt_path"]).read_text(encoding="utf-8"))
            assert "ncu cleanup stdout " + "x" * 131_072 in receipt["result"]["stdout"]
            assert "ncu cleanup stderr" in receipt["result"]["stderr"]
            assert receipt["result"]["returncode"] == 23
            assert receipt["result"]["cancellation"]["received_signal"] == signum.name
            assert "ncu cleanup stdout" not in server_log
            with pytest.raises(ProcessLookupError):
                os.kill(child_pid, 0)
            child_pid = None
        finally:
            if child_pid is not None:
                with contextlib.suppress(ProcessLookupError):
                    os.kill(child_pid, signal.SIGKILL)
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
            process.communicate()


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX process sessions")
def test_sync_sigterm_finalizes_async_nsys_with_original_shutdown_signal(
    tmp_path: Path,
) -> None:
    nsys_marker = tmp_path / "nsys-signal.txt"
    sync_marker = tmp_path / "sync-signal.txt"
    status_receipt = tmp_path / "job-status.json"
    fake_nsys = tmp_path / "nsys"
    fake_nsys.write_text(
        f"#!{sys.executable}\n"
        "import json, os, signal, socket, sys, time\n"
        "from pathlib import Path\n"
        "if sys.argv[1:] == ['--version']:\n"
        "    print('Nsight Systems fixture')\n"
        "    raise SystemExit(0)\n"
        "output = Path(sys.argv[sys.argv.index('--output') + 1])\n"
        "connection = socket.socket(socket.AF_UNIX)\n"
        "connection.connect(os.environ['AISP_NSYS_SOCKET'])\n"
        "def finalize(signum, frame):\n"
        "    Path(os.environ['AISP_NSYS_MARKER']).write_text(signal.Signals(signum).name)\n"
        "    time.sleep(0.55)\n"
        "    output.parent.mkdir(parents=True, exist_ok=True)\n"
        "    output.write_bytes(b'finalized nsys fixture report')\n"
        "    raise SystemExit(23)\n"
        "signal.signal(signal.SIGINT, finalize)\n"
        "connection.sendall((json.dumps({'pid': os.getpid()}) + '\\n').encode())\n"
        "signal.pause()\n",
        encoding="utf-8",
    )
    fake_nsys.chmod(0o755)
    sync_fixture = tmp_path / "sync_owner.py"
    sync_fixture.write_text(
        "import json, os, signal, socket\n"
        "from pathlib import Path\n"
        "connection = socket.socket(socket.AF_UNIX)\n"
        "connection.connect(os.environ['AISP_SYNC_SOCKET'])\n"
        "def restore(signum, frame):\n"
        "    Path(os.environ['AISP_SYNC_MARKER']).write_text(signal.Signals(signum).name)\n"
        "    raise SystemExit(23)\n"
        "for signum in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM):\n"
        "    signal.signal(signum, restore)\n"
        "connection.sendall((json.dumps({'pid': os.getpid()}) + '\\n').encode())\n"
        "signal.pause()\n",
        encoding="utf-8",
    )
    owner = (
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "from mcp import mcp_server\n"
        "queue_dir = Path(os.environ['AISP_QUEUE_DIR'])\n"
        "mcp_server._QUEUE_DIR = queue_dir\n"
        "mcp_server._QUEUE_SCRIPT_PATH = queue_dir / 'bench_queue.sh'\n"
        "mcp_server._QUEUE_LOG_PATH = queue_dir / 'queue.log'\n"
        "mcp_server._cuda_precheck = lambda: {'ok': True}\n"
        "def sync_handler(_params):\n"
        "    command = [sys.executable, os.environ['AISP_SYNC_FIXTURE']]\n"
        "    return mcp_server._run_cooperative_cli(command, None)\n"
        "mcp_server.HANDLERS['sync_custody_control'] = sync_handler\n"
        "mcp_server.TOOLS['sync_custody_control'] = mcp_server.ToolDefinition(\n"
        "    name='sync_custody_control', description='test control',\n"
        "    input_schema={'type': 'object', 'properties': {}},\n"
        ")\n"
        "sys.argv = ['mcp_server', '--serve']\n"
        "try:\n"
        "    mcp_server.main()\n"
        "except BaseException:\n"
        "    records = mcp_server.JOB_STORE.list_jobs(tool='profile_nsys')\n"
        "    Path(os.environ['AISP_MCP_CUSTODY_STATUS']).write_text(json.dumps(records))\n"
        "    raise\n"
    )
    environment = os.environ.copy()
    environment.update(
        PATH=str(tmp_path) + os.pathsep + environment.get("PATH", ""),
        PYTHONPATH=str(CODE_ROOT),
        AISP_NSYS_MARKER=str(nsys_marker),
        AISP_SYNC_MARKER=str(sync_marker),
        AISP_SYNC_FIXTURE=str(sync_fixture),
        AISP_QUEUE_DIR=str(tmp_path / "queue"),
        AISP_MCP_CUSTODY_STATUS=str(status_receipt),
    )
    nsys_pid = None
    sync_pid = None
    with tempfile.TemporaryDirectory(prefix="aisp-mcp-profile-", dir="/tmp") as socket_dir:
        environment["AISP_NSYS_SOCKET"] = str(Path(socket_dir) / "nsys.sock")
        environment["AISP_SYNC_SOCKET"] = str(Path(socket_dir) / "sync.sock")
        with (
            socket.socket(socket.AF_UNIX) as nsys_server,
            socket.socket(socket.AF_UNIX) as sync_server,
        ):
            nsys_server.bind(environment["AISP_NSYS_SOCKET"])
            nsys_server.listen(1)
            sync_server.bind(environment["AISP_SYNC_SOCKET"])
            sync_server.listen(1)
            process = subprocess.Popen(
                [sys.executable, "-c", owner],
                cwd=CODE_ROOT,
                env=environment,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
                preexec_fn=reset_child_signals_preexec(),
            )
            try:
                assert process.stderr is not None and process.stdout is not None
                startup = process.stderr.readline()
                assert "AISP MCP Server" in startup
                assert process.stdin is not None
                async_request = {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {
                        "name": "profile_nsys",
                        "arguments": {
                            "command": [sys.executable, "-c", "raise SystemExit(0)"],
                            "output_dir": str(tmp_path / "profiles"),
                            "output_name": "custody",
                            "run_id": "mcp-profiler-custody",
                            "trace_cuda": False,
                            "trace_nvtx": False,
                            "trace_osrt": False,
                            "sanitize_python_startup": False,
                            "async": True,
                        },
                    },
                }
                process.stdin.write(json.dumps(async_request) + "\n")
                process.stdin.flush()
                async_response = json.loads(process.stdout.readline())
                assert async_response["id"] == 1

                nsys_connection, _ = nsys_server.accept()
                with nsys_connection:
                    payload = b""
                    while not payload.endswith(b"\n"):
                        payload += nsys_connection.recv(4096)
                nsys_pid = int(json.loads(payload)["pid"])

                sync_request = {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {"name": "sync_custody_control", "arguments": {}},
                }
                process.stdin.write(json.dumps(sync_request) + "\n")
                process.stdin.flush()
                sync_connection, _ = sync_server.accept()
                with sync_connection:
                    payload = b""
                    while not payload.endswith(b"\n"):
                        payload += sync_connection.recv(4096)
                sync_pid = int(json.loads(payload)["pid"])

                process.send_signal(signal.SIGTERM)
                returncode = process.wait()
                stdout = process.stdout.read()
                stderr = startup + process.stderr.read()

                assert returncode == 128 + signal.SIGTERM, (stdout, stderr)
                assert sync_marker.read_text(encoding="utf-8") == signal.SIGTERM.name
                assert nsys_marker.read_text(encoding="utf-8") == signal.SIGINT.name
                records = json.loads(status_receipt.read_text(encoding="utf-8"))
                assert len(records) == 1
                assert records[0]["status"] == "error"
                assert records[0]["owner_process"]["cleanup_status"] == "completed"
                assert records[0]["cancellation"]["signal"] == signal.SIGTERM.name
                assert records[0]["cancellation"]["cleanup_status"] == "completed"
                for child_pid in (nsys_pid, sync_pid):
                    with pytest.raises(ProcessLookupError):
                        os.kill(child_pid, 0)
            finally:
                for child_pid in (nsys_pid, sync_pid):
                    if child_pid is not None:
                        with contextlib.suppress(ProcessLookupError):
                            os.kill(child_pid, signal.SIGKILL)
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.communicate()


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX process sessions")
@pytest.mark.parametrize(
    ("signum", "close_stdin"),
    [
        (signal.SIGINT, False),
        (signal.SIGTERM, False),
        (signal.SIGHUP, False),
        (signal.SIGINT, True),
        (signal.SIGTERM, True),
        (signal.SIGHUP, True),
    ],
    ids=["SIGINT", "SIGTERM", "SIGHUP", "SIGINT-after-EOF", "SIGTERM-after-EOF", "SIGHUP-after-EOF"],
)
def test_stdio_server_waits_for_async_owner_cleanup(
    tmp_path: Path,
    signum: signal.Signals,
    close_stdin: bool,
) -> None:
    marker = tmp_path / "owned-state-restored.txt"
    status_receipt = tmp_path / "job-status.json"
    fixture = tmp_path / "async_owner.py"
    fixture.write_text(
        "import json, os, signal, socket, sys, time\n"
        "from pathlib import Path\n"
        "connection = socket.socket(socket.AF_UNIX)\n"
        "connection.connect(os.environ['AISP_MCP_CUSTODY_SOCKET'])\n"
        "def restore(signum, frame):\n"
        "    time.sleep(0.55)\n"
        "    Path(os.environ['AISP_MCP_CUSTODY_MARKER']).write_text('restored')\n"
        "    raise SystemExit(23)\n"
        "for signum in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM):\n"
        "    signal.signal(signum, restore)\n"
        "connection.sendall((json.dumps({'pid': os.getpid()}) + '\\n').encode())\n"
        "signal.pause()\n",
        encoding="utf-8",
    )
    owner = (
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "from mcp import mcp_server\n"
        "command = [sys.executable, os.environ['AISP_MCP_CUSTODY_FIXTURE']]\n"
        "after_eof = os.environ.get('AISP_MCP_CUSTODY_AFTER_EOF_SIGNAL')\n"
        "if after_eof:\n"
        "    import threading\n"
        "    from concurrent.futures import _base\n"
        "    acquire_futures = _base._AcquireFutures.__enter__\n"
        "    sent = False\n"
        "    def interrupt_future_wait(acquirer):\n"
        "        global sent\n"
        "        if sent:\n"
        "            return acquire_futures(acquirer)\n"
        "        sent = True\n"
        "        assert threading.current_thread() is not threading.main_thread()\n"
        "        acquired = acquire_futures(acquirer)\n"
        "        os.kill(os.getpid(), int(after_eof))\n"
        "        return acquired\n"
        "    _base._AcquireFutures.__enter__ = interrupt_future_wait\n"
        "mcp_server._queue_job(\n"
        "    'async-custody-test',\n"
        "    lambda: mcp_server._run_cooperative_cli(command, None),\n"
        ")\n"
        "sys.argv = ['mcp_server', '--serve']\n"
        "try:\n"
        "    mcp_server.main()\n"
        "except BaseException:\n"
        "    records = mcp_server.JOB_STORE.list_jobs(tool='async-custody-test')\n"
        "    Path(os.environ['AISP_MCP_CUSTODY_STATUS']).write_text(json.dumps(records))\n"
        "    raise\n"
    )
    environment = os.environ.copy()
    environment.update(
        PYTHONPATH=str(CODE_ROOT),
        AISP_MCP_CUSTODY_FIXTURE=str(fixture),
        AISP_MCP_CUSTODY_MARKER=str(marker),
        AISP_MCP_CUSTODY_STATUS=str(status_receipt),
        AISP_MCP_CUSTODY_AFTER_EOF_SIGNAL=str(int(signum)) if close_stdin else "",
    )
    child_pid = None
    with tempfile.TemporaryDirectory(prefix="aisp-mcp-custody-", dir="/tmp") as socket_dir:
        environment["AISP_MCP_CUSTODY_SOCKET"] = str(Path(socket_dir) / "ready.sock")
        with socket.socket(socket.AF_UNIX) as server:
            server.bind(environment["AISP_MCP_CUSTODY_SOCKET"])
            server.listen(1)
            process = subprocess.Popen(
                [sys.executable, "-c", owner],
                cwd=CODE_ROOT,
                env=environment,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
                preexec_fn=reset_child_signals_preexec(),
            )
            try:
                assert process.stderr is not None and process.stdout is not None
                startup = process.stderr.readline()
                assert "AISP MCP Server" in startup
                connection, _ = server.accept()
                with connection:
                    payload = b""
                    while not payload.endswith(b"\n"):
                        payload += connection.recv(4096)
                child_pid = int(json.loads(payload)["pid"])

                if close_stdin:
                    assert process.stdin is not None
                    process.stdin.close()
                else:
                    process.send_signal(signum)
                returncode = process.wait()
                stdout = process.stdout.read()
                stderr = startup + process.stderr.read()

                assert returncode == 128 + signum, (stdout, stderr)
                assert marker.read_text(encoding="utf-8") == "restored"
                records = json.loads(status_receipt.read_text(encoding="utf-8"))
                assert len(records) == 1
                assert records[0]["status"] == "error"
                assert records[0]["owner_process"]["cleanup_status"] == "completed"
                assert records[0]["cancellation"]["signal"] == signum.name
                assert records[0]["cancellation"]["cleanup_status"] == "completed"
                with pytest.raises(ProcessLookupError):
                    os.kill(child_pid, 0)
            finally:
                if child_pid is not None:
                    with contextlib.suppress(ProcessLookupError):
                        os.kill(child_pid, signal.SIGKILL)
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.communicate()
