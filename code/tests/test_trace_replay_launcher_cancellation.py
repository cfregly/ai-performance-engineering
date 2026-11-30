"""Cancel real CPU fixtures through the public replay CLI and MCP launchers."""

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

from tests.signal_test_utils import reset_child_signals_preexec

CODE_ROOT = Path(__file__).resolve().parents[1]


def _ready_or_exit(server, process, *, stdio_request=False, on_ready=None):
    read_fd, write_fd = os.pipe()

    def observe_exit():
        process.wait()
        with contextlib.suppress(BrokenPipeError):
            os.write(write_fd, b"exited")
        os.close(write_fd)

    observer = threading.Thread(target=observe_exit, daemon=True)
    observer.start()
    try:
        with selectors.DefaultSelector() as selector:
            selector.register(server, selectors.EVENT_READ, "ready")
            selector.register(read_fd, selectors.EVENT_READ, "exit")
            if stdio_request:
                selector.register(process.stdout, selectors.EVENT_READ, "response")
            events = selector.select()
        if any(key.data == "ready" for key, _ in events):
            connection, _ = server.accept()
            with connection, connection.makefile("r") as stream:
                payload = json.loads(stream.readline())
                if on_ready is not None:
                    on_ready(connection)
                return payload
        if stdio_request and any(key.data == "response" for key, _ in events):
            raise AssertionError(f"server replied before fixture readiness: {process.stdout.readline()}")
        stdout, stderr = process.communicate()
        raise AssertionError(f"launcher exited before fixture readiness: {stdout}\n{stderr}")
    finally:
        os.close(read_fd)


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX process groups")
@pytest.mark.parametrize(
    ("surface", "tool", "signum", "shutdown"),
    [
        ("cli", "trace-replay", signal.SIGINT, None),
        ("mcp", "trace-replay", signal.SIGINT, None),
        ("cli", "power-tuning", signal.SIGINT, None),
        ("stdio", "trace-replay", signal.SIGTERM, None),
        ("stdio", "trace-replay", signal.SIGHUP, None),
        ("stdio", "trace-replay", signal.SIGINT, signal.SIGTERM),
        ("stdio", "trace-replay", signal.SIGINT, signal.SIGHUP),
    ],
)
def test_public_launchers_wait_for_owned_cleanup_and_retain_output(tmp_path, surface, tool, signum, shutdown):
    marker = tmp_path / "cleanup-completed.txt"
    fixture = tmp_path / "cpu_replay_fixture.py"
    fixture.write_text(
        "import json, os, signal, socket, sys, time\n"
        "from pathlib import Path\n"
        "connection = socket.socket(socket.AF_UNIX)\n"
        "connection.connect(os.environ['AISP_REPLAY_TEST_SOCKET'])\n"
        "def cleanup(signum, frame):\n"
        "    if os.environ['AISP_REPLAY_TEST_TOOL'] == 'power-tuning':\n"
        "        time.sleep(0.55)\n"
        "    if os.environ['AISP_REPLAY_HOLD_CLEANUP'] == '1':\n"
        "        with socket.socket(socket.AF_UNIX) as gate:\n"
        "            gate.connect(os.environ['AISP_REPLAY_TEST_SOCKET'])\n"
        "            gate.sendall(b'{\"cleaning_up\": true}\\n')\n"
        "            gate.recv(1)\n"
        "    Path(os.environ['AISP_REPLAY_TEST_MARKER']).write_text(signal.Signals(signum).name)\n"
        "    print('CPU replay cleanup completed', flush=True)\n"
        "    print('CPU replay stderr cleanup completed', file=sys.stderr, flush=True)\n"
        "    for argument in sys.argv[1:]:\n"
        "        if argument.startswith('--token='):\n"
        "            print(argument.split('=', 1)[1], flush=True)\n"
        "    raise SystemExit(0)\n"
        "for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):\n"
        "    signal.signal(signum, cleanup)\n"
        "print('CPU replay ready', flush=True)\n"
        "print('CPU replay stderr ready', file=sys.stderr, flush=True)\n"
        "payload = {'pid': os.getpid(), 'pgid': os.getpgrp()}\n"
        "connection.sendall((json.dumps(payload) + '\\n').encode())\n"
        "signal.pause()\n",
        encoding="utf-8",
    )
    # Replace only the tool's entrypoint with a waiting CPU fixture. Both public
    # launch chains and their subprocess ownership code execute unchanged.
    (tmp_path / "sitecustomize.py").write_text(
        "import os\n"
        "from dataclasses import replace\n"
        "from pathlib import Path\n"
        "import core.tools.tools_commands as tools\n"
        "name = os.environ['AISP_REPLAY_TEST_TOOL']\n"
        "tools.TOOLS[name] = replace(tools.TOOLS[name], "
        "script_path=Path(os.environ['AISP_REPLAY_TEST_FIXTURE']), module_name=None)\n",
        encoding="utf-8",
    )
    result_path = tmp_path / "mcp-result.json"
    if surface == "cli":
        command = [sys.executable, "-m", "cli.aisp", "tools", tool, "--", "replay"]
    elif surface == "stdio":
        command = [
            sys.executable, "-c",
            "import os, sys\n"
            "from pathlib import Path\n"
            "from mcp import mcp_server\n"
            "mcp_server._subprocess_env = lambda: dict(os.environ)\n"
            "mcp_server._QUEUE_DIR = Path(os.environ['AISP_REPLAY_TEST_QUEUE_DIR'])\n"
            "mcp_server._QUEUE_SCRIPT_PATH = mcp_server._QUEUE_DIR / 'bench_queue.sh'\n"
            "mcp_server._QUEUE_LOG_PATH = mcp_server._QUEUE_DIR / 'queue.log'\n"
            "sys.argv = ['mcp_server', '--serve']\n"
            "mcp_server.main()\n",
        ]
    else:
        worker = tmp_path / "mcp_worker.py"
        worker.write_text(
            "import json, os\nfrom pathlib import Path\n"
            "import mcp.mcp_server as server\n"
            "server._subprocess_env = lambda: dict(os.environ)\n"
            "result = server.tool_tools_trace_replay({'args': ['replay'], 'include_context': False})\n"
            f"Path({str(result_path)!r}).write_text(json.dumps(result))\n",
            encoding="utf-8",
        )
        command = [sys.executable, str(worker)]

    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(tmp_path) + os.pathsep + str(CODE_ROOT)
    environment["AISP_REPLAY_TEST_FIXTURE"] = str(fixture)
    environment["AISP_REPLAY_TEST_MARKER"] = str(marker)
    environment["AISP_REPLAY_TEST_TOOL"] = tool
    queue_dir = tmp_path / "queue"
    environment["AISP_REPLAY_TEST_QUEUE_DIR"] = str(queue_dir)
    environment["AISP_REPLAY_HOLD_CLEANUP"] = "1" if shutdown is not None else "0"
    child_pid = None
    with tempfile.TemporaryDirectory(prefix="aisp-launch-", dir="/tmp") as socket_directory:
        environment["AISP_REPLAY_TEST_SOCKET"] = str(Path(socket_directory) / "ready.sock")
        with socket.socket(socket.AF_UNIX) as server:
            server.bind(environment["AISP_REPLAY_TEST_SOCKET"])
            server.listen(1)
            process = subprocess.Popen(
                command, cwd=CODE_ROOT, env=environment,
                stdin=subprocess.PIPE if surface == "stdio" else None,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                start_new_session=True,
                preexec_fn=reset_child_signals_preexec(),
            )
            try:
                if surface == "stdio":
                    assert process.stdin is not None
                    request = {
                        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
                        "params": {
                            "name": "tools_trace_replay",
                            "arguments": {"args": ["replay", "--token=fixture-only-secret"]},
                        },
                    }
                    process.stdin.write(json.dumps(request) + "\n")
                    process.stdin.flush()
                ready = _ready_or_exit(server, process, stdio_request=surface == "stdio")
                child_pid = ready["pid"]
                if surface == "mcp":
                    assert ready["pgid"] == child_pid
                os.killpg(process.pid, signum)
                if shutdown is not None:
                    def request_shutdown(connection):
                        os.kill(process.pid, shutdown)
                        connection.sendall(b"1")

                    assert _ready_or_exit(
                        server, process, stdio_request=True, on_ready=request_shutdown,
                    ) == {"cleaning_up": True}
                if surface == "stdio":
                    assert process.stdout is not None
                    assert process.stdout.readline() == ""
                    process.wait()
                stdout, stderr = process.communicate()
                assert marker.read_text() == signum.name
                with pytest.raises(ProcessLookupError):
                    os.kill(child_pid, 0)
                child_pid = None
                if surface == "stdio":
                    assert process.returncode == 128 + (shutdown or signum), stdout + stderr
                    event, = [
                        json.loads(line) for line in stderr.splitlines()
                        if line.startswith('{"event": "owned_process_interrupted"')
                    ]
                    receipt_path = Path(event["receipt_path"])
                    assert receipt_path.parent == queue_dir / "interruptions"
                    raw_receipt = receipt_path.read_text(encoding="utf-8")
                    receipt = json.loads(raw_receipt)
                    assert event["shutdown_signal"] == receipt["shutdown_signal"]
                    assert receipt["shutdown_signal"] == (shutdown or signum).name
                    result = receipt["result"]
                    assert "CPU replay cleanup completed" in result["stdout"]
                    assert "CPU replay stderr cleanup completed" in result["stderr"]
                    assert "<redacted>" in result["stdout"]
                    assert "fixture-only-secret" not in stderr
                    assert "fixture-only-secret" not in raw_receipt
                    assert "CPU replay cleanup completed" not in stderr
                    assert result["cancellation"]["received_signal"] == signum.name
                    return
                if surface == "cli":
                    assert process.returncode != 0
                else:
                    assert process.returncode == 0, stdout + stderr
                    result = json.loads(result_path.read_text())
                    assert result["cancelled"] is True
                    assert result["success"] is False
                    assert result["timeout_seconds"] is None
                    assert result["cancellation"]["status"] == "cleanup_completed"
                    stdout, stderr = result["stdout"], result["stderr"]
                assert "CPU replay ready" in stdout
                assert "CPU replay cleanup completed" in stdout
                assert "CPU replay stderr ready" in stderr
                assert "CPU replay stderr cleanup completed" in stderr
            finally:
                if child_pid is not None:
                    with contextlib.suppress(ProcessLookupError):
                        os.kill(child_pid, signal.SIGTERM)
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.communicate()


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX process groups")
@pytest.mark.parametrize(
    ("surface", "entry"),
    [
        ("tool", "spec-config-sweep"),
        ("demo", "ch15-speculative-decode"),
    ],
)
@pytest.mark.parametrize(
    ("signum", "expected_child_signal"),
    (
        (signal.SIGINT, signal.SIGINT),
        (signal.SIGHUP, signal.SIGHUP),
        (signal.SIGTERM, signal.SIGTERM),
        (signal.SIGQUIT, signal.SIGTERM),
    ),
    ids=lambda item: item.name,
)
def test_registered_clock_owner_waits_for_restoration_before_signal_exit(
    tmp_path: Path,
    surface: str,
    entry: str,
    signum: signal.Signals,
    expected_child_signal: signal.Signals,
) -> None:
    marker = tmp_path / "owned-state-restored.txt"
    fixture = tmp_path / "clock_owner_fixture.py"
    fixture.write_text(
        "import json, os, signal, socket, sys, time\n"
        "from pathlib import Path\n"
        "connection = socket.socket(socket.AF_UNIX)\n"
        "connection.connect(os.environ['AISP_CLOCK_OWNER_TEST_SOCKET'])\n"
        "def restore(signum, frame):\n"
        "    time.sleep(0.55)\n"
        "    Path(os.environ['AISP_CLOCK_OWNER_TEST_MARKER']).write_text(signal.Signals(signum).name)\n"
        "    print('owned state restored', flush=True)\n"
        "    print('owned stderr restored', file=sys.stderr, flush=True)\n"
        "    raise SystemExit(23)\n"
        "for signum in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM):\n"
        "    signal.signal(signum, restore)\n"
        "print('clock owner ready', flush=True)\n"
        "print('clock owner stderr ready', file=sys.stderr, flush=True)\n"
        "payload = {'pid': os.getpid(), 'pgid': os.getpgrp()}\n"
        "connection.sendall((json.dumps(payload) + '\\n').encode())\n"
        "signal.pause()\n",
        encoding="utf-8",
    )
    (tmp_path / "sitecustomize.py").write_text(
        "import os\n"
        "from dataclasses import replace\n"
        "from pathlib import Path\n"
        "surface = os.environ['AISP_CLOCK_OWNER_TEST_SURFACE']\n"
        "entry = os.environ['AISP_CLOCK_OWNER_TEST_ENTRY']\n"
        "fixture = Path(os.environ['AISP_CLOCK_OWNER_TEST_FIXTURE'])\n"
        "if surface == 'tool':\n"
        "    import core.tools.tools_commands as registry\n"
        "    registry.TOOLS[entry] = replace(\n"
        "        registry.TOOLS[entry], script_path=fixture, module_name=None)\n"
        "else:\n"
        "    import core.demos.demos_commands as registry\n"
        "    registry.DEMOS[entry] = replace(\n"
        "        registry.DEMOS[entry], script_path=fixture, module_name=None)\n",
        encoding="utf-8",
    )
    command = [sys.executable, "-m", "cli.aisp", f"{surface}s", entry]
    environment = os.environ.copy()
    environment.update(
        PYTHONPATH=str(tmp_path) + os.pathsep + str(CODE_ROOT),
        AISP_CLOCK_OWNER_TEST_FIXTURE=str(fixture),
        AISP_CLOCK_OWNER_TEST_MARKER=str(marker),
        AISP_CLOCK_OWNER_TEST_SURFACE=surface,
        AISP_CLOCK_OWNER_TEST_ENTRY=entry,
    )
    child_pid = None
    with tempfile.TemporaryDirectory(prefix="aisp-clock-owner-", dir="/tmp") as socket_dir:
        environment["AISP_CLOCK_OWNER_TEST_SOCKET"] = str(Path(socket_dir) / "ready.sock")
        with socket.socket(socket.AF_UNIX) as server:
            server.bind(environment["AISP_CLOCK_OWNER_TEST_SOCKET"])
            server.listen(1)
            process = subprocess.Popen(
                command,
                cwd=CODE_ROOT,
                env=environment,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
                preexec_fn=reset_child_signals_preexec(),
            )
            try:
                ready = _ready_or_exit(server, process)
                child_pid = ready["pid"]
                os.killpg(process.pid, signum)
                process.wait()
                assert marker.read_text(encoding="utf-8") == expected_child_signal.name
                stdout, stderr = process.communicate()
                assert process.returncode == 128 + int(signum), (stdout, stderr)
                assert "clock owner ready" in stdout
                assert "owned state restored" in stdout
                assert "clock owner stderr ready" in stderr
                assert "owned stderr restored" in stderr
                with pytest.raises(ProcessLookupError):
                    os.kill(child_pid, 0)
            finally:
                if child_pid is not None:
                    with contextlib.suppress(ProcessLookupError):
                        os.kill(child_pid, signal.SIGKILL)
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.communicate()
