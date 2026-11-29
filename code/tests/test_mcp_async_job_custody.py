from __future__ import annotations

import contextlib
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest


CODE_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX process sessions")
@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM, signal.SIGHUP])
def test_stdio_server_waits_for_async_owner_cleanup(tmp_path: Path, signum: signal.Signals) -> None:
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
