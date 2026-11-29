"""Exercise explicit MCP timeouts with a live, cooperatively managed child."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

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
