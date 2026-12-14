"""Exercise explicit Chrome trace selection through all three public interfaces."""

import gzip
import json
import subprocess
import sys
from pathlib import Path

import pytest

from core import profile_artifacts
from core.engine import get_engine
from mcp import mcp_server


def _run_cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "cli.aisp", *args],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        check=True,
    )


def test_sampling_demo_gzip_trace_reaches_cli_engine_and_mcp(tmp_path):
    trace = tmp_path / "sampling.json.gz"
    _run_cli(
        "demos",
        "ch15-lm-head-sampling",
        "--",
        "--device",
        "cpu",
        "--hidden-size",
        "4",
        "--vocab-size",
        "11",
        "--tile-size",
        "4",
        "--trace",
        trace,
    )
    with gzip.open(trace, "rt", encoding="utf-8") as stream:
        events = json.load(stream)["traceEvents"]
    expected = sum(e["dur"] for e in events if e.get("ph") == "X" and e.get("dur", 0) > 0)
    output = tmp_path / "flame.json"
    _run_cli("profile", "flame", trace, "--output", output)
    graph = json.loads(output.read_text(encoding="utf-8"))
    assert graph == get_engine().profile.flame_graph(trace_path=trace)
    response = mcp_server.MCPServer().call_tool("profile_flame", {"trace_path": str(trace)})
    result = json.loads(response.content[0]["text"])["result"]
    assert not response.is_error, result
    assert result["children"] == graph["children"]
    assert graph["trace_path"] == result["trace_path"] == str(trace)
    assert graph["value"] == pytest.approx(expected)
    assert graph["value_unit"] == "us"
    assert "summed" in graph["name"].lower()
    annotations = next(c for c in graph["children"] if c["name"] == "user_annotation")
    assert {"lm_head_sampling.materialized", "lm_head_sampling.tiled"} <= {
        event["name"] for event in annotations["children"]
    }


def test_exact_trace_preserves_short_events_and_all_names(tmp_path, monkeypatch):
    events = [{"ph": "X", "name": f"op_{i}", "cat": "cpu_op", "dur": i} for i in range(1, 33)]
    trace = tmp_path / "selected.json"
    trace.write_text(json.dumps(events), encoding="utf-8")
    managed = tmp_path / "artifacts" / "runs" / "run" / "profiles" / "trace.json"
    managed.parent.mkdir(parents=True)
    managed.write_text(json.dumps({"traceEvents": events}), encoding="utf-8")
    summary = profile_artifacts.load_flame_graph_data(tmp_path)
    assert summary["trace_path"] == str(managed)
    assert summary["value"] == sum(e["dur"] for e in events if e["dur"] > 10)
    assert len(summary["children"][0]["children"]) == 20
    assert "GPU Execution" not in summary["name"]

    monkeypatch.setattr(mcp_server, "CODE_ROOT", tmp_path)
    selected = mcp_server.tool_profile_flame({"trace_path": trace.name})
    assert selected["trace_path"] == str(trace.resolve())
    assert selected["value"] == sum(e["dur"] for e in events)
    assert len(selected["children"][0]["children"]) == len(events)


def test_missing_trace_keeps_existing_output(tmp_path):
    output = tmp_path / "output.json"
    output.write_text("keep", encoding="utf-8")
    with pytest.raises(subprocess.CalledProcessError) as failure:
        _run_cli("profile", "flame", tmp_path / "missing.json", "--output", output)
    assert "Trace file not found" in " ".join(failure.value.stdout.split())
    assert output.read_text(encoding="utf-8") == "keep"


def test_cli_rejects_hard_link_to_trace_as_output(tmp_path):
    source = tmp_path / "input.json"
    content = '[{"ph":"X","name":"read","dur":42}]'
    source.write_text(content, encoding="utf-8")
    output = tmp_path / "output.json"
    output.hardlink_to(source)
    with pytest.raises(subprocess.CalledProcessError) as failure:
        _run_cli("profile", "flame", source, "--output", output)
    assert "Output must differ" in failure.value.stdout
    assert source.read_text(encoding="utf-8") == content


@pytest.mark.parametrize(
    "name,content",
    [
        ("missing.json", None),
        ("wrong.txt", b"{}"),
        ("corrupt.json.gz", gzip.compress(b'[{"ph":"X","dur":42}]', mtime=0)[:-3]),
        ("invalid.json", b"{"),
        ("summary.json", b'{"top_ops":[]}'),
        ("empty.json", b'{"traceEvents":[]}'),
        ("negative.json", b'[{"ph":"X","name":"op","dur":50},{"ph":"X","name":"op","dur":-1}]'),
        ("nonfinite.json", b'[{"ph":"X","dur":NaN}]'),
    ],
)
def test_explicit_errors_never_fall_back_to_managed_trace(tmp_path, name, content):
    managed = tmp_path / "artifacts" / "runs" / "run" / "profiles" / "trace.json"
    managed.parent.mkdir(parents=True)
    managed.write_text('[{"ph":"X","dur":100}]', encoding="utf-8")
    path = tmp_path / name
    if content is not None:
        path.write_bytes(content)
    for result in (
        profile_artifacts.load_flame_graph_data(tmp_path, trace_path=path),
        get_engine().profile.flame_graph(trace_path=path),
        mcp_server.tool_profile_flame({"trace_path": str(path)}),
    ):
        assert result["success"] is False
        assert result["error"]
        assert result["trace_path"] == str(path)


@pytest.mark.parametrize("value", ["", "  ", None, 42])
def test_explicit_mcp_path_requires_nonempty_string(value):
    result = mcp_server.tool_profile_flame({"trace_path": value})
    assert result["success"] is False
    assert "trace_path" in result["error"]


def test_discovery_and_flame_metadata_describe_actual_outputs():
    for tool in ("list_chapters", "benchmark_targets"):
        description = mcp_server.TOOLS[tool].description
        assert "stdout" in description and "returncode" in description
        assert "aisp demos list" in description
        assert "Runs benchmarks" not in description
    flame = mcp_server.TOOLS["profile_flame"]
    assert "trace_path" in flame.input_schema["properties"]
    assert flame.annotations["readOnlyHint"]
    assert "May write files" not in flame.description
    assert "Runs profiling" not in flame.description
