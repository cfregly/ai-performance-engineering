import gzip
import json
import os
import shutil
import subprocess
import sys

import pytest


@pytest.mark.parametrize("demo", ["ch15-lm-head-sampling", "ch15-lm-head-sampling-cpu"])
def test_cpu_lm_head_sampling_demo_keeps_a_cpu_trace(tmp_path, demo):
    trace_path = tmp_path / "sampling.json"
    result = subprocess.run(
        [
            sys.executable, "-m", "cli.aisp", "demos", demo, "--",
            "--batch-size", "3", "--hidden-size", "4", "--vocab-size", "11",
            "--tile-size", "4", "--trace", str(trace_path),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["all_token_ids_match"] is True
    assert len(report["token_ids"]) == 3
    assert report["largest_projection_tensor_elements"] == {"materialized": 33, "tiled": 12}
    assert report["vocabulary_tiles"] == 3
    assert report["trace_activities"] == ["CPU"]
    assert report["performance_measured"] is False
    assert report["model_quality_measured"] is False
    assert report["gpu_fusion_implemented"] is False
    events = json.loads(trace_path.read_text())["traceEvents"]
    positive_events = {
        (event.get("cat"), event.get("name"))
        for event in events
        if event.get("ph") == "X" and event.get("dur", 0) > 0
    }
    assert {
        ("user_annotation", "lm_head_sampling.materialized"),
        ("user_annotation", "lm_head_sampling.tiled"),
        ("cpu_op", "aten::mm"),
    } <= positive_events
    assert not any(event.get("cat") in {"kernel", "gpu_memcpy", "gpu_memset"} for event in events)


@pytest.mark.parametrize(
    "temperature,exit_code,diagnostic",
    [
        ("nan", 2, "temperature must be a positive finite scalar"),
        ("5e-324", 1, "projection or transformed scores overflowed"),
    ],
)
def test_cpu_sampling_failure_leaves_trace_path_available_for_retry(
    tmp_path, temperature, exit_code, diagnostic
):
    trace_path = tmp_path / "sampling.json.gz"
    command = [
        sys.executable, "-m", "ch15.lm_head_sampling_demo", "--batch-size", "1",
        "--hidden-size", "4", "--vocab-size", "5", "--tile-size", "2",
        "--trace", str(trace_path),
    ]
    invalid = subprocess.run(
        [*command, "--temperature", temperature],
        capture_output=True,
        text=True,
    )
    assert invalid.returncode == exit_code
    assert diagnostic in invalid.stderr
    assert list(tmp_path.iterdir()) == []

    retry = subprocess.run(command, capture_output=True, text=True)
    assert retry.returncode == 0, retry.stderr
    assert json.loads(retry.stdout)["trace_activities"] == ["CPU"]
    with gzip.open(trace_path, "rt", encoding="utf-8") as source:
        events = json.load(source)["traceEvents"]
    assert any(event.get("name") == "lm_head_sampling.tiled" for event in events)
    assert list(tmp_path.iterdir()) == [trace_path]


@pytest.mark.parametrize("existing_kind", ["file", "dangling_symlink"])
def test_cpu_sampling_trace_rejects_existing_paths(tmp_path, existing_kind):
    trace_path = tmp_path / "sampling.json"
    if existing_kind == "file":
        trace_path.write_text("preserved evidence")
    else:
        trace_path.symlink_to(tmp_path / "missing.json")
    result = subprocess.run(
        [sys.executable, "-m", "ch15.lm_head_sampling_demo", "--trace", str(trace_path)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "--trace must name a new file" in result.stderr
    if existing_kind == "file":
        assert trace_path.read_text() == "preserved evidence"
    else:
        assert trace_path.is_symlink()
        assert not trace_path.exists()


def test_cpu_sampling_concurrent_trace_writers_keep_one_complete_capture(tmp_path):
    trace_path = tmp_path / "sampling.json"
    command = [
        sys.executable, "-m", "ch15.lm_head_sampling_demo", "--batch-size", "1",
        "--hidden-size", "4", "--vocab-size", "5", "--tile-size", "2",
        "--trace", str(trace_path),
    ]
    processes = [
        subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        for _ in range(2)
    ]
    output = [process.communicate() for process in processes]
    assert sorted(process.returncode for process in processes) == [0, 2]
    winner = next(stdout for process, (stdout, _) in zip(processes, output, strict=True) if process.returncode == 0)
    assert json.loads(winner)["all_token_ids_match"] is True
    events = json.loads(trace_path.read_text())["traceEvents"]
    assert any(event["name"] == "lm_head_sampling.tiled" for event in events)
    assert list(tmp_path.iterdir()) == [trace_path]


def test_demos_list_exits_cleanly():
    result = subprocess.run(
        [sys.executable, "-m", "cli.aisp", "demos", "list"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0
    assert "ch11-stream-overlap" in result.stdout
    assert "ch12-graph-capture" in result.stdout


def test_tools_list_does_not_include_demos():
    result = subprocess.run(
        [sys.executable, "-m", "cli.aisp", "tools", "list"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0
    assert "ch11-stream-overlap:" not in result.stdout
    assert "ch12-graph-capture:" not in result.stdout


def test_no_backward_compat_demo_names_under_tools():
    result = subprocess.run(
        [sys.executable, "-m", "cli.aisp", "tools", "ch11-stream-overlap-demo", "--help"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=30,
    )
    assert result.returncode != 0


def test_torchrun_required_demo_requires_nproc_per_node():
    if shutil.which("torchrun") is None:
        pytest.skip("torchrun not available in PATH")

    result = subprocess.run(
        [sys.executable, "-m", "cli.aisp", "demos", "ch15-tensor-parallel"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=30,
    )
    assert result.returncode != 0
    combined = (result.stdout + result.stderr).lower()
    assert "nproc-per-node" in combined


def test_torchrun_required_demo_runs_under_aisp_demos():
    if shutil.which("torchrun") is None:
        pytest.skip("torchrun not available in PATH")

    try:
        import torch
    except ImportError:
        pytest.skip("torch not available")

    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "cli.aisp",
            "demos",
            "ch15-tensor-parallel",
            "--nproc-per-node",
            "1",
            "--",
            "--batch",
            "1",
            "--in-features",
            "16",
            "--out-features",
            "16",
            "--iters",
            "1",
            "--warmup",
            "0",
            "--dtype",
            "fp16",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0


def test_module_backed_demo_launches_via_python_module(monkeypatch):
    import core.demos.demos_commands as demos_commands

    recorded = {}

    def fake_run(cmd, env=None):
        recorded["cmd"] = cmd
        recorded["env"] = env
        return 0

    monkeypatch.setattr(demos_commands, "run_interactive_cooperative_process", fake_run)

    exit_code = demos_commands._run_demo("ch11-stream-overlap", ["--iterations", "1"])

    assert exit_code == 0
    assert recorded["cmd"][:3] == [sys.executable, "-m", "ch11.stream_overlap_demo"]
    assert recorded["cmd"][3:] == ["--iterations", "1"]
    assert str(demos_commands.REPO_ROOT) in recorded["env"]["PYTHONPATH"].split(os.pathsep)


def test_module_backed_torchrun_demo_launches_via_module(monkeypatch):
    import core.demos.demos_commands as demos_commands

    recorded = {}

    def fake_run(cmd, env=None):
        recorded["cmd"] = cmd
        recorded["env"] = env
        return 0

    monkeypatch.setattr(demos_commands, "run_interactive_cooperative_process", fake_run)

    exit_code = demos_commands._run_demo(
        "ch15-tensor-parallel",
        ["--batch", "1"],
        nproc_per_node=2,
    )

    assert exit_code == 0
    assert recorded["cmd"][:9] == [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--nproc_per_node",
        "2",
        "--local_addr",
        "127.0.0.1",
        "-m",
        "ch15.tensor_parallel_demo",
    ]
    assert recorded["cmd"][9:] == ["--batch", "1"]
    assert str(demos_commands.REPO_ROOT) in recorded["env"]["PYTHONPATH"].split(os.pathsep)
