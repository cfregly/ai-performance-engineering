from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Callable

import pytest

from core.harness.benchmark_harness import BenchmarkConfig
from core.profiling.profiler_wrapper import (
    create_benchmark_wrapper,
    render_ncu_python_profile_wrapper,
    render_nsys_python_profile_wrapper,
    render_torch_python_profile_wrapper,
)
from core.utils.python_entrypoints import load_module_from_path


CODE_ROOT = Path(__file__).resolve().parents[1]


_HOOK_BENCHMARK_SOURCE = r'''
import json
import os
from pathlib import Path


def _record(event, **details):
    event_path = Path(os.environ["AISP_PROFILE_HOOK_EVENTS"])
    with event_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"event": event, **details}) + "\n")


class HookBenchmark:
    profile_require_teardown = True
    use_reported_time = True

    def setup(self):
        self.state = 0
        self.prepared = 0
        self.capture_next = False
        self.last_time_ms = None
        _record("setup")

    def benchmark_fn(self):
        phase = "measured" if self.capture_next else "warmup"
        _record(
            "benchmark",
            phase=phase,
            state=self.state,
            capture_next=self.capture_next,
        )
        self.state += 1
        self.capture_next = False
        self.last_time_ms = 7.5
        return {"state": self.state}

    def prepare_timed_iteration(self):
        if self.prepared == 0:
            # Model the Chapter 1 training hook that restores setup state after warmup.
            self.state = 100
        self.prepared += 1
        self.capture_next = True
        _record("prepare", prepared=self.prepared, state=self.state)

    def finalize_iteration_metrics(self):
        _record(
            "finalize",
            elapsed_ms=self._last_elapsed_ms,
            wall_elapsed_ms=self._last_wall_elapsed_ms,
            prepared=self.prepared,
            state=self.state,
        )
        return {"prepared": self.prepared}

    def teardown(self):
        _record("teardown", state=self.state)


def get_benchmark():
    return HookBenchmark()
'''


def _render_nsys(benchmark_path: Path, _trace_path: Path) -> str:
    return render_nsys_python_profile_wrapper(
        benchmark_path=benchmark_path,
        nvtx_includes=["compute_kernel:profile/"],
        target_label=None,
        target_override_argv=None,
        validity_profile="portable",
        lock_gpu_clocks_flag=False,
        gpu_sm_clock_mhz=None,
        gpu_mem_clock_mhz=None,
        profiling_warmup=2,
        profiling_iterations=2,
    )


def _render_ncu(benchmark_path: Path, _trace_path: Path) -> str:
    return render_ncu_python_profile_wrapper(
        benchmark_path=benchmark_path,
        configured_nvtx_includes=["compute_kernel:profile/"],
        target_label=None,
        target_override_argv=None,
        profile_type="minimal",
        ncu_metric_set="minimal",
        pm_sampling_interval=None,
        ncu_replay_mode="kernel",
        validity_profile="portable",
        lock_gpu_clocks_flag=False,
        gpu_sm_clock_mhz=None,
        gpu_mem_clock_mhz=None,
        profile_nvtx_label="compute_kernel:profile",
    )


def _render_torch(benchmark_path: Path, trace_path: Path) -> str:
    return render_torch_python_profile_wrapper(
        benchmark_path=benchmark_path,
        torch_output=trace_path,
        target_label=None,
        target_override_argv=None,
        validity_profile="portable",
        lock_gpu_clocks_flag=False,
        gpu_sm_clock_mhz=None,
        gpu_mem_clock_mhz=None,
    )


@pytest.mark.parametrize(
    ("render", "warmup_count", "measured_count"),
    [
        (_render_nsys, 2, 2),
        (_render_ncu, 1, 1),
        (_render_torch, 1, 1),
    ],
    ids=["nsys", "ncu", "torch"],
)
def test_profile_wrappers_match_warmup_and_measured_hook_lifecycle(
    tmp_path: Path,
    render: Callable[[Path, Path], str],
    warmup_count: int,
    measured_count: int,
) -> None:
    benchmark_path = tmp_path / "hook_benchmark.py"
    benchmark_path.write_text(_HOOK_BENCHMARK_SOURCE, encoding="utf-8")
    event_path = tmp_path / "events.jsonl"
    wrapper_path = tmp_path / "profile_wrapper.py"
    wrapper_path.write_text(
        render(benchmark_path, tmp_path / "trace.json"),
        encoding="utf-8",
    )
    environment = {
        **os.environ,
        "AISP_PROFILE_HOOK_EVENTS": str(event_path),
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONPATH": str(CODE_ROOT),
    }

    completed = subprocess.run(
        [sys.executable, str(wrapper_path)],
        cwd=CODE_ROOT,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    events = [
        json.loads(line)
        for line in event_path.read_text(encoding="utf-8").splitlines()
    ]
    event_names = [event["event"] for event in events]
    expected_names = ["setup"] + ["benchmark"] * warmup_count
    expected_names += ["prepare", "benchmark", "finalize"] * measured_count
    expected_names += ["teardown"]
    assert event_names == expected_names

    benchmark_events = [event for event in events if event["event"] == "benchmark"]
    assert [event["phase"] for event in benchmark_events[:warmup_count]] == [
        "warmup"
    ] * warmup_count
    assert [event["state"] for event in benchmark_events[:warmup_count]] == list(
        range(warmup_count)
    )
    measured_events = benchmark_events[warmup_count:]
    assert [event["phase"] for event in measured_events] == [
        "measured"
    ] * measured_count
    assert measured_events[0]["state"] == 100
    assert all(event["capture_next"] for event in measured_events)

    finalize_events = [event for event in events if event["event"] == "finalize"]
    assert [event["elapsed_ms"] for event in finalize_events] == [7.5] * measured_count
    assert all(event["wall_elapsed_ms"] > 0 for event in finalize_events)


def test_profile_hook_ranges_do_not_wrap_each_other_or_the_workload() -> None:
    source = _render_nsys(Path("/tmp/example.py"), Path("/tmp/trace.json"))
    tree = ast.parse(source)
    helper = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_run_profile_iteration"
    )
    parents: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(helper):
        for child in ast.iter_child_nodes(parent):
            parents[child] = parent

    def enclosing_nvtx_labels(call: ast.Call) -> list[str]:
        labels: list[str] = []
        current: ast.AST | None = call
        while current in parents:
            current = parents[current]
            if not isinstance(current, ast.With):
                continue
            context = current.items[0].context_expr
            if not (
                isinstance(context, ast.Call)
                and isinstance(context.func, ast.Name)
                and context.func.id == "nvtx_range"
            ):
                continue
            label = context.args[0]
            if isinstance(label, ast.Constant):
                labels.append(str(label.value))
            elif isinstance(label, ast.Name):
                labels.append(label.id)
        return labels

    prepare_call = next(
        node
        for node in ast.walk(helper)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_prepare"
    )
    workload_call = next(
        node
        for node in ast.walk(helper)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "benchmark_fn"
    )
    finalize_call = next(
        node
        for node in ast.walk(helper)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_finalize"
    )

    assert enclosing_nvtx_labels(prepare_call) == ["prepare_timed_iteration:profile"]
    assert enclosing_nvtx_labels(workload_call) == ["workload_range"]
    assert enclosing_nvtx_labels(finalize_call) == [
        "finalize_iteration_metrics:profile"
    ]


def test_generic_profiler_wrapper_runs_hooks_only_for_measured_iterations(
    tmp_path: Path,
) -> None:
    benchmark_path = tmp_path / "generic_hook_benchmark.py"
    benchmark_path.write_text(_HOOK_BENCHMARK_SOURCE, encoding="utf-8")
    module = load_module_from_path("generic_hook_benchmark", benchmark_path)
    benchmark = module.get_benchmark()
    wrapper_path = create_benchmark_wrapper(
        benchmark,
        module,
        type(benchmark).__name__,
        BenchmarkConfig(
            enable_profiling=True,
            enable_nvtx=True,
            warmup=5,
            iterations=2,
            profiling_warmup=2,
            profiling_iterations=2,
        ),
    )
    assert wrapper_path is not None
    event_path = tmp_path / "generic_events.jsonl"
    environment = {
        **os.environ,
        "AISP_PROFILE_HOOK_EVENTS": str(event_path),
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONPATH": str(CODE_ROOT),
    }

    try:
        completed = subprocess.run(
            [sys.executable, str(wrapper_path)],
            cwd=CODE_ROOT,
            env=environment,
            text=True,
            capture_output=True,
            check=False,
        )
    finally:
        wrapper_path.unlink(missing_ok=True)

    assert completed.returncode == 0, completed.stdout + completed.stderr
    events = [
        json.loads(line)
        for line in event_path.read_text(encoding="utf-8").splitlines()
    ]
    assert [event["event"] for event in events] == [
        "setup",
        "benchmark",
        "benchmark",
        "prepare",
        "benchmark",
        "finalize",
        "prepare",
        "benchmark",
        "finalize",
        "teardown",
    ]
    benchmark_events = [event for event in events if event["event"] == "benchmark"]
    assert [event["phase"] for event in benchmark_events] == [
        "warmup",
        "warmup",
        "measured",
        "measured",
    ]
    assert [event["state"] for event in benchmark_events] == [0, 1, 100, 101]
