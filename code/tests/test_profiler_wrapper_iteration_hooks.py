from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import pytest
import torch

from core.harness.benchmark_harness import BenchmarkConfig, BenchmarkHarness
from core.profiling.profiler_wrapper import (
    create_benchmark_wrapper,
    render_ncu_python_profile_wrapper,
    render_nsys_python_profile_wrapper,
    render_torch_python_profile_wrapper,
)
from core.utils.python_entrypoints import load_module_from_path


CODE_ROOT = Path(__file__).resolve().parents[1]
_PROFILE_PHASES = [
    "prepare_timed_iteration:profile",
    "compute_kernel:profile",
    "finalize_iteration_metrics:profile",
]


def _assert_profile_phases(trace_path: Path, expected_iterations: int | None = None) -> None:
    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    phases = sorted(
        (event for event in trace["traceEvents"] if event.get("name") in _PROFILE_PHASES),
        key=lambda event: event["ts"],
    )
    count, remainder = divmod(len(phases), len(_PROFILE_PHASES))
    assert count > 0 and remainder == 0
    if expected_iterations is not None:
        assert count == expected_iterations
    assert [event["name"] for event in phases] == _PROFILE_PHASES * count
    for previous, following in zip(phases, phases[1:]):
        assert previous["ts"] + previous["dur"] <= following["ts"]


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


_EXPLICIT_CPU_BENCHMARK_SOURCE = r'''
import torch

from core.harness.benchmark_harness import BenchmarkConfig, BaseBenchmark


EVENTS = []


class ExplicitCpuBenchmark(BaseBenchmark):
    allow_cpu = True

    def get_config(self):
        return BenchmarkConfig(device=torch.device("cpu"))

    def setup(self):
        EVENTS.append("setup")

    def benchmark_fn(self):
        EVENTS.append("benchmark")

    def prepare_timed_iteration(self):
        EVENTS.append("prepare")

    def finalize_iteration_metrics(self):
        EVENTS.append(
            ("finalize", self._last_elapsed_ms, self._last_wall_elapsed_ms)
        )

    def teardown(self):
        EVENTS.append("teardown")


def get_benchmark():
    return ExplicitCpuBenchmark()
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
    if render is _render_torch:
        _assert_profile_phases(tmp_path / "trace.json", expected_iterations=measured_count)


def test_in_process_torch_profile_labels_the_timed_workload(tmp_path: Path) -> None:
    benchmark_path = tmp_path / "explicit_cpu.py"
    benchmark_path.write_text(_EXPLICIT_CPU_BENCHMARK_SOURCE, encoding="utf-8")
    benchmark = load_module_from_path("explicit_cpu_trace", benchmark_path).get_benchmark()
    config = BenchmarkConfig(
        device=torch.device("cpu"),
        profile_type="minimal",
        profiling_output_dir=str(tmp_path),
        iterations=8,
    )
    benchmark.setup()
    try:
        timings, outputs = BenchmarkHarness(config=config)._benchmark_with_profiling(
            benchmark.benchmark_fn, config,
        )
    finally:
        benchmark.teardown()

    assert len(timings) == config.iterations
    _assert_profile_phases(Path(outputs["pytorch_trace"]))


def test_explicit_cpu_torch_wrapper_ignores_available_cuda_host(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    benchmark_path = tmp_path / "explicit_cpu_benchmark.py"
    benchmark_path.write_text(_EXPLICIT_CPU_BENCHMARK_SOURCE, encoding="utf-8")
    trace_path = tmp_path / "trace.json"
    wrapper = _render_torch(benchmark_path, trace_path)
    scope: dict[str, Any] = {"__name__": "explicit_cpu_profile_wrapper"}
    exec(compile(wrapper, str(tmp_path / "wrapper.py"), "exec"), scope)

    profiler_kwargs: dict[str, object] = {}
    cuda_profiler_requests: list[bool] = []

    @contextmanager
    def fake_profile(**kwargs: object):
        profiler_kwargs.update(kwargs)
        yield SimpleNamespace(
            step=lambda: None,
            export_chrome_trace=lambda _path: None,
        )

    @contextmanager
    def fake_nvtx_range(*_args: object, **_kwargs: object):
        yield

    def unexpected_cuda_call(*_args: object, **_kwargs: object) -> None:
        pytest.fail("An explicitly CPU benchmark must not touch CUDA timing or sync")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "Event", unexpected_cuda_call)
    monkeypatch.setattr(torch.cuda, "synchronize", unexpected_cuda_call)
    monkeypatch.setattr(torch.profiler, "profile", fake_profile)
    scope["nvtx_range"] = fake_nvtx_range
    scope["ramp_gpu_clocks"] = unexpected_cuda_call
    scope["prepare_torch_cuda_profiler"] = lambda *, cuda_profile_requested: (
        cuda_profiler_requests.append(cuda_profile_requested)
    )

    scope["_run_profile"]()

    events = scope["_BENCHMARK_MODULE"].EVENTS
    assert events[:4] == ["setup", "benchmark", "prepare", "benchmark"]
    assert events[-1] == "teardown"
    finalize = events[-2]
    assert finalize[0] == "finalize"
    assert finalize[1] == finalize[2]
    assert finalize[1] > 0
    assert cuda_profiler_requests == [False]
    assert profiler_kwargs["activities"] == [torch.profiler.ProfilerActivity.CPU]


def test_explicit_cpu_nsys_wrapper_keeps_capture_api_without_cuda_timing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    benchmark_path = tmp_path / "explicit_cpu_benchmark.py"
    benchmark_path.write_text(_EXPLICIT_CPU_BENCHMARK_SOURCE, encoding="utf-8")
    wrapper = _render_nsys(benchmark_path, tmp_path / "unused.json")
    scope: dict[str, Any] = {"__name__": "explicit_cpu_nsys_wrapper"}
    exec(compile(wrapper, str(tmp_path / "wrapper.py"), "exec"), scope)
    capture_events: list[str] = []

    class FakeCudart:
        def cudaProfilerStart(self) -> int:
            capture_events.append("profiler_start")
            return 0

        def cudaProfilerStop(self) -> int:
            capture_events.append("profiler_stop")
            return 0

    @contextmanager
    def fake_nvtx_range(*_args: object, **_kwargs: object):
        yield

    def unexpected_cuda_call(*_args: object, **_kwargs: object) -> None:
        pytest.fail("An explicitly CPU benchmark must not touch CUDA timing or sync")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "Event", unexpected_cuda_call)
    monkeypatch.setattr(torch.cuda, "synchronize", unexpected_cuda_call)
    monkeypatch.setattr(torch.cuda, "cudart", lambda: FakeCudart())
    monkeypatch.setattr(os, "_exit", lambda code: capture_events.append(f"exit:{code}"))
    scope["nvtx_range"] = fake_nvtx_range
    scope["ramp_gpu_clocks"] = unexpected_cuda_call

    scope["_run_profile"]()

    assert capture_events == ["profiler_start", "profiler_stop", "exit:0"]
    events = scope["_BENCHMARK_MODULE"].EVENTS
    assert events[:3] == ["setup", "benchmark", "benchmark"]
    assert events.count("prepare") == 2
    assert sum(event == "benchmark" for event in events) == 4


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
