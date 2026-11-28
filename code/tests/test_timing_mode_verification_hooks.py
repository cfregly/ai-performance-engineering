"""Only timing modes with per-iteration hooks can verify a hook-dependent run."""

from contextlib import nullcontext
import sys
from types import SimpleNamespace

import pytest
import torch

from core.harness.benchmark_harness import BaseBenchmark, BenchmarkConfig, BenchmarkHarness, BenchmarkMode, benchmark_main
from core.harness import validity_checks


class _PlainBenchmark(BaseBenchmark):
    def benchmark_fn(self):
        pytest.fail("This benchmark should be rejected before its first timed call")


class _NeedsPreparation(_PlainBenchmark):
    def prepare_timed_iteration(self):
        pass


class _NeedsFinalization(_PlainBenchmark):
    def finalize_iteration_metrics(self):
        pass


@pytest.mark.parametrize("mode", [BenchmarkMode.TRITON, BenchmarkMode.PYTORCH])
@pytest.mark.parametrize("benchmark_type", [_NeedsPreparation, _NeedsFinalization])
def test_block_timers_reject_benchmarks_requiring_timed_hooks(mode, benchmark_type):
    config = BenchmarkConfig(device=torch.device("cpu"))
    harness = BenchmarkHarness(mode=mode, config=config)
    with pytest.raises(RuntimeError, match="requires per-iteration preparation or finalization"):
        harness._benchmark_without_profiling(benchmark_type().benchmark_fn, config)


@pytest.mark.parametrize("verify_output_only", [False, True])
def test_verified_comparison_cannot_take_outputs_after_graphed_supplement(monkeypatch, verify_output_only):
    monkeypatch.setenv("AISP_BENCH_TIMING_MODE", "graphed")
    config = BenchmarkConfig(
        device=torch.device("cpu"),
        capture_input_hashes=not verify_output_only,
        capture_verify_output=verify_output_only,
    )
    harness = BenchmarkHarness(mode=BenchmarkMode.CUSTOM, config=config)
    with pytest.raises(RuntimeError, match="Use default timing for verified comparisons"):
        harness._benchmark_custom(_PlainBenchmark().benchmark_fn, config)


@pytest.mark.parametrize("benchmark_type", [_NeedsPreparation, _NeedsFinalization])
def test_harness_graph_replay_cannot_bypass_timed_hooks(benchmark_type):
    config = BenchmarkConfig(device=torch.device("cpu"), enable_cuda_graph=True)
    harness = BenchmarkHarness(mode=BenchmarkMode.CUSTOM, config=config)
    with pytest.raises(RuntimeError, match="CUDA Graph timing cannot run this benchmark's per-iteration hooks"):
        harness._benchmark_custom(benchmark_type().benchmark_fn, config)


def test_requested_harness_graph_capture_failure_cannot_measure_eager(monkeypatch):
    config = BenchmarkConfig(
        device=torch.device("cuda"),
        enable_cuda_graph=True,
        cuda_graph_warmup_iters=1,
        timing_method="wall_clock",
        reset_memory_pool=False,
        track_memory_allocations=False,
        monitor_gpu_state=False,
        monitor_backend_policy=False,
        audit_stream_sync=False,
        clear_l2_cache=False,
    )
    harness = BenchmarkHarness(mode=BenchmarkMode.CUSTOM, config=config)
    calls = []

    def workload():
        calls.append("warmup")

    def capture_failure(*args, **kwargs):
        raise RuntimeError("capture fault")

    monkeypatch.setattr(harness, "_ensure_runtime_initialized", lambda: None)
    monkeypatch.setattr(
        validity_checks, "validate_environment", lambda **kwargs: SimpleNamespace(warnings=[], notices=[], errors=[])
    )
    stream = SimpleNamespace(cuda_stream=1, wait_stream=lambda _other: None)
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kwargs: stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _device: stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda _stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _device: None)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", object)
    monkeypatch.setattr(torch.cuda, "graph", capture_failure)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match="Harness CUDA Graph capture failed: capture fault"):
        harness._benchmark_custom(workload, config)
    assert calls == ["warmup", "warmup"]


def test_standalone_timing_runs_hooks_on_the_selected_device(monkeypatch, capsys):
    calls = []

    class CpuBenchmark(BaseBenchmark):
        use_reported_time = True
        last_time_ms = 3.25

        def setup(self):
            self.device = torch.device("cpu")
            calls.append("setup")

        def prepare_timed_iteration(self):
            calls.append("prepare")

        def benchmark_fn(self):
            calls.append("work")

        def finalize_iteration_metrics(self):
            assert self._last_elapsed_ms == self.last_time_ms
            assert self._last_wall_elapsed_ms >= 0
            calls.append("finalize")

        def teardown(self):
            calls.append("teardown")

    def fail_cuda(*args, **kwargs):
        pytest.fail("A CPU workload should not use CUDA for standalone timing")

    monkeypatch.setattr(sys, "argv", ["standalone"])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", fail_cuda)
    monkeypatch.setattr(torch.cuda, "Event", fail_cuda)
    benchmark_main(CpuBenchmark, iterations=2, warmup=1, force_sync=True)
    assert calls == ["setup", "work", "prepare", "work", "finalize", "prepare", "work", "finalize", "teardown"]
    assert "3.250 ms/iter" in capsys.readouterr().out
