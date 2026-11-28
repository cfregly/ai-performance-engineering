"""Only timing modes with per-iteration hooks can verify a hook-dependent run."""

import pytest
import torch

from core.harness.benchmark_harness import BaseBenchmark, BenchmarkConfig, BenchmarkHarness, BenchmarkMode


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


def test_verified_comparison_cannot_take_outputs_after_graphed_supplement(monkeypatch):
    monkeypatch.setenv("AISP_BENCH_TIMING_MODE", "graphed")
    config = BenchmarkConfig(device=torch.device("cpu"), capture_input_hashes=True)
    harness = BenchmarkHarness(mode=BenchmarkMode.CUSTOM, config=config)
    with pytest.raises(RuntimeError, match="Use default timing for verified comparisons"):
        harness._benchmark_custom(_PlainBenchmark().benchmark_fn, config)


@pytest.mark.parametrize("benchmark_type", [_NeedsPreparation, _NeedsFinalization])
def test_harness_graph_replay_cannot_bypass_timed_hooks(benchmark_type):
    config = BenchmarkConfig(device=torch.device("cpu"), enable_cuda_graph=True)
    harness = BenchmarkHarness(mode=BenchmarkMode.CUSTOM, config=config)
    with pytest.raises(RuntimeError, match="CUDA Graph timing cannot run this benchmark's per-iteration hooks"):
        harness._benchmark_custom(benchmark_type().benchmark_fn, config)
