"""Per-invocation liveness checks for the simple Chapter 12 graph pair."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path

import pytest
import torch

from ch12.baseline_cuda_graphs import BaselineCudaGraphsBenchmark
from ch12.optimized_cuda_graphs import OptimizedCudaGraphsBenchmark
from ch12.optimized_cuda_graphs_router import CUDAGraphRouterBenchmark
from core.harness.benchmark_harness import BenchmarkConfig, BenchmarkHarness


CODE_ROOT = Path(__file__).resolve().parents[1]


class _GraphExtension:
    def __init__(self) -> None:
        self.write_output = False

    def _run(
        self,
        source: torch.Tensor,
        output: torch.Tensor,
        iterations: int,
    ) -> None:
        if self.write_output:
            output.copy_(source).add_(1.0)
            output.reshape(-1)[0] = float(iterations)

    def separate_kernel_launches(
        self,
        source: torch.Tensor,
        output: torch.Tensor,
        iterations: int,
    ) -> None:
        self._run(source, output, iterations)

    def graph_replay(
        self,
        source: torch.Tensor,
        output: torch.Tensor,
        iterations: int,
    ) -> None:
        self._run(source, output, iterations)


class _CrossedSampleExtension:
    def __init__(self) -> None:
        self.measured_calls = 0

    def separate_kernel_launches(
        self,
        source: torch.Tensor,
        output: torch.Tensor,
        iterations: int,
    ) -> None:
        if bool(torch.isnan(output).any()):
            self.measured_calls += 1
            if self.measured_calls == 1:
                return
        output.copy_(source)
        output.reshape(-1)[0] = float(iterations)


class _CrossedSampleHarnessBenchmark(BaselineCudaGraphsBenchmark):
    allow_cpu = True

    def setup(self) -> None:
        self.device = torch.device("cpu")
        self.N = 4
        self.iterations = 4
        self._verify_input = torch.arange(self.N, dtype=torch.float32)
        self.data = torch.zeros_like(self._verify_input)
        self._verify_output_buffer = torch.empty_like(self.data)
        self._extension = _CrossedSampleExtension()


@pytest.mark.parametrize(
    "benchmark_type",
    (
        BaselineCudaGraphsBenchmark,
        OptimizedCudaGraphsBenchmark,
        CUDAGraphRouterBenchmark,
    ),
)
def test_later_good_graph_invocation_cannot_hide_an_earlier_missing_write(
    benchmark_type: type,
) -> None:
    benchmark = benchmark_type()
    benchmark.device = torch.device("cpu")
    benchmark.iterations = 4
    benchmark._verify_input = torch.arange(12, dtype=torch.float32)
    benchmark.data = torch.full_like(benchmark._verify_input, 41.0)
    benchmark._verify_output_buffer = torch.empty_like(benchmark.data)
    benchmark._extension = _GraphExtension()
    benchmark._nvtx_range = lambda name: nullcontext()

    benchmark.prepare_timed_iteration()
    benchmark.benchmark_fn()
    with pytest.raises(
        RuntimeError,
        match="Timed CUDA-graph workload left unwritten output values",
    ):
        benchmark.finalize_iteration_metrics()

    benchmark.prepare_timed_iteration()
    benchmark._extension.write_output = True
    benchmark.benchmark_fn()
    assert benchmark.finalize_iteration_metrics() is None
    benchmark.capture_verification_payload()

    expected = benchmark._verify_input + 1.0
    expected[0] = float(benchmark.iterations)
    torch.testing.assert_close(
        benchmark.get_verify_output(),
        expected,
        rtol=0.0,
        atol=0.0,
    )


@pytest.mark.parametrize(
    "benchmark_type",
    (
        BaselineCudaGraphsBenchmark,
        OptimizedCudaGraphsBenchmark,
        CUDAGraphRouterBenchmark,
    ),
)
def test_graph_finalizer_rejects_a_wrong_completed_iteration_count(
    benchmark_type: type,
) -> None:
    benchmark = benchmark_type()
    benchmark.device = torch.device("cpu")
    benchmark.iterations = 4
    benchmark.data = torch.ones(12, dtype=torch.float32)
    benchmark.data[0] = 3.0

    with pytest.raises(RuntimeError, match="completed 3 of 4 iterations"):
        benchmark.finalize_iteration_metrics()


def test_harness_stops_before_a_later_sample_can_replace_the_failure() -> None:
    config = BenchmarkConfig(
        device=torch.device("cpu"),
        iterations=2,
        warmup=5,
        use_subprocess=False,
        enable_profiling=False,
        enable_memory_tracking=False,
        enforce_environment_validation=False,
    )
    harness = BenchmarkHarness(config=config)
    harness._ensure_runtime_initialized()
    benchmark = _CrossedSampleHarnessBenchmark()

    result = harness.benchmark(benchmark)

    assert any(
        "Timed CUDA-graph workload left unwritten output values" in error
        for error in result.errors
    )
    assert isinstance(benchmark._extension, _CrossedSampleExtension)
    assert benchmark._extension.measured_calls == 1


@pytest.mark.parametrize(
    "relative_path",
    (
        "ch12/baseline_cuda_graphs.py",
        "ch12/optimized_cuda_graphs.py",
        "ch12/optimized_cuda_graphs_router.py",
    ),
)
def test_graph_invocation_check_stays_outside_timed_work(
    relative_path: str,
) -> None:
    source = (CODE_ROOT / relative_path).read_text(encoding="utf-8")
    measured_body = source.split("def benchmark_fn", maxsplit=1)[1].split(
        "def finalize_iteration_metrics",
        maxsplit=1,
    )[0]
    finalize_body = source.split("def finalize_iteration_metrics", maxsplit=1)[1].split(
        "def capture_verification_payload",
        maxsplit=1,
    )[0]

    assert "require_complete_measured_invocation(" not in measured_body
    assert "require_complete_measured_invocation(" in finalize_body
