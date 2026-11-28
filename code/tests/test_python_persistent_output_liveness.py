"""Regressions for Python benchmarks with setup-populated output buffers."""

from __future__ import annotations

import importlib
from contextlib import nullcontext

import pytest
import torch

from ch12.baseline_cuda_graphs import BaselineCudaGraphsBenchmark
from ch12.optimized_cuda_graphs import OptimizedCudaGraphsBenchmark
from ch12.optimized_cuda_graphs_router import CUDAGraphRouterBenchmark
from core.harness.benchmark_harness import BenchmarkConfig, BenchmarkHarness
from labs.moe_cuda.baseline_kv_transfer import BaselineKVTransferBenchmark
from labs.moe_cuda.optimized_kv_transfer import OptimizedKVTransferBenchmark
from labs.moe_cuda.optimized_kv_transfer_direct import DirectKVTransferBenchmark
from labs.moe_cuda.optimized_kv_transfer_direct_graphs import (
    DirectGraphedKVTransferBenchmark,
)
from labs.moe_cuda.optimized_kv_transfer_graphs import GraphedKVTransferBenchmark


class _GraphExtension:
    def __init__(self, *, write_output: bool, iteration_delta: int = 0) -> None:
        self.write_output = write_output
        self.iteration_delta = iteration_delta

    def _run(
        self,
        source: torch.Tensor,
        output: torch.Tensor,
        iterations: int,
    ) -> None:
        if self.write_output:
            output.copy_(source).add_(1.0)
            output.reshape(-1)[0] = float(iterations + self.iteration_delta)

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


@pytest.mark.parametrize(
    "module_name",
    (
        "ch12.baseline_cuda_graphs",
        "ch12.optimized_cuda_graphs",
        "ch12.optimized_cuda_graphs_router",
        "labs.moe_cuda.baseline_kv_transfer",
        "labs.moe_cuda.optimized_kv_transfer",
        "labs.moe_cuda.baseline_kv_transfer_direct",
        "labs.moe_cuda.optimized_kv_transfer_direct",
        "labs.moe_cuda.baseline_kv_transfer_direct_graphs",
        "labs.moe_cuda.optimized_kv_transfer_direct_graphs",
        "labs.moe_cuda.optimized_kv_transfer_graphs",
    ),
)
def test_supported_python_entrypoints_expose_output_liveness_hook(
    module_name: str,
) -> None:
    benchmark = importlib.import_module(module_name).get_benchmark()

    assert callable(benchmark.prepare_timed_iteration)
    assert callable(benchmark.capture_verification_payload)


@pytest.mark.parametrize(
    "benchmark_type",
    (
        BaselineCudaGraphsBenchmark,
        OptimizedCudaGraphsBenchmark,
        CUDAGraphRouterBenchmark,
    ),
)
def test_ch12_capture_rejects_setup_output_when_timed_write_is_lost(
    benchmark_type: type,
) -> None:
    benchmark = benchmark_type()
    benchmark.device = torch.device("cpu")
    benchmark._verify_input = torch.arange(12, dtype=torch.float32)
    benchmark.data = benchmark._verify_input.add(1.0)
    benchmark._verify_output_buffer = torch.empty_like(benchmark.data)
    benchmark._extension = _GraphExtension(write_output=False)
    benchmark._nvtx_range = lambda name: nullcontext()

    benchmark.prepare_timed_iteration()
    benchmark.benchmark_fn()

    with pytest.raises(
        RuntimeError,
        match="Timed CUDA-graph workload left unwritten output values",
    ):
        benchmark.capture_verification_payload()


@pytest.mark.parametrize(
    "benchmark_type",
    (
        BaselineCudaGraphsBenchmark,
        OptimizedCudaGraphsBenchmark,
        CUDAGraphRouterBenchmark,
    ),
)
def test_ch12_capture_keeps_the_complete_measured_output(
    benchmark_type: type,
) -> None:
    benchmark = benchmark_type()
    benchmark.device = torch.device("cpu")
    benchmark._verify_input = torch.arange(12, dtype=torch.float32)
    benchmark.data = torch.full_like(benchmark._verify_input, 99.0)
    benchmark._verify_output_buffer = torch.empty_like(benchmark.data)
    benchmark._extension = _GraphExtension(write_output=True)
    benchmark._nvtx_range = lambda name: nullcontext()

    benchmark.prepare_timed_iteration()
    benchmark.benchmark_fn()
    benchmark.capture_verification_payload()

    output = benchmark.get_verify_output()
    assert output.numel() == benchmark._verify_input.numel()
    expected = benchmark._verify_input + 1.0
    expected[0] = float(benchmark.iterations)
    torch.testing.assert_close(
        output,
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
def test_ch12_capture_rejects_a_missing_measured_iteration(
    benchmark_type: type,
) -> None:
    benchmark = benchmark_type()
    benchmark.device = torch.device("cpu")
    benchmark.iterations = 4
    benchmark._verify_input = torch.arange(12, dtype=torch.float32)
    benchmark.data = torch.empty_like(benchmark._verify_input)
    benchmark._verify_output_buffer = torch.empty_like(benchmark.data)
    benchmark._extension = _GraphExtension(write_output=True, iteration_delta=-1)
    benchmark._nvtx_range = lambda name: nullcontext()

    benchmark.prepare_timed_iteration()
    benchmark.benchmark_fn()

    with pytest.raises(
        RuntimeError,
        match="completed 3 of 4 iterations",
    ):
        benchmark.capture_verification_payload()


@pytest.mark.parametrize(
    "benchmark_type",
    (
        BaselineKVTransferBenchmark,
        OptimizedKVTransferBenchmark,
        DirectKVTransferBenchmark,
        GraphedKVTransferBenchmark,
        DirectGraphedKVTransferBenchmark,
    ),
)
def test_kv_transfer_capture_rejects_preparation_output_when_timed_write_is_lost(
    benchmark_type: type,
) -> None:
    benchmark = benchmark_type()
    benchmark.device = torch.device("cpu")
    benchmark.num_chunks = 2
    benchmark.input_chunks = torch.randn(2, 3, 4)
    benchmark.weight = torch.randn(4, 4)
    benchmark.kv_dest = torch.matmul(benchmark.input_chunks, benchmark.weight)
    benchmark.output = benchmark.kv_dest
    workspace = None
    if hasattr(benchmark, "workspace"):
        workspace = benchmark.workspace = benchmark.kv_dest.clone()

    benchmark.prepare_timed_iteration()
    if workspace is not None:
        torch.matmul(benchmark.input_chunks, benchmark.weight, out=workspace)
    benchmark.output = benchmark.kv_dest

    with pytest.raises(
        RuntimeError,
        match="Timed KV transfer left unwritten destination values",
    ):
        benchmark.capture_verification_payload()


@pytest.mark.parametrize(
    "benchmark_type",
    (
        BaselineKVTransferBenchmark,
        OptimizedKVTransferBenchmark,
        DirectKVTransferBenchmark,
        GraphedKVTransferBenchmark,
        DirectGraphedKVTransferBenchmark,
    ),
)
def test_kv_transfer_capture_keeps_the_complete_measured_output(
    benchmark_type: type,
) -> None:
    benchmark = benchmark_type()
    benchmark.device = torch.device("cpu")
    benchmark.num_chunks = 2
    benchmark.input_chunks = torch.randn(2, 3, 4)
    benchmark.weight = torch.randn(4, 4)
    benchmark.kv_dest = torch.full_like(benchmark.input_chunks, 99.0)
    benchmark.output = benchmark.kv_dest

    expected = torch.matmul(benchmark.input_chunks, benchmark.weight)
    workspace = None
    if hasattr(benchmark, "workspace"):
        workspace = benchmark.workspace = torch.empty_like(benchmark.kv_dest)
    benchmark.prepare_timed_iteration()
    if workspace is not None:
        torch.matmul(benchmark.input_chunks, benchmark.weight, out=workspace)
        benchmark.kv_dest.copy_(workspace)
    else:
        torch.matmul(benchmark.input_chunks, benchmark.weight, out=benchmark.kv_dest)
    benchmark.finalize_iteration_metrics()
    benchmark.output = benchmark.kv_dest
    benchmark.capture_verification_payload()

    output = benchmark.get_verify_output()
    assert output.numel() == expected.numel()
    torch.testing.assert_close(output, expected, rtol=0.0, atol=0.0)



class _CPUKVTransferBenchmark(BaselineKVTransferBenchmark):
    allow_cpu = True

    def __init__(self, *, corrupt_later_copy: bool) -> None:
        super().__init__()
        self.corrupt_later_copy = corrupt_later_copy
        self.prepared_samples = 0
        self.warmup_wrote_workspace = False

    def setup(self) -> None:
        self.input_chunks = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
        self.num_chunks = self.input_chunks.shape[0]
        self.weight = torch.eye(4)
        self.workspace = torch.empty_like(self.input_chunks)
        self.kv_dest = torch.empty_like(self.input_chunks)
        self._chunk_triplets = list(zip(self.input_chunks, self.workspace, self.kv_dest, strict=True))

    def prepare_timed_iteration(self) -> None:
        if self.prepared_samples == 0:
            self.warmup_wrote_workspace = torch.equal(self.workspace, self.input_chunks)
        super().prepare_timed_iteration()
        self.prepared_samples += 1

    def benchmark_fn(self) -> None:
        super().benchmark_fn()
        if self.corrupt_later_copy and self.prepared_samples == 2:
            self.kv_dest[-1, -1, -1] += 0.25


@pytest.mark.parametrize(
    ("fault", "bad_sample", "expected_error"),
    (
        ("missing_gemm", 1, "left unwritten GEMM workspace values"),
        ("changed_copy", 2, "Timed KV destination differs from the measured GEMM workspace"),
    ),
)
def test_kv_transfer_harness_rejects_the_affected_timed_sample(
    monkeypatch, fault: str, bad_sample: int, expected_error: str
) -> None:
    benchmark = _CPUKVTransferBenchmark(corrupt_later_copy=fault == "changed_copy")
    benchmark.device = torch.device("cpu")
    matmul = torch.matmul

    def maybe_drop_measured_gemm(input_tensor, weight, *, out=None):
        if (
            fault == "missing_gemm"
            and benchmark.prepared_samples == 1
            and out is benchmark._chunk_triplets[-1][1]
        ):
            return out
        return matmul(input_tensor, weight, out=out)

    monkeypatch.setattr(torch, "matmul", maybe_drop_measured_gemm)
    config = BenchmarkConfig(
        device=torch.device("cpu"),
        iterations=3,
        warmup=5,
        use_subprocess=False,
        enable_profiling=False,
        enable_memory_tracking=False,
        enforce_environment_validation=False,
    )
    harness = BenchmarkHarness(config=config)
    harness._ensure_runtime_initialized()
    result = harness.benchmark(benchmark)

    assert benchmark.warmup_wrote_workspace
    assert benchmark.prepared_samples == bad_sample
    assert result.timing.iterations == 0
    assert any(expected_error in error for error in result.errors)
