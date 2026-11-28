"""Python harness wrapper for optimized_cublaslt_gemm_fp8.cu."""

from __future__ import annotations
from typing import Optional

from pathlib import Path

from ch09.native_gemm_workload import (
    dense_gemm_capture_spec,
    register_reported_gemm_workload,
)
from core.harness.benchmark_harness import BaseBenchmark
from core.benchmark.cuda_binary_benchmark import CudaBinaryBenchmark


class OptimizedCublasltGemmFp8Benchmark(CudaBinaryBenchmark):
    """Wraps the optimized CUDA binary."""

    def __init__(self) -> None:
        chapter_dir = Path(__file__).parent
        super().__init__(
            chapter_dir=chapter_dir,
            binary_name="optimized_cublaslt_gemm_fp8",
            friendly_name="Optimized Cublaslt Gemm Fp8",
            iterations=1,
            warmup=5,
            timeout_seconds=180,
            time_regex=r"(?m)^cuBLASLt FP8 GEMM \(tensor cores\): ([0-9.eE+-]+) ms$",
            workload_params={
                "M": 4096,
                "N": 4096,
                "K": 4096,
                "kIterations": 10,
                "kBatchCount": 8,
                "dtype": 'fp8',
            },
            capture_spec=dense_gemm_capture_spec(
                (4096, 4096, 4096),
                input_dtype="uint8",
                output_dtype="float16",
                batch_count=8,
            ),
        )
        register_reported_gemm_workload(self, shapes=((4096, 4096, 4096),))

    def get_custom_metrics(self) -> Optional[dict]:
        return None


def get_benchmark() -> BaseBenchmark:
    return OptimizedCublasltGemmFp8Benchmark()


