"""Python harness wrapper for optimized_add_cuda_parallel.cu."""

from __future__ import annotations
from pathlib import Path
from typing import Optional

from core.benchmark.cuda_binary_benchmark import (
    CudaBinaryBenchmark,
    NativeCaptureSpec,
    NativeTensorCaptureSpec,
)
from core.harness.benchmark_harness import BaseBenchmark


class OptimizedAddCudaParallelBenchmark(CudaBinaryBenchmark):
    """Wraps the optimized CUDA add binary."""

    def __init__(self) -> None:
        chapter_dir = Path(__file__).parent
        n = 1_000_000
        bytes_per_iter = n * 3 * 4
        super().__init__(
            chapter_dir=chapter_dir,
            binary_name="optimized_add_cuda_parallel",
            friendly_name="Optimized Add CUDA (Parallel)",
            iterations=10,
            warmup=5,
            timeout_seconds=60,
            time_regex=r"TIME_MS:\s*([0-9.]+)",
            workload_params={
                "N": n,
                "dtype": "float32",
            },
            capture_spec=NativeCaptureSpec(
                inputs=(
                    NativeTensorCaptureSpec("A", "float32", (n,)),
                    NativeTensorCaptureSpec("B", "float32", (n,)),
                ),
                outputs=(NativeTensorCaptureSpec("C", "float32", (n,)),),
            ),
        )
        self.register_workload_metadata(bytes_per_iteration=float(bytes_per_iter))

    def get_custom_metrics(self) -> Optional[dict]:
        return None

    def get_output_tolerance(self) -> tuple[float, float]:
        return (0.0, 0.0)


def get_benchmark() -> BaseBenchmark:
    return OptimizedAddCudaParallelBenchmark()


