"""Python harness wrapper for ch07's optimized_copy_scalar_vectorized.cu."""

from __future__ import annotations
from typing import Optional

from pathlib import Path

from core.harness.benchmark_harness import BaseBenchmark
from core.benchmark.cuda_binary_benchmark import (
    CudaBinaryBenchmark,
    NativeCaptureSpec,
    NativeTensorCaptureSpec,
)


class OptimizedCopyVectorizedBenchmark(CudaBinaryBenchmark):
    """Wraps the vectorized copy kernel that prints CUDA 13 timing."""

    def __init__(self) -> None:
        chapter_dir = Path(__file__).parent
        num_floats = 64 * 1024 * 1024
        super().__init__(
            chapter_dir=chapter_dir,
            binary_name="optimized_copy_scalar_vectorized",
            friendly_name="Optimized Copy Scalar Vectorized",
            iterations=3,
            warmup=5,
            timeout_seconds=120,
            time_regex=r"(?m)^TIME_MS: ([0-9.]+)$",
            workload_params={
                "N": num_floats,
                "dtype": "float32",
                "timed_iterations": 20,
            },
            capture_spec=NativeCaptureSpec(
                inputs=(
                    NativeTensorCaptureSpec("x", "float32", (num_floats,)),
                ),
                outputs=(NativeTensorCaptureSpec("y", "float32", (num_floats,)),),
            ),
        )
        self.register_workload_metadata(bytes_per_iteration=float(num_floats * 8))

    def get_custom_metrics(self) -> Optional[dict]:
        """Return memory access metrics."""
        return None

    def get_output_tolerance(self) -> tuple[float, float]:
        return (0.0, 0.0)


def get_benchmark() -> OptimizedCopyVectorizedBenchmark:
    """Factory for discover_benchmarks()."""
    return OptimizedCopyVectorizedBenchmark()


