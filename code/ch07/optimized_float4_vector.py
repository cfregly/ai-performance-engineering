"""Python harness wrapper for optimized_float4_vector.cu - float4 loads."""

from __future__ import annotations
from typing import Optional

from pathlib import Path
from core.harness.benchmark_harness import BaseBenchmark
from core.benchmark.cuda_binary_benchmark import (
    CudaBinaryBenchmark,
    NativeCaptureSpec,
    NativeTensorCaptureSpec,
)
class OptimizedFloat4VectorBenchmark(CudaBinaryBenchmark):
    """Wraps the float4 vectorized-load benchmark."""

    def __init__(self) -> None:
        chapter_dir = Path(__file__).parent
        n_elems = 128 * 1024 * 1024
        bytes_per_array = n_elems * 4
        super().__init__(
            chapter_dir=chapter_dir,
            binary_name="optimized_float4_vector",
            friendly_name="Optimized Float4 Vector",
            iterations=3,
            warmup=5,
            timeout_seconds=120,
            time_regex=r"(?m)^TIME_MS: ([0-9.]+)$",
            workload_params={
                "N": n_elems,
                "dtype": "float32",
                "timed_iterations": 20,
            },
            capture_spec=NativeCaptureSpec(
                inputs=(
                    NativeTensorCaptureSpec("A", "float32", (n_elems,)),
                    NativeTensorCaptureSpec("B", "float32", (n_elems,)),
                ),
                outputs=(NativeTensorCaptureSpec("C", "float32", (n_elems,)),),
            ),
        )
        self.register_workload_metadata(bytes_per_iteration=float(bytes_per_array * 3))

    def get_custom_metrics(self) -> Optional[dict]:
        """Return memory access metrics."""
        return None
    def get_output_tolerance(self) -> tuple[float, float]:
        return (0.0, 0.0)


def get_benchmark() -> BaseBenchmark:
    """Factory for discover_benchmarks()."""
    return OptimizedFloat4VectorBenchmark()
