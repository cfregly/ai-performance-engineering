"""Python harness wrapper for ch07's optimized_transpose_padded.cu."""

from __future__ import annotations
from typing import Optional

from pathlib import Path

from core.harness.benchmark_harness import BaseBenchmark
from core.benchmark.cuda_binary_benchmark import (
    CudaBinaryBenchmark,
    NativeCaptureSpec,
    NativeTensorCaptureSpec,
)


class OptimizedTransposePaddedBenchmark(CudaBinaryBenchmark):
    """Wraps the padded tiled transpose kernel."""

    def __init__(self) -> None:
        chapter_dir = Path(__file__).parent
        width = 4096
        matrix_bytes = width * width * 4
        super().__init__(
            chapter_dir=chapter_dir,
            binary_name="optimized_transpose_padded",
            friendly_name="Optimized Transpose Padded",
            iterations=3,
            warmup=5,
            timeout_seconds=90,
            time_regex=r"(?m)^TIME_MS: ([0-9.]+)$",
            workload_params={
                "width": width,
                "dtype": "float32",
                "timed_iterations": 200,
            },
            capture_spec=NativeCaptureSpec(
                inputs=(
                    NativeTensorCaptureSpec("x", "float32", (width, width)),
                ),
                outputs=(NativeTensorCaptureSpec("y", "float32", (width, width)),),
            ),
        )
        self.register_workload_metadata(bytes_per_iteration=float(matrix_bytes * 2))

    def get_custom_metrics(self) -> Optional[dict]:
        """Return memory access metrics."""
        return None

    def get_output_tolerance(self) -> tuple[float, float]:
        return (0.0, 0.0)


def get_benchmark() -> OptimizedTransposePaddedBenchmark:
    """Factory for discover_benchmarks()."""
    return OptimizedTransposePaddedBenchmark()


