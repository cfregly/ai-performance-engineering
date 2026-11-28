"""Python harness wrapper for ch07's baseline_copy_scalar.cu."""

from __future__ import annotations
from typing import Optional

from pathlib import Path

from core.harness.benchmark_harness import BaseBenchmark
from core.benchmark.cuda_binary_benchmark import (
    CudaBinaryBenchmark,
    NativeCaptureSpec,
    NativeTensorCaptureSpec,
)


class BaselineCopyScalarBenchmark(CudaBinaryBenchmark):
    """Wraps the scalar copy kernel."""

    def __init__(self) -> None:
        chapter_dir = Path(__file__).parent
        num_floats = 64 * 1024 * 1024
        super().__init__(
            chapter_dir=chapter_dir,
            binary_name="baseline_copy_scalar",
            friendly_name="Baseline Copy Scalar",
            iterations=3,
            warmup=5,
            timeout_seconds=90,
            time_regex=r"TIME_MS:\s*([0-9.]+)",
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


def get_benchmark() -> BaselineCopyScalarBenchmark:
    """Factory for discover_benchmarks()."""
    return BaselineCopyScalarBenchmark()


