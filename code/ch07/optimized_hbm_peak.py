"""Python harness wrapper for optimized_hbm_peak.cu."""

from __future__ import annotations
from typing import Optional

from pathlib import Path

from core.harness.benchmark_harness import BaseBenchmark
from core.benchmark.cuda_binary_benchmark import (
    CudaBinaryBenchmark,
    NativeCaptureSpec,
    NativeTensorCaptureSpec,
)


class OptimizedHbmPeakBenchmark(CudaBinaryBenchmark):
    """Wraps the optimized CUDA binary."""

    def __init__(self) -> None:
        chapter_dir = Path(__file__).parent
        size_bytes = 512 * 1024 * 1024
        super().__init__(
            chapter_dir=chapter_dir,
            binary_name="optimized_hbm_peak",
            friendly_name="Optimized Hbm Peak",
            iterations=5,
            warmup=5,
            timeout_seconds=180,
            time_regex=r"(?m)^TIME_MS: ([0-9.]+)$",
            workload_params={
                "bytes": size_bytes,
                "dtype": "float32",
                "timed_iterations": 10,
            },
            capture_spec=NativeCaptureSpec(
                inputs=(
                    NativeTensorCaptureSpec("x", "float32", (size_bytes // 4,)),
                ),
                outputs=(NativeTensorCaptureSpec("y", "float32", (size_bytes // 4,)),),
            ),
        )
        self.register_workload_metadata(bytes_per_iteration=float(size_bytes * 2))

    def get_custom_metrics(self) -> Optional[dict]:
        return None


    def get_output_tolerance(self) -> tuple[float, float]:
        return (0.0, 0.0)


def get_benchmark() -> BaseBenchmark:
    return OptimizedHbmPeakBenchmark()


