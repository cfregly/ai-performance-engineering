"""Python harness wrapper for optimized_warp_specialized_multistream.cu."""

from __future__ import annotations
from typing import Optional

from pathlib import Path

from core.harness.benchmark_harness import BaseBenchmark
from core.benchmark.cuda_binary_benchmark import (
    CudaBinaryBenchmark,
    NativeCaptureSpec,
    NativeTensorCaptureSpec,
)


class OptimizedWarpSpecializedMultistreamBenchmark(CudaBinaryBenchmark):
    """Wraps the optimized CUDA binary."""

    def __init__(self) -> None:
        tile = 32
        threads = 96
        batches = 4096
        chapter_dir = Path(__file__).parent
        super().__init__(
            chapter_dir=chapter_dir,
            binary_name="optimized_warp_specialized_multistream",
            friendly_name="Optimized Warp Specialized Multistream",
            iterations=5,
            warmup=5,
            timeout_seconds=180,
            time_regex=r"(?m)^TIME_MS: ([0-9.]+)$",
            workload_params={
                "TILE": tile,
                "THREADS": threads,
                "batches": batches,
                "dtype": 'float32',
            },
            capture_spec=NativeCaptureSpec(
                inputs=(
                    NativeTensorCaptureSpec("A", "float32", (batches, tile, tile)),
                    NativeTensorCaptureSpec("B", "float32", (batches, tile, tile)),
                ),
                outputs=(NativeTensorCaptureSpec("C", "float32", (batches, tile, tile)),),
            ),
        )
        bytes_per_iteration = float(batches * tile * tile * 3 * 4)
        self.register_workload_metadata(bytes_per_iteration=bytes_per_iteration, requests_per_iteration=1.0)

    def get_custom_metrics(self) -> Optional[dict]:
        return None


    def get_output_tolerance(self) -> tuple[float, float]:
        return (0.0, 0.0)


def get_benchmark() -> BaseBenchmark:
    return OptimizedWarpSpecializedMultistreamBenchmark()

