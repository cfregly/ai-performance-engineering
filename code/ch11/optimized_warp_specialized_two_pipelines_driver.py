"""Python harness wrapper for optimized_warp_specialized_two_pipelines_driver.cu."""

from __future__ import annotations
from typing import Optional

from pathlib import Path

from core.harness.benchmark_harness import BaseBenchmark
from core.benchmark.cuda_binary_benchmark import (
    CudaBinaryBenchmark,
    NativeCaptureSpec,
    NativeTensorCaptureSpec,
)


class OptimizedWarpSpecializedTwoPipelinesDriverBenchmark(CudaBinaryBenchmark):
    """Wraps the optimized CUDA binary."""

    def __init__(self) -> None:
        tiles = 128
        tile_elems = 1024
        chapter_dir = Path(__file__).parent
        super().__init__(
            chapter_dir=chapter_dir,
            binary_name="optimized_warp_specialized_two_pipelines_driver",
            friendly_name="Optimized Warp Specialized Two Pipelines Driver",
            iterations=5,
            warmup=5,
            timeout_seconds=180,
            time_regex=r"(?m)^TIME_MS: ([0-9.]+)$",
            workload_params={
                "tiles": tiles,
                "tile_elems": tile_elems,
                "num_streams": 2,
                "dtype": "float32",
            },
            capture_spec=NativeCaptureSpec(
                inputs=(
                    NativeTensorCaptureSpec("A", "float32", (tiles, tile_elems)),
                    NativeTensorCaptureSpec("B", "float32", (tiles, tile_elems)),
                ),
                outputs=(NativeTensorCaptureSpec("C", "float32", (tiles, tile_elems)),),
            ),
        )
        bytes_per_iteration = float(tiles * tile_elems * 3 * 4)
        self.register_workload_metadata(bytes_per_iteration=bytes_per_iteration, requests_per_iteration=1.0)

    def get_custom_metrics(self) -> Optional[dict]:
        return None


    def get_output_tolerance(self) -> tuple[float, float]:
        return (0.0, 0.0)


def get_benchmark() -> BaseBenchmark:
    return OptimizedWarpSpecializedTwoPipelinesDriverBenchmark()

