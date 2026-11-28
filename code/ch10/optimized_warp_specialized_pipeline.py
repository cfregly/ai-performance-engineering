"""Python harness wrapper for optimized_warp_specialized_pipeline.cu."""

from __future__ import annotations
from typing import Optional

from pathlib import Path

from core.harness.benchmark_harness import BaseBenchmark
from core.benchmark.cuda_binary_benchmark import (
    CudaBinaryBenchmark,
    NativeCaptureSpec,
    NativeTensorCaptureSpec,
)


class OptimizedWarpSpecializedPipelineBenchmark(CudaBinaryBenchmark):
    """Wraps the optimized CUDA binary."""

    def __init__(self) -> None:
        chapter_dir = Path(__file__).parent
        tile_size = 64
        tiles = 512
        elements = tiles * tile_size * tile_size
        super().__init__(
            chapter_dir=chapter_dir,
            binary_name="optimized_warp_specialized_pipeline",
            friendly_name="Optimized Warp Specialized Pipeline",
            iterations=5,
            warmup=5,
            timeout_seconds=180,
            time_regex=r"(?m)^optimized_warp_specialized_pipeline: [0-9]+ tiles, ([0-9.]+) ms",
            workload_params={
                "TILE_SIZE": tile_size,
                "tiles": tiles,
                "batch_size": 1,
                "elements": elements,
            },
            capture_spec=NativeCaptureSpec(
                inputs=(
                    NativeTensorCaptureSpec(
                        "A", "float32", (tiles, tile_size, tile_size)
                    ),
                    NativeTensorCaptureSpec(
                        "B", "float32", (tiles, tile_size, tile_size)
                    ),
                ),
                outputs=(
                    NativeTensorCaptureSpec(
                        "C", "float32", (tiles, tile_size, tile_size)
                    ),
                ),
            ),
        )
        self.register_workload_metadata(
            bytes_per_iteration=float(3 * elements * 4),
            custom_units_per_iteration=float(2 * tiles * tile_size**3),
            custom_unit_name="FLOPs",
        )

    def get_custom_metrics(self) -> Optional[dict]:
        from ch10.benchmark_metrics_common import compute_warp_specialization_metrics

        return compute_warp_specialization_metrics(
            self._workload_params,
            num_stages=2,
            producer_warps=1,
            compute_warps=1,
            consumer_warps=1,
            uses_pipeline_api=True,
            async_staging=True,
        )


def get_benchmark() -> BaseBenchmark:
    return OptimizedWarpSpecializedPipelineBenchmark()

