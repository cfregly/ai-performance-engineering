"""Python harness wrapper for optimized_tma_bulk_tensor_2d.cu."""

from __future__ import annotations
from typing import Optional

from pathlib import Path

from core.benchmark.cuda_binary_benchmark import (
    CudaBinaryBenchmark,
    NativeCaptureSpec,
    NativeTensorCaptureSpec,
)


class OptimizedTMABulkTensor2D(CudaBinaryBenchmark):
    """Wraps the cp.async.bulk.tensor 2D path (TMA-backed)."""

    def __init__(self) -> None:
        chapter_dir = Path(__file__).parent
        width = 2048
        height = 2048
        tile_m = 128
        tile_n = 64
        bytes_per_matrix = width * height * 4
        super().__init__(
            chapter_dir=chapter_dir,
            binary_name="optimized_tma_bulk_tensor_2d",
            friendly_name="Optimized Tma Bulk Tensor 2D",
            iterations=3,
            warmup=5,
            timeout_seconds=120,
            require_tma_instructions=True,
            time_regex=r"(?m)^TIME_MS: ([0-9.]+)$",
            workload_params={
                "width": width,
                "height": height,
                "tile_m": tile_m,
                "tile_n": tile_n,
                "dtype": "float32",
                "timed_iterations": 10,
            },
            capture_spec=NativeCaptureSpec(
                inputs=(NativeTensorCaptureSpec("x", "float32", (height, width)),),
                outputs=(NativeTensorCaptureSpec("y", "float32", (height, width)),),
            ),
        )
        self.register_workload_metadata(bytes_per_iteration=float(bytes_per_matrix * 2))

    def get_custom_metrics(self) -> Optional[dict]:
        """Return memory access metrics."""
        return None

    def get_output_tolerance(self) -> tuple[float, float]:
        return (0.0, 0.0)


def get_benchmark() -> OptimizedTMABulkTensor2D:
    """Factory for discover_benchmarks()."""
    return OptimizedTMABulkTensor2D()
