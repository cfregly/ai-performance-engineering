"""Harness wrapper for the double-buffered tiled memory pipeline."""

from __future__ import annotations

from pathlib import Path

from ch07.baseline_async_prefetch import (
    ASYNC_PREFETCH_BYTES_PER_ITERATION,
    ASYNC_PREFETCH_CAPTURE,
    ASYNC_PREFETCH_WORKLOAD,
)
from core.benchmark.cuda_binary_benchmark import CudaBinaryBenchmark


class OptimizedAsyncPrefetchBenchmark(CudaBinaryBenchmark):
    """Overlap loading and arithmetic on the same tile ranges as the baseline."""

    def __init__(self) -> None:
        super().__init__(
            chapter_dir=Path(__file__).parent,
            binary_name="optimized_async_prefetch",
            friendly_name="Optimized Async Prefetch",
            iterations=3,
            warmup=5,
            timeout_seconds=120,
            time_regex=r"TIME_MS:\s*([0-9.]+)",
            workload_params=dict(ASYNC_PREFETCH_WORKLOAD),
            capture_spec=ASYNC_PREFETCH_CAPTURE,
        )
        self.register_workload_metadata(bytes_per_iteration=ASYNC_PREFETCH_BYTES_PER_ITERATION)

    def get_output_tolerance(self) -> tuple[float, float]:
        return (0.0, 0.0)


def get_benchmark() -> OptimizedAsyncPrefetchBenchmark:
    return OptimizedAsyncPrefetchBenchmark()
