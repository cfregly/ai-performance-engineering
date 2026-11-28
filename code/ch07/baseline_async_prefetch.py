"""Harness wrapper for the synchronous tiled memory pipeline."""

from __future__ import annotations

from pathlib import Path

from core.benchmark.cuda_binary_benchmark import (
    CudaBinaryBenchmark,
    NativeCaptureSpec,
    NativeTensorCaptureSpec,
)


ASYNC_PREFETCH_WORKLOAD = {
    "N": 64 * 1024 * 1024,
    "tile_size": 4096,
    "dtype": "float32",
    "timed_iterations": 20,
}
ASYNC_PREFETCH_BYTES_PER_ITERATION = float(ASYNC_PREFETCH_WORKLOAD["N"] * 8)
ASYNC_PREFETCH_CAPTURE = NativeCaptureSpec(
    inputs=(NativeTensorCaptureSpec("x", "float32", (ASYNC_PREFETCH_WORKLOAD["N"],)),),
    outputs=(NativeTensorCaptureSpec("y", "float32", (ASYNC_PREFETCH_WORKLOAD["N"],)),),
)


class BaselineAsyncPrefetchBenchmark(CudaBinaryBenchmark):
    """Time synchronous loading and arithmetic on each block's tile range."""

    def __init__(self) -> None:
        super().__init__(
            chapter_dir=Path(__file__).parent,
            binary_name="baseline_async_prefetch",
            friendly_name="Baseline Async Prefetch",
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


def get_benchmark() -> BaselineAsyncPrefetchBenchmark:
    return BaselineAsyncPrefetchBenchmark()
