"""Python harness wrapper for ch07's optimized_copy_uncoalesced_coalesced.cu."""

from __future__ import annotations
from typing import Optional

from pathlib import Path

from core.harness.benchmark_harness import BaseBenchmark
from core.benchmark.cuda_binary_benchmark import (
    CudaBinaryBenchmark,
    NativeCaptureSpec,
    NativeTensorCaptureSpec,
)


class OptimizedCopyCoalescedBenchmark(CudaBinaryBenchmark):
    """Wraps the coalesced copy kernel."""

    def __init__(self) -> None:
        chapter_dir = Path(__file__).parent
        n_elems = 1 << 23
        repeat = 40
        super().__init__(
            chapter_dir=chapter_dir,
            binary_name="optimized_copy_uncoalesced_coalesced",
            friendly_name="Optimized Copy Uncoalesced Coalesced",
            iterations=3,
            warmup=5,
            timeout_seconds=90,
            time_regex=r"TIME_MS:\s*([0-9.]+)",
            workload_params={
                "N": n_elems,
                "repeat": repeat,
                "dtype": "float32",
                "timed_iterations": 40,
            },
            capture_spec=NativeCaptureSpec(
                inputs=(
                    NativeTensorCaptureSpec("x", "float32", (n_elems,)),
                ),
                outputs=(NativeTensorCaptureSpec("y", "float32", (n_elems,)),),
            ),
        )
        self.register_workload_metadata(
            bytes_per_iteration=float(n_elems * 8),
        )

    def get_custom_metrics(self) -> Optional[dict]:
        """Return memory access metrics."""
        return None

    def get_output_tolerance(self) -> tuple[float, float]:
        return (0.0, 0.0)


def get_benchmark() -> OptimizedCopyCoalescedBenchmark:
    """Factory for discover_benchmarks()."""
    return OptimizedCopyCoalescedBenchmark()


