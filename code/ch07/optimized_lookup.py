"""Python harness wrapper for ch07's layout-transformed lookup kernel."""

from __future__ import annotations
from typing import Optional

from pathlib import Path

from core.benchmark.cuda_binary_benchmark import (
    CudaBinaryBenchmark,
    NativeCaptureSpec,
    NativeTensorCaptureSpec,
)


class OptimizedLookupBenchmark(CudaBinaryBenchmark):
    """Wrap the lookup kernel after path-table layout transformation."""

    def __init__(self) -> None:
        chapter_dir = Path(__file__).parent
        n_elems = 1 << 20
        random_steps = 64
        iterations = 200
        bytes_per_element = (random_steps + 1) * 4  # random reads + write
        super().__init__(
            chapter_dir=chapter_dir,
            binary_name="optimized_lookup",
            friendly_name="Optimized Lookup (Pretransposed Paths)",
            iterations=3,
            warmup=5,
            timeout_seconds=90,
            time_regex=r"TIME_MS:\s*([0-9.]+)",
            workload_params={
                "N": n_elems,
                "random_steps": random_steps,
                "timed_iterations": iterations,
                "dtype": "float32",
            },
            capture_spec=NativeCaptureSpec(
                inputs=(
                    NativeTensorCaptureSpec("table", "float32", (n_elems,)),
                    NativeTensorCaptureSpec("indices", "int32", (n_elems,)),
                ),
                outputs=(NativeTensorCaptureSpec("sums", "float32", (n_elems,)),),
            ),
        )
        self.register_workload_metadata(
            bytes_per_iteration=float(n_elems * bytes_per_element),
        )

    def get_custom_metrics(self) -> Optional[dict]:
        """Expose the layout transformation so reports do not hide it."""
        return {
            "reads_per_output": 64.0,
            "layout_pretransposed": 1.0,
            "pointer_chase_in_kernel": 0.0,
        }

    def get_output_tolerance(self) -> tuple[float, float]:
        return (0.0, 0.0)


def get_benchmark() -> OptimizedLookupBenchmark:
    """Factory for discover_benchmarks()."""
    return OptimizedLookupBenchmark()
