"""Python harness wrapper for optimized_micro_tiling_matmul.cu."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from core.benchmark.cuda_binary_benchmark import (
    CudaBinaryBenchmark,
    NativeCaptureSpec,
    NativeTensorCaptureSpec,
)


class OptimizedMicroTilingMatmulBenchmark(CudaBinaryBenchmark):
    """Wraps the shared-memory matmul in which each thread accumulates a register micro-tile."""

    def __init__(self) -> None:
        chapter_dir = Path(__file__).parent
        n = 2048
        timed_iterations = 10
        output_bytes = n * n * 4
        self._total_flops = float(2 * n * n * n)
        self._total_bytes = float(3 * output_bytes)
        super().__init__(
            chapter_dir=chapter_dir,
            binary_name="optimized_micro_tiling_matmul",
            friendly_name="Optimized Micro Tiling Matmul",
            iterations=1,
            warmup=5,
            timeout_seconds=120,
            time_regex=r"(?m)^Register micro-tiled matmul \([0-9]+x[0-9]+ outputs per thread\): ([0-9.eE+-]+) ms$",
            workload_params={
                "N": n,
                "timed_iterations": timed_iterations,
                "dtype": "float32",
            },
            capture_spec=NativeCaptureSpec(
                inputs=(
                    NativeTensorCaptureSpec("A", "float32", (n, n)),
                    NativeTensorCaptureSpec("B", "float32", (n, n)),
                ),
                outputs=(NativeTensorCaptureSpec("C", "float32", (n, n)),),
            ),
        )
        # The binary reports average time per GEMM, not the ten-launch total.
        self.register_workload_metadata(
            bytes_per_iteration=self._total_bytes,
            custom_units_per_iteration=self._total_flops,
            custom_unit_name="FLOPs",
        )


    def get_custom_metrics(self) -> Optional[dict]:
        """Return roofline metrics for micro_tiling_matmul."""
        from core.benchmark.metrics import compute_roofline_metrics
        return compute_roofline_metrics(
            total_flops=self._total_flops,
            total_bytes=self._total_bytes,
            elapsed_ms=getattr(self, '_last_elapsed_ms', None),
            precision="fp32",
        )
def get_benchmark() -> OptimizedMicroTilingMatmulBenchmark:
    """Factory for discover_benchmarks()."""
    return OptimizedMicroTilingMatmulBenchmark()


