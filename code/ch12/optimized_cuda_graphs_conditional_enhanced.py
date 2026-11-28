"""Python harness wrapper for optimized_cuda_graphs_conditional_enhanced.cu."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from core.harness.benchmark_harness import BaseBenchmark
from core.benchmark.cuda_binary_benchmark import (
    CudaBinaryBenchmark,
    NativeCaptureSpec,
    NativeTensorCaptureSpec,
)


class OptimizedCudaGraphsConditionalEnhancedBenchmark(CudaBinaryBenchmark):
    """Wraps the optimized CUDA binary."""

    def __init__(self) -> None:
        chapter_dir = Path(__file__).parent
        elements = 1 << 16
        super().__init__(
            chapter_dir=chapter_dir,
            binary_name="optimized_cuda_graphs_conditional_enhanced",
            friendly_name="Optimized Cuda Graphs Conditional Enhanced",
            iterations=5,
            warmup=5,
            timeout_seconds=180,
            time_regex=r"\(([0-9.]+) ms/iter\)",
            workload_params={
                "N": elements,
                "timed_iterations": 5000,
                "dtype": "float32",
            },
            capture_spec=NativeCaptureSpec(
                inputs=(
                    NativeTensorCaptureSpec("x", "float32", (elements,)),
                ),
                outputs=(NativeTensorCaptureSpec("y", "float32", (elements,)),),
            ),
        )
        self.register_workload_metadata(
            custom_units_per_iteration=float(elements),
            custom_unit_name="elements",
        )

    def get_custom_metrics(self) -> Optional[dict]:
        return None


def get_benchmark() -> BaseBenchmark:
    return OptimizedCudaGraphsConditionalEnhancedBenchmark()


