"""Python harness wrapper for optimized_cuda_graphs_conditional_enhanced.cu."""

from __future__ import annotations

from pathlib import Path

from core.benchmark.cuda_binary_benchmark import (
    CudaBinaryBenchmark,
    NativeCaptureSpec,
    NativeTensorCaptureSpec,
)
from core.harness.benchmark_harness import BaseBenchmark


class OptimizedCudaGraphsConditionalEnhancedBenchmark(CudaBinaryBenchmark):
    """Measure a device-controlled CUDA Graph IF/ELSE workload."""

    def __init__(self) -> None:
        chapter_dir = Path(__file__).parent
        elements = 1 << 16
        super().__init__(
            chapter_dir=chapter_dir,
            binary_name="optimized_cuda_graphs_conditional_enhanced",
            friendly_name="Optimized CUDA Graph IF/ELSE Workload",
            iterations=5,
            warmup=5,
            timeout_seconds=180,
            time_regex=r"\(([0-9.]+) ms/iter\)",
            workload_params={
                "N": elements,
                "warmup_iterations": 10,
                "timed_iterations": 5000,
                "dtype": "float32",
            },
            capture_spec=NativeCaptureSpec(
                inputs=(
                    NativeTensorCaptureSpec("x", "float32", (elements,)),
                ),
                outputs=(
                    NativeTensorCaptureSpec("y", "float32", (elements,)),
                    NativeTensorCaptureSpec("branch_trace", "int32", (5000,)),
                    NativeTensorCaptureSpec("launch_count", "int32", (1,)),
                ),
            ),
        )
        self.register_workload_metadata(
            custom_units_per_iteration=float(elements),
            custom_unit_name="elements",
        )

    def get_custom_metrics(self) -> dict | None:
        return None


def get_benchmark() -> BaseBenchmark:
    return OptimizedCudaGraphsConditionalEnhancedBenchmark()


