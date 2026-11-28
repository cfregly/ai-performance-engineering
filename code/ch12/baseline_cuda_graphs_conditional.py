"""Harness wrapper and shared verification contract for conditional CUDA graphs."""

from __future__ import annotations

from pathlib import Path

from core.benchmark.cuda_binary_benchmark import (
    CudaBinaryBenchmark,
    NativeCaptureSpec,
    NativeTensorCaptureSpec,
)
from core.harness.benchmark_harness import BaseBenchmark

CONDITIONAL_ELEMENTS = 1 << 16
CONDITIONAL_KERNEL_ITERS, CONDITIONAL_ITERATIONS = 1024, 5000


class _CudaGraphsConditionalBinaryBenchmark(CudaBinaryBenchmark):
    comparison_unavailable_reason = (
        "The plain conditional graph always takes the expensive branch. Its convergent output "
        "does not verify all measured updates. Use cuda_graphs_conditional_enhanced for a measured "
        "comparison that checks both branches and the full workload."
    )

    def __init__(self, *, binary_name: str, friendly_name: str) -> None:
        super().__init__(
            chapter_dir=Path(__file__).parent,
            binary_name=binary_name,
            friendly_name=friendly_name,
            iterations=5,
            warmup=5,
            timeout_seconds=180,
            time_regex=r"(?m)^TIME_MS: ([0-9.eE+-]+)$",
            capture_spec=NativeCaptureSpec(
                inputs=(NativeTensorCaptureSpec("initial_values", "float32", (CONDITIONAL_ELEMENTS,)),),
                outputs=(NativeTensorCaptureSpec("final_values", "float32", (CONDITIONAL_ELEMENTS,)),),
            ),
            workload_params={
                "N": CONDITIONAL_ELEMENTS,
                "KERNEL_ITERS": CONDITIONAL_KERNEL_ITERS,
                "ITERS": CONDITIONAL_ITERATIONS,
                "timed_iterations": CONDITIONAL_ITERATIONS,
                "dtype": "float32",
                "batch_size": 1,
            },
        )
        self.register_workload_metadata(
            requests_per_iteration=1.0,
            custom_units_per_iteration=float(CONDITIONAL_ELEMENTS * CONDITIONAL_ITERATIONS),
            custom_unit_name="element_updates",
        )


class BaselineCudaGraphsConditionalBenchmark(_CudaGraphsConditionalBinaryBenchmark):
    def __init__(self) -> None:
        super().__init__(
            binary_name="baseline_cuda_graphs_conditional",
            friendly_name="Baseline Cuda Graphs Conditional",
        )


def get_benchmark() -> BaseBenchmark:
    return BaselineCudaGraphsConditionalBenchmark()
