"""Python harness wrapper for optimized_atomic_reduction.cu.

Chapter 10 - DSMEM-Free Optimized
This is the single-pass atomic reduction that works on ANY CUDA device.

Compare with baseline_atomic_reduction.py (two-pass).
For DSMEM-enabled hardware, use optimized_dsmem_reduction_variant1.py.
"""

from __future__ import annotations
from typing import Optional

from pathlib import Path

from core.harness.benchmark_harness import BaseBenchmark, BenchmarkConfig
from core.benchmark.cuda_binary_benchmark import (
    CudaBinaryBenchmark,
    NativeCaptureSpec,
    NativeTensorCaptureSpec,
)
from core.benchmark.verification import simple_signature


class OptimizedAtomicReductionBenchmark(CudaBinaryBenchmark):
    """Wraps the single-pass atomic reduction kernel (DSMEM-free optimized)."""

    def __init__(self) -> None:
        chapter_dir = Path(__file__).parent
        elements = 16 * 1024 * 1024
        output_groups = 1024
        super().__init__(
            chapter_dir=chapter_dir,
            binary_name="optimized_atomic_reduction",
            friendly_name="Optimized Atomic Reduction",
            iterations=3,
            warmup=5,
            timeout_seconds=120,
            time_regex=(
                r"(?m)^AISP_ATOMIC_REDUCTION_OPTIMIZED_TIME_MS: ([0-9]+\.[0-9]{9})$"
            ),
            workload_params={
                "batch_size": 1,
                "dtype": "float32",
                "elements": elements,
                "output_groups": output_groups,
                "elements_per_block": 4096,
                "groups_per_output": 4,
                "timed_iterations": 50,
            },
            capture_spec=NativeCaptureSpec(
                inputs=(NativeTensorCaptureSpec("input", "float32", (elements,)),),
                outputs=(
                    NativeTensorCaptureSpec("group_sums", "float32", (output_groups,)),
                ),
            ),
        )
        self.register_workload_metadata(
            bytes_per_iteration=float((elements + output_groups) * 4)
        )

    def get_custom_metrics(self) -> Optional[dict]:
        """Report the actual reduction workload and measured bandwidth."""
        from ch10.benchmark_metrics_common import compute_reduction_workload_metrics

        return compute_reduction_workload_metrics(
            num_elements=16 * 1024 * 1024,
            elapsed_ms=self.last_time_ms,
            single_pass=True,
            timed_output_reset_memset=True,
            timed_output_reset_bytes=4096.0,
        )

    def get_input_signature(self) -> dict:
        """Return input signature for verification."""
        return simple_signature(
            batch_size=1,
            dtype="float32",
            elements=16 * 1024 * 1024,
            output_groups=1024,
            elements_per_block=4096,
            groups_per_output=4,
            timed_iterations=50,
        ).to_dict()

    def get_output_tolerance(self) -> tuple[float, float]:
        # The input uses positive multiples of 1/32 and all group sums are exact in float32.
        return (0.0, 0.0)


def get_benchmark() -> BaseBenchmark:
    """Factory for discover_benchmarks()."""
    return OptimizedAtomicReductionBenchmark()
