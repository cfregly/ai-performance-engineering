"""Python harness wrapper for baseline_launch_bounds_cuda.cu."""

from __future__ import annotations
from pathlib import Path
from typing import Optional

from core.benchmark.cuda_binary_benchmark import (
    CudaBinaryBenchmark,
    NativeCaptureSpec,
    NativeTensorCaptureSpec,
)
from core.harness.benchmark_harness import BaseBenchmark


class BaselineLaunchBoundsCudaBenchmark(CudaBinaryBenchmark):
    """Wraps the baseline CUDA binary."""

    def __init__(self) -> None:
        chapter_dir = Path(__file__).parent
        elements = 1024 * 1024
        super().__init__(
            chapter_dir=chapter_dir,
            binary_name="baseline_launch_bounds_cuda",
            friendly_name="Baseline Launch Bounds CUDA",
            iterations=5,
            warmup=5,
            timeout_seconds=180,
            time_regex=r"(?m)^Launch-bounds baseline kernel time: ([0-9.]+) ms",
            workload_params={
                "N": elements,
                "timed_iterations": 48,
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
    return BaselineLaunchBoundsCudaBenchmark()
