"""Python harness wrapper for optimized_dynamic_parallelism_host.cu."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from core.harness.benchmark_harness import BaseBenchmark
from core.benchmark.cuda_binary_benchmark import (
    CudaBinaryBenchmark,
    NativeCaptureSpec,
    NativeTensorCaptureSpec,
)


class OptimizedDynamicParallelismHostBenchmark(CudaBinaryBenchmark):
    """Wraps the optimized CUDA binary."""

    def __init__(self) -> None:
        chapter_dir = Path(__file__).parent
        elements = 1 << 22
        super().__init__(
            chapter_dir=chapter_dir,
            binary_name="optimized_dynamic_parallelism_host",
            friendly_name="Optimized Dynamic Parallelism Host",
            iterations=5,
            warmup=5,
            timeout_seconds=180,
            time_regex=r"(?m)^Dynamic optimized \(device launches\): ([0-9.]+) ms",
            workload_params={
                "N": elements,
                "timed_iterations": 10,
                "dtype": "float32",
            },
            capture_spec=NativeCaptureSpec(
                inputs=(
                    NativeTensorCaptureSpec("x", "float32", (elements,)),
                    NativeTensorCaptureSpec("segments", "uint8", (4096, 12)),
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
    return OptimizedDynamicParallelismHostBenchmark()


