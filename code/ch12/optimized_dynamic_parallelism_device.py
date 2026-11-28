"""Optimized dynamic-parallelism device launch benchmark.

The optimized binary keeps the total element count fixed but uses a larger
`segment_size`, so fewer child grids are launched from the device.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from core.benchmark.cuda_binary_benchmark import (
    CudaBinaryBenchmark,
    NativeCaptureSpec,
    NativeTensorCaptureSpec,
)
from core.benchmark.verification import simple_signature


class OptimizedDynamicParallelismDeviceBenchmark(CudaBinaryBenchmark):
    """Wraps the optimized device-side launcher binary."""

    def __init__(self) -> None:
        chapter_dir = Path(__file__).parent
        elements = 262_144
        super().__init__(
            chapter_dir=chapter_dir,
            binary_name="optimized_dynamic_parallelism_device",
            friendly_name="Optimized Dynamic Parallelism Device",
            iterations=3,
            warmup=5,
            timeout_seconds=120,
            time_regex=r"Elapsed_ms:\s*([0-9.]+)",
            workload_params={
                "batch_size": elements,
                "dtype": "float32",
                "elements": elements,
                "segment_size": elements,
            },
            capture_spec=NativeCaptureSpec(
                inputs=(NativeTensorCaptureSpec("x", "float32", (elements,)),),
                outputs=(NativeTensorCaptureSpec("y", "float32", (elements,)),),
            ),
        )
        self.register_workload_metadata(bytes_per_iteration=float(2 * elements * 4))

    def get_custom_metrics(self) -> Optional[dict]:
        """Expose the child-grid launch granularity for reporting."""
        return {
            "dynamic_parallelism.segment_size": float(self._workload_params["segment_size"]),
            "dynamic_parallelism.launch_granularity": float(self._workload_params["segment_size"]),
        }

    def get_input_signature(self) -> dict:
        return simple_signature(
            batch_size=262144,
            dtype="float32",
            elements=262144,
        ).to_dict()

    def get_output_tolerance(self) -> tuple[float, float]:
        return (0.0, 0.0)



def get_benchmark() -> CudaBinaryBenchmark:
    return OptimizedDynamicParallelismDeviceBenchmark()

