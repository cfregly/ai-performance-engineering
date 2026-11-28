"""Python harness wrapper for baseline_uneven_partition.cu."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from core.harness.benchmark_harness import BaseBenchmark
from core.benchmark.cuda_binary_benchmark import (
    CudaBinaryBenchmark,
    NativeCaptureSpec,
    NativeTensorCaptureSpec,
)


class BaselineUnevenPartitionBenchmark(CudaBinaryBenchmark):
    """Wraps the baseline CUDA binary."""

    def __init__(self) -> None:
        chapter_dir = Path(__file__).parent
        elements = (1 << 20) + 153
        super().__init__(
            chapter_dir=chapter_dir,
            binary_name="baseline_uneven_partition",
            friendly_name="Baseline Uneven Partition",
            iterations=5,
            warmup=5,
            timeout_seconds=180,
            time_regex=r"(?m)^Uneven baseline \(static partitions\): ([0-9.]+) ms",
            workload_params={
                "N": elements,
                "timed_iterations": 10,
                "dtype": "float32",
            },
            capture_spec=NativeCaptureSpec(
                inputs=(
                    NativeTensorCaptureSpec("x", "float32", (elements,)),
                    NativeTensorCaptureSpec("segments", "int32", (2285, 2)),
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
    return BaselineUnevenPartitionBenchmark()


