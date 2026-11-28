"""Python harness wrapper for optimized_kv_prefetch_overlap.cu."""

from __future__ import annotations
from typing import Optional

from pathlib import Path

from core.harness.benchmark_harness import BaseBenchmark
from core.benchmark.cuda_binary_benchmark import (
    CudaBinaryBenchmark,
    NativeCaptureSpec,
    NativeTensorCaptureSpec,
)


class OptimizedKvPrefetchOverlapBenchmark(CudaBinaryBenchmark):
    """Wraps the optimized CUDA binary."""

    def __init__(self) -> None:
        chapter_dir = Path(__file__).parent
        chunk_bytes = 2 << 20
        chunks = 16
        shape = (chunks, chunk_bytes // 4)
        super().__init__(
            chapter_dir=chapter_dir,
            binary_name="optimized_kv_prefetch_overlap",
            friendly_name="Optimized Kv Prefetch Overlap",
            iterations=5,
            warmup=5,
            timeout_seconds=180,
            time_regex=r"(?m)^optimized_kv_prefetch_overlap: [0-9]+ chunks, ([0-9.]+) ms",
            workload_params={
                "chunk_bytes": chunk_bytes,
                "chunks": chunks,
                "dtype": "float32",
            },
            capture_spec=NativeCaptureSpec(
                inputs=(NativeTensorCaptureSpec("x", "float32", shape),),
                outputs=(NativeTensorCaptureSpec("y", "float32", shape),),
            ),
        )
        self.register_workload_metadata(
            bytes_per_iteration=float(2 * chunks * chunk_bytes),
            custom_units_per_iteration=float(chunks),
            custom_unit_name="chunks",
        )

    def get_custom_metrics(self) -> Optional[dict]:
        return None


def get_benchmark() -> BaseBenchmark:
    return OptimizedKvPrefetchOverlapBenchmark()


