"""Python harness wrapper for baseline cuBLASLt GEMM binary (unbatched kernel)."""

from __future__ import annotations
from typing import Optional

from pathlib import Path

from core.harness.benchmark_harness import BaseBenchmark
from core.benchmark.cuda_binary_benchmark import (
    CudaBinaryBenchmark,
    NativeCaptureSpec,
    NativeTensorCaptureSpec,
)


class BaselineCublasltGemmBenchmark(CudaBinaryBenchmark):
    """Wraps the baseline GEMM kernel (unbatched kernel, no cuBLASLt)."""

    def __init__(self) -> None:
        chapter_dir = Path(__file__).parent
        m = n = k = 1024
        micro_batches = 32
        bytes_a = m * k * 4
        bytes_b = k * n * 4
        bytes_c = m * n * 4
        super().__init__(
            chapter_dir=chapter_dir,
            binary_name="baseline_cublaslt_gemm",
            friendly_name="Baseline Cublaslt Gemm",
            iterations=1,
            warmup=5,
            timeout_seconds=120,
            time_regex=r"(?m)^TIME_MS: ([0-9.]+)$",
            workload_params={
                "M": m,
                "N": n,
                "K": k,
                "micro_batches": micro_batches,
                "timed_iterations": 5 * micro_batches,
                "dtype": "float32",
            },
            capture_spec=NativeCaptureSpec(
                inputs=(
                    NativeTensorCaptureSpec("A", "float32", (micro_batches, m, k)),
                    NativeTensorCaptureSpec("B", "float32", (micro_batches, k, n)),
                ),
                outputs=(NativeTensorCaptureSpec("C", "float32", (micro_batches, m, n)),),
            ),
        )
        self.register_workload_metadata(
            bytes_per_iteration=float(bytes_a + bytes_b + bytes_c),
        )

    def get_custom_metrics(self) -> Optional[dict]:
        """Return roofline metrics for GEMM."""
        return None  # Metrics computed by CUDA binary


    def get_output_tolerance(self) -> tuple[float, float]:
        # The dyadic operands and all products and FP32 sums are exact.
        return (0.0, 0.0)


def get_benchmark() -> BaseBenchmark:
    """Factory for discover_benchmarks()."""
    return BaselineCublasltGemmBenchmark()


