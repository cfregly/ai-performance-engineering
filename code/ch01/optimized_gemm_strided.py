"""Python harness wrapper for optimized_gemm_strided.cu."""

from pathlib import Path

from ch01.gemm_batch_benchmark import GEMM_BATCH_BYTES, GEMM_BATCH_CAPTURE, GEMM_BATCH_PARAMS
from core.benchmark.cuda_binary_benchmark import CudaBinaryBenchmark


class OptimizedGemmStridedBenchmark(CudaBinaryBenchmark):
    def __init__(self) -> None:
        super().__init__(
            chapter_dir=Path(__file__).parent,
            binary_name="optimized_gemm_strided",
            friendly_name="Optimized GEMM (Strided Batched)",
            iterations=3,
            warmup=5,
            timeout_seconds=90,
            time_regex=r"(?m)^TIME_MS: ([0-9.]+)$",
            workload_params=GEMM_BATCH_PARAMS,
            capture_spec=GEMM_BATCH_CAPTURE,
        )
        self.register_workload_metadata(bytes_per_iteration=float(GEMM_BATCH_BYTES))

    def get_output_tolerance(self) -> tuple[float, float]:
        # Products and partial sums of the fixed dyadic inputs fit exactly in FP32.
        return (0.0, 0.0)


def get_benchmark() -> OptimizedGemmStridedBenchmark:
    return OptimizedGemmStridedBenchmark()
