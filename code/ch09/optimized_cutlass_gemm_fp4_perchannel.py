"""Python harness wrapper for optimized_cutlass_gemm_fp4_perchannel.cu."""

from __future__ import annotations
from typing import Optional

from pathlib import Path

from ch09.native_gemm_workload import (
    packed_nvfp4_capture_spec,
    register_reported_gemm_workload,
)
from core.harness.benchmark_harness import BaseBenchmark
from core.benchmark.cuda_binary_benchmark import CudaBinaryBenchmark


class OptimizedCutlassGemmFp4PerchannelBenchmark(CudaBinaryBenchmark):
    """Wraps the optimized CUDA binary."""

    def __init__(self) -> None:
        chapter_dir = Path(__file__).parent
        super().__init__(
            chapter_dir=chapter_dir,
            binary_name="optimized_cutlass_gemm_fp4_perchannel",
            friendly_name="Optimized Cutlass Gemm Fp4 Perchannel",
            iterations=1,
            warmup=5,
            timeout_seconds=180,
            time_regex=r"(?m)^CUTLASS NVFP4 GEMM \(optimized, fused per\-channel\): ([0-9.eE+-]+) ms$",
            workload_params={
                "kM": 4096,
                "kN": 4096,
                "kK": 4096,
                "kIterations": 10,
                "AlignmentA": 32,
                "AlignmentB": 32,
                "AlignmentC": 128,
                "AlignmentD": 128,
                "dtype": 'fp4',
                "batch_size": 1,
            },
            capture_spec=packed_nvfp4_capture_spec(
                ((4096, 4096, 4096),),
                output_dtype="bfloat16",
                channel_scale=True,
            ),
        )
        register_reported_gemm_workload(
            self,
            shapes=((4096, 4096, 4096),),
            post_ops_per_output=1,
        )

    def get_custom_metrics(self) -> Optional[dict]:
        return None


def get_benchmark() -> BaseBenchmark:
    return OptimizedCutlassGemmFp4PerchannelBenchmark()


