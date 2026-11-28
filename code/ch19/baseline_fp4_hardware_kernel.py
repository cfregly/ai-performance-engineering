"""Measure the Chapter 19 NVFP4 GEMM and verify its consumed operands and full output."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from core.benchmark.cuda_binary_benchmark import (
    CudaBinaryBenchmark,
    NativeCaptureSpec,
    NativeTensorCaptureSpec,
)
from core.benchmark.verification import simple_signature
from core.harness.benchmark_harness import BaseBenchmark

_M = 1024
_N = 1024
_K = 1024


class _FP4HardwareKernelBinaryBenchmark(CudaBinaryBenchmark):
    """Bind the matched launch to both packed operands, their scales, and C."""

    def __init__(self, *, binary_name: str, friendly_name: str, variant: str) -> None:
        super().__init__(
            chapter_dir=Path(__file__).parent,
            binary_name=binary_name,
            friendly_name=friendly_name,
            iterations=1,
            warmup=1,
            timeout_seconds=300,
            time_regex=r"(?m)^TIME_MS: ([0-9.eE+-]+)$",
            capture_spec=NativeCaptureSpec(
                inputs=(
                    NativeTensorCaptureSpec("a_packed", "uint8", (_M, _K // 2)),
                    NativeTensorCaptureSpec("a_block_scales", "uint8", (_M, _K // 16)),
                    NativeTensorCaptureSpec("b_packed", "uint8", (_N, _K // 2)),
                    NativeTensorCaptureSpec("b_block_scales", "uint8", (_N, _K // 16)),
                ),
                outputs=(NativeTensorCaptureSpec("c_column_major", "float16", (_N, _M)),),
            ),
            workload_params={
                "batch_size": 1,
                "dtype": "nvfp4_e2m1",
                "M": _M,
                "N": _N,
                "K": _K,
                "timed_iterations": 10,
            },
        )
        self.register_workload_metadata(requests_per_iteration=1.0)
        self._variant = variant

    def get_custom_metrics(self) -> Optional[dict]:
        if self.last_time_ms is None:
            raise RuntimeError("Benchmark did not capture TIME_MS output")
        flops = 2.0 * _M * _N * _K
        tflops = flops / (float(self.last_time_ms) * 1e9)
        return {"tflops": float(tflops), "variant": self._variant}

    def get_input_signature(self) -> dict:
        return simple_signature(batch_size=1, dtype="nvfp4_e2m1", M=_M, N=_N, K=_K).to_dict()

    def get_output_tolerance(self) -> tuple[float, float]:
        # Verification compares every element of the FP16 C matrix. Both variants
        # multiply the same dequantized NVFP4 values but accumulate in a different
        # FP32 order, so C can differ by a few FP16 rounding steps.
        return (1e-2, 1e-2)


class BaselineFP4HardwareKernelBenchmark(_FP4HardwareKernelBinaryBenchmark):
    """Runs baseline_fp4_hardware_kernel.cu (manual NVFP4 GEMM)."""

    def __init__(self) -> None:
        super().__init__(
            binary_name="baseline_fp4_hardware_kernel",
            friendly_name="Baseline Fp4 Hardware Kernel",
            variant="baseline_manual_fp4",
        )


def get_benchmark() -> BaseBenchmark:
    return BaselineFP4HardwareKernelBenchmark()
