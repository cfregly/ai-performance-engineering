"""optimized_vectorization_memory.py - Optimized memory with FP16 vectorization.

Chapter 19 - Low-Precision Training & Memory Systems
Demonstrates how FP16 (half precision) provides 2x memory bandwidth vs FP32.

Optimization vs baseline:
- Baseline: FP32 (32 bits per element, 4 bytes)
- Optimized: FP16 (16 bits per element, 2 bytes)
- Result: 2x memory bandwidth improvement for memory-bound workloads
"""

from __future__ import annotations

from typing import Optional

import torch

from core.harness.benchmark_harness import BaseBenchmark, BenchmarkConfig, WorkloadMetadata
from core.benchmark.verification_mixin import VerificationPayloadMixin
from core.profiling.nvtx_helper import get_nvtx_enabled, nvtx_range


class OptimizedVectorizationMemoryBenchmark(VerificationPayloadMixin, BaseBenchmark):
    """Optimized: same vector add workload, but with FP16 inputs and output."""

    signature_equivalence_group = "ch19_vectorization_memory_precision"
    signature_equivalence_ignore_fields = ("precision_flags",)

    def __init__(self):
        super().__init__()
        self.output = None
        self.tensor_a: Optional[torch.Tensor] = None
        self.tensor_b: Optional[torch.Tensor] = None
        self._compute_dtype = torch.float16
        self._tensor_a_fp16: Optional[torch.Tensor] = None
        self._tensor_b_fp16: Optional[torch.Tensor] = None
        self._work: Optional[torch.Tensor] = None
        self._verify_output_buffer: Optional[torch.Tensor] = None
        self._enable_nvtx = False

        self.repeats = 12
        self._repeat_range = range(self.repeats)
        self.N = 67_108_864
        self._workload = WorkloadMetadata(
            requests_per_iteration=float(self.repeats),
            tokens_per_iteration=float(self.N * self.repeats),
        )
        self._verification_payload = None
        self.register_workload_metadata(
            requests_per_iteration=float(self.repeats),
            tokens_per_iteration=float(self.N * self.repeats),
        )

    def setup(self) -> None:
        config = getattr(self, "_config", None) or self.get_config()
        self._enable_nvtx = get_nvtx_enabled(config) if config else False
        self.tensor_a = torch.randn(self.N, device=self.device, dtype=torch.float32)
        self.tensor_b = torch.randn(self.N, device=self.device, dtype=torch.float32)
        self._tensor_a_fp16 = self.tensor_a.to(self._compute_dtype)
        self._tensor_b_fp16 = self.tensor_b.to(self._compute_dtype)
        self._work = torch.empty(self.N, device=self.device, dtype=self._compute_dtype)
        self._verify_output_buffer = torch.empty_like(self.tensor_a)
        self._repeat_range = range(self.repeats)
        torch.cuda.synchronize(self.device)

    def refresh_verification_inputs(self) -> None:
        """Cast the changed canonical tensors for the verifier's real FP16 run."""
        if (
            self.tensor_a is None
            or self.tensor_b is None
            or self._tensor_a_fp16 is None
            or self._tensor_b_fp16 is None
        ):
            raise RuntimeError("setup() must prepare the FP16 operands")
        self._tensor_a_fp16.copy_(self.tensor_a)
        self._tensor_b_fp16.copy_(self.tensor_b)

    def benchmark_fn(self) -> None:
        if self._work is None or self._tensor_a_fp16 is None or self._tensor_b_fp16 is None:
            raise RuntimeError("setup() must be called before benchmark_fn()")
        with (
            nvtx_range("optimized_vectorization", enable=self._enable_nvtx),
            torch.inference_mode(),
        ):
            for _ in self._repeat_range:
                torch.add(self._tensor_a_fp16, self._tensor_b_fp16, out=self._work)
            self.output = self._work
        if self.tensor_a is None or self.tensor_b is None or self.output is None:
            raise RuntimeError("benchmark_fn() must produce output")

    def capture_verification_payload(self) -> None:
        if (
            self.output is None
            or self.tensor_a is None
            or self.tensor_b is None
            or self._verify_output_buffer is None
        ):
            raise RuntimeError("benchmark_fn() must run before capture_verification_payload()")
        if self.output.shape != self._verify_output_buffer.shape:
            raise RuntimeError("Vector addition did not produce the full output")
        self._verify_output_buffer.copy_(self.output)
        self._set_verification_payload(
            inputs={"tensor_a": self.tensor_a, "tensor_b": self.tensor_b},
            output=self._verify_output_buffer,
            batch_size=self.N,
            parameter_count=0,
            output_tolerance=(0.1, 1.0),
            precision_flags={"fp16": True, "bf16": False, "fp8": False, "tf32": False},
        )

    def teardown(self) -> None:
        self.tensor_a = None
        self.tensor_b = None
        self._tensor_a_fp16 = None
        self._tensor_b_fp16 = None
        self._work = None
        self.output = None
        self._verify_output_buffer = None
        self._verification_payload = None
        torch.cuda.empty_cache()

    def get_config(self) -> BenchmarkConfig:
        return BenchmarkConfig(iterations=20, warmup=5)

    def get_workload_metadata(self) -> Optional[WorkloadMetadata]:
        return self._workload

    def get_custom_metrics(self) -> Optional[dict]:
        """Return domain-specific metrics."""
        from core.benchmark.metrics import compute_precision_metrics
        return compute_precision_metrics(
            fp32_time_ms=None,
            reduced_precision_time_ms=getattr(self, '_last_elapsed_ms', None),
            precision_type="fp16",
        )

    def validate_result(self) -> Optional[str]:
        if self.tensor_a is None or self.tensor_b is None:
            return "Tensor not initialized"
        return None


def get_benchmark() -> BaseBenchmark:
    return OptimizedVectorizationMemoryBenchmark()
