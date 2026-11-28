"""optimized_host_staged_reduction.py - Optimized single-GPU reduction without host staging."""

from __future__ import annotations

from typing import Optional

import torch

from ch05.host_staged_reduction_common import require_finite_reduction_output, verify_reduction_sum
from core.benchmark.verification_mixin import VerificationPayloadMixin
from core.harness.benchmark_harness import BaseBenchmark, BenchmarkConfig, WorkloadMetadata


class OptimizedHostStagedReductionBenchmark(VerificationPayloadMixin, BaseBenchmark):
    """Keep the reduction on the device instead of bouncing through host memory."""
    
    def __init__(self):
        super().__init__()
        self.data: Optional[torch.Tensor] = None
        self.output: Optional[torch.Tensor] = None
        self._output_buffer: Optional[torch.Tensor] = None
        self.num_elements = 10_000_000
        self._workload = WorkloadMetadata(
            requests_per_iteration=1.0,
            tokens_per_iteration=float(self.num_elements),
        )
    
    def setup(self) -> None:
        """Setup: Initialize data on the active CUDA device."""
        if not torch.cuda.is_available():
            raise RuntimeError("SKIPPED: requires CUDA")
        self.data = torch.randn(self.num_elements, device=self.device)
        self._output_buffer = torch.empty((), device=self.device, dtype=self.data.dtype)
        self._synchronize()

    def _output_for_data(self) -> torch.Tensor:
        if self.data is None:
            raise RuntimeError("Data not initialized")
        if (
            self._output_buffer is None
            or self._output_buffer.device != self.data.device
            or self._output_buffer.dtype != self.data.dtype
        ):
            raise RuntimeError("setup() must initialize the reduction output buffer")
        return self._output_buffer
    
    def prepare_timed_iteration(self) -> None:
        self.output = None
        self._output_for_data().fill_(float("nan"))
        self._synchronize()

    def benchmark_fn(self) -> None:
        """Benchmark: reduce directly on the GPU."""
        assert self.data is not None
        output_buffer = self._output_for_data()
        with torch.inference_mode(), self._nvtx_range("optimized_host_staged_reduction"):
            torch.sum(self.data, dim=0, out=output_buffer)
        self.output = output_buffer

    def finalize_iteration_metrics(self) -> None:
        require_finite_reduction_output(self.output)

    def capture_verification_payload(self) -> None:
        if self.data is None or self.output is None:
            raise RuntimeError("The measured reduction and its input are required for verification")
        self._set_verification_payload(
            inputs={
                "data": self.data,
            },
            output=self.output,
            batch_size=self.data.shape[0],
            parameter_count=0,
            precision_flags={
                "fp16": False,
                "bf16": False,
                "fp8": False,
                "tf32": torch.backends.cuda.matmul.allow_tf32 if torch.cuda.is_available() else False,
            },
            output_tolerance=verify_reduction_sum(self.data, self.output),
        )
    
    def teardown(self) -> None:
        """Teardown: Clean up resources."""
        self.data = None
        self.output = None
        self._output_buffer = None
        torch.cuda.empty_cache()
    
    def get_config(self) -> BenchmarkConfig:
        """Return benchmark configuration."""
        return BenchmarkConfig(
            iterations=50,
            warmup=5,
        )
    
    def get_workload_metadata(self) -> Optional[WorkloadMetadata]:
        return self._workload
    
    def get_custom_metrics(self) -> Optional[dict]:
        """Report that the optimized path keeps the reduction on device."""
        from ch05.metrics_common import compute_host_reduction_metrics

        return compute_host_reduction_metrics(
            num_elements=self.num_elements,
            host_staging_round_trips=0,
            keeps_reduction_on_device=True,
        )

    def validate_result(self) -> Optional[str]:
        """Validate benchmark result."""
        if self.data is None:
            return "Data not initialized"
        return None


def get_benchmark() -> BaseBenchmark:
    """Factory function for harness discovery."""
    return OptimizedHostStagedReductionBenchmark()
