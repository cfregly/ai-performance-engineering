#!/usr/bin/env python3
"""Baseline locality microbench (host-pinned -> GPU copy each iteration).

Simulates “remote” placement by copying from pinned host memory every iteration
before doing trivial math. Optimized pair keeps data resident on device.
Works on any CUDA GPU; label mirrors Grace-Blackwell locality story.
"""
from __future__ import annotations

from typing import Optional

import torch

from core.harness.benchmark_harness import (  # noqa: E402
    BaseBenchmark,
    BenchmarkConfig,
    WorkloadMetadata,
)
from core.benchmark.verification import resolve_verification_input_seed
from core.benchmark.verification_mixin import VerificationPayloadMixin


def make_locality_data(numel: int, *, pin_memory: bool = False) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(resolve_verification_input_seed(42))
    return torch.rand(numel, generator=generator, dtype=torch.float32, pin_memory=pin_memory)


class BaselineGb200LocalityBenchmark(VerificationPayloadMixin, BaseBenchmark):
    def __init__(self, size_mb: float = 256.0):
        super().__init__()
        self.size_mb = size_mb
        self.numel = int((self.size_mb * 1024 * 1024) / 4)  # float32
        self.host_buf: Optional[torch.Tensor] = None
        self.device_buf: Optional[torch.Tensor] = None
        self.output: Optional[torch.Tensor] = None
        self._materialization_buffer: Optional[torch.Tensor] = None
        tokens = float(self.numel)
        self._workload = WorkloadMetadata(tokens_per_iteration=tokens, requests_per_iteration=1.0)

    def setup(self) -> None:
        # Pinned host buffer to simulate “remote” access each iteration.
        self.host_buf = make_locality_data(self.numel, pin_memory=True)
        # Destination buffer on device.
        self.device_buf = torch.empty_like(self.host_buf, device=self.device, pin_memory=False)
        self._materialization_buffer = torch.empty((), device=self.device, dtype=torch.float32)
        torch.cuda.synchronize(self.device)

    def benchmark_fn(self) -> None:
        assert self.host_buf is not None and self.device_buf is not None
        assert self._materialization_buffer is not None
        with torch.inference_mode():
            with self._nvtx_range("host_to_device+compute"):
                self.device_buf.copy_(self.host_buf, non_blocking=True)
                self.device_buf.add_(1.0)
            torch.sum(self.device_buf, dim=0, out=self._materialization_buffer)
            self.output = self.device_buf

    def capture_verification_payload(self) -> None:
        if self.host_buf is None or self.output is None or self._materialization_buffer is None:
            raise RuntimeError("setup() and benchmark_fn() must be called before capture_verification_payload()")
        torch.testing.assert_close(self._materialization_buffer, self.output.sum(), rtol=0.0, atol=0.0)
        self._set_verification_payload(
            inputs={"buf": self.host_buf},
            output=self.output,
            batch_size=self.numel,
            parameter_count=0,
            precision_flags={
                "fp16": False,
                "bf16": False,
                "fp8": False,
                "tf32": torch.backends.cuda.matmul.allow_tf32 if torch.cuda.is_available() else False,
            },
            output_tolerance=(1e-5, 1e-5),
        )

    def teardown(self) -> None:
        self.host_buf = None
        self.device_buf = None
        self.output = None
        self._materialization_buffer = None
        torch.cuda.empty_cache()

    def get_config(self) -> BenchmarkConfig:
        return BenchmarkConfig(iterations=30, warmup=5, enable_memory_tracking=False, enable_profiling=False)

    def get_workload_metadata(self) -> Optional[WorkloadMetadata]:
        return self._workload

    def get_custom_metrics(self) -> Optional[dict]:
        """Return domain-specific metrics using standardized helper."""
        from core.benchmark.metrics import compute_memory_transfer_metrics
        return compute_memory_transfer_metrics(
            bytes_transferred=self._bytes_transferred if hasattr(self, '_bytes_transferred') else float(getattr(self, 'N', 1024) * 4),
            elapsed_ms=getattr(self, '_last_elapsed_ms', None),
            transfer_type="hbm",
        )

    def validate_result(self) -> Optional[str]:
        return None

    def get_input_signature(self) -> dict:
        """Return workload signature for input verification."""
        return super().get_input_signature()

    def get_verify_output(self) -> torch.Tensor:
        """Return output tensor for verification comparison."""
        return super().get_verify_output()
    
    def get_output_tolerance(self) -> tuple:
        """Return custom tolerance for memory copy benchmark."""
        return (1e-5, 1e-5)



def get_benchmark() -> BaseBenchmark:
    return BaselineGb200LocalityBenchmark()
