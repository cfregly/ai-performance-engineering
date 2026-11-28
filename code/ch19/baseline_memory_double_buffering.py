"""baseline_memory_double_buffering.py - Single-stream baseline."""

from __future__ import annotations

from typing import Optional

import torch

from ch19.optimized_memory_double_buffering import BufferedMicrobatchMlp
from core.harness.benchmark_harness import (
    BaseBenchmark,
    BenchmarkConfig,
    WorkloadMetadata,
)
from core.benchmark.verification_mixin import VerificationPayloadMixin
from core.profiling.nvtx_helper import get_nvtx_enabled, nvtx_range  # noqa: E402


class MemoryDoubleBufferingBenchmark(VerificationPayloadMixin, BaseBenchmark):
    """Baseline: single stream, single buffer (no overlap)."""

    def __init__(self):
        super().__init__()
        self.model: Optional[BufferedMicrobatchMlp] = None
        self.buffer: Optional[torch.Tensor] = None
        self.output: Optional[torch.Tensor] = None
        self.batch_size = 4
        self.seq_len = 1024
        self.hidden_dim = 1024
        self.host_batches: list[torch.Tensor] = []
        self._host_input: Optional[torch.Tensor] = None
        self._output_storage: Optional[torch.Tensor] = None
        self._output_batches: list[torch.Tensor] = []
        self.micro_batches = 16
        tokens = self.batch_size * self.seq_len * self.micro_batches
        self._workload = WorkloadMetadata(
            requests_per_iteration=float(self.micro_batches),
            tokens_per_iteration=float(tokens),
        )
        self._verification_payload = None
        self._enable_nvtx = False
        self._payload_parameter_count = 0
        self.register_workload_metadata(
            requests_per_iteration=float(self.micro_batches),
            tokens_per_iteration=float(tokens),
        )

    def setup(self) -> None:
        """Setup: Initialize single-GPU tensors."""
        config = getattr(self, "_config", None) or self.get_config()
        self._enable_nvtx = get_nvtx_enabled(config) if config else False
        self.model = BufferedMicrobatchMlp(self.hidden_dim).to(self.device).half().eval()
        self.model.cache_weight_views()
        self._payload_parameter_count = sum(p.numel() for p in self.model.parameters())
        self.buffer = torch.empty(
            self.batch_size,
            self.seq_len,
            self.hidden_dim,
            device=self.device,
            dtype=torch.float16,
        )
        self.model.prepare_forward_buffers(self.buffer)
        payload_shape = (self.micro_batches, *self.buffer.shape)
        self._host_input = torch.empty(payload_shape, dtype=torch.float16, device="cpu", pin_memory=True).normal_()
        self.host_batches = list(self._host_input.unbind(0))
        self._output_storage = torch.empty(payload_shape, device=self.device, dtype=torch.float16)
        self._output_batches = list(self._output_storage.unbind(0))

    def benchmark_fn(self) -> None:
        """Benchmark: Single-GPU stream-ordered operations."""
        assert (
            self.model is not None
            and self.buffer is not None
            and self.host_batches
        )
        with nvtx_range("baseline_memory_double_buffering", enable=self._enable_nvtx):
            with torch.inference_mode():
                for host_batch, output in zip(self.host_batches, self._output_batches):
                    self.buffer.copy_(host_batch, non_blocking=True)
                    self.model.forward_prepared(self.buffer, output)
        self.output = self._output_storage
        if self.output is None or self.buffer is None or self.model is None:
            raise RuntimeError("benchmark_fn() must produce output")

    def capture_verification_payload(self) -> None:
        if self._host_input is None or self.output is None:
            raise RuntimeError("Microbatch inputs and outputs are required for verification")
        self._set_verification_payload(
            inputs={"host_batches": self._host_input},
            output=self.output,
            batch_size=self.batch_size,
            parameter_count=self._payload_parameter_count,
            output_tolerance=(1e-3, 1e-3),
            precision_flags={
                "fp16": True,
                "bf16": False,
                "fp8": False,
                "tf32": torch.backends.cuda.matmul.allow_tf32,
            },
        )

    def teardown(self) -> None:
        """Teardown: Clean up resources."""
        self.model = None
        self.buffer = None
        self.output = None
        self.host_batches = []
        self._host_input = None
        self._output_storage = None
        self._output_batches = []
        torch.cuda.empty_cache()

    def get_config(self) -> BenchmarkConfig:
        """Return benchmark configuration."""
        return BenchmarkConfig(
            iterations=20,
            warmup=5,
        )

    def get_workload_metadata(self) -> Optional[WorkloadMetadata]:
        return self._workload

    def get_custom_metrics(self) -> Optional[dict]:
        from core.benchmark.metrics import compute_precision_metrics
        return compute_precision_metrics(
            fp32_time_ms=getattr(self, '_last_elapsed_ms', None),
            reduced_precision_time_ms=None,
            precision_type="fp16",
        )

    def validate_result(self) -> Optional[str]:
        """Validate benchmark result."""
        if self.output is None:
            return "Output tensor not initialized"
        return None


def get_benchmark() -> BaseBenchmark:
    """Factory function for benchmark discovery."""
    return MemoryDoubleBufferingBenchmark()
