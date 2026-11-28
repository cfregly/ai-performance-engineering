"""labs.moe_cuda/optimized_kv_transfer_direct.py - Direct KV destination writes.

This variant models serving pipelines where prefill/expert output can be written
directly into the KV destination layout. It avoids the separate workspace-to-KV
copy used by the transfer baseline instead of trying to overlap that copy.
"""

from __future__ import annotations

from typing import Optional

import torch

from core.benchmark.verification_mixin import VerificationPayloadMixin
from core.harness.benchmark_harness import BaseBenchmark, BenchmarkConfig, WorkloadMetadata
from core.profiling.nvtx_helper import get_nvtx_enabled, nvtx_range
from labs.moe_cuda.kv_transfer_verification import validate_kv_destination


class DirectKVTransferBenchmark(VerificationPayloadMixin, BaseBenchmark):
    """Prefill compute that writes directly into the KV destination buffer."""

    def __init__(self) -> None:
        super().__init__()
        self.hidden_size = 1024
        self.chunk_size = 256
        self.num_chunks = 32
        self.dtype = torch.float16
        self.input_chunks: Optional[torch.Tensor] = None
        self.weight: Optional[torch.Tensor] = None
        self.kv_dest: Optional[torch.Tensor] = None
        self.output: Optional[torch.Tensor] = None
        tokens = self.num_chunks * self.chunk_size
        self._workload = WorkloadMetadata(
            requests_per_iteration=float(self.num_chunks),
            tokens_per_iteration=float(tokens),
        )
        self._enable_nvtx = False

    def setup(self) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("labs.moe_cuda direct KV transfer requires CUDA")

        config = getattr(self, "_config", None) or self.get_config()
        self._enable_nvtx = get_nvtx_enabled(config) if config else False
        self.input_chunks = torch.randn(
            self.num_chunks,
            self.chunk_size,
            self.hidden_size,
            dtype=self.dtype,
            device=self.device,
        )
        self.weight = torch.randn(
            self.hidden_size,
            self.hidden_size,
            dtype=self.dtype,
            device=self.device,
        )
        self.kv_dest = torch.empty_like(self.input_chunks)

        with torch.inference_mode():
            torch.matmul(self.input_chunks, self.weight, out=self.kv_dest)
        self._synchronize()

    def prepare_timed_iteration(self) -> None:
        if self.kv_dest is None:
            raise RuntimeError("setup() must initialize the KV destination")
        self.output = None
        self.kv_dest.fill_(float("nan"))
        self._synchronize()

    def benchmark_fn(self) -> None:
        if self.input_chunks is None or self.weight is None or self.kv_dest is None:
            raise RuntimeError("Buffers not initialized")

        with nvtx_range("moe_cuda_kv_direct_destination", enable=self._enable_nvtx):
            with torch.inference_mode():
                torch.matmul(self.input_chunks, self.weight, out=self.kv_dest)
        self.output = self.kv_dest
        if self.output is None:
            raise RuntimeError("benchmark_fn() did not produce output")

    def finalize_iteration_metrics(self) -> None:
        validate_kv_destination(self.kv_dest)

    def capture_verification_payload(self) -> None:
        if self.input_chunks is None or self.weight is None or self.output is None:
            raise RuntimeError("benchmark_fn() must run before capture_verification_payload()")
        self.finalize_iteration_metrics()
        self._set_verification_payload(
            inputs={"input_chunks": self.input_chunks, "weight": self.weight},
            output=self.output,
            batch_size=self.num_chunks,
            parameter_count=0,
            precision_flags={},
            output_tolerance=(0.1, 1.0),
        )

    def teardown(self) -> None:
        self.input_chunks = None
        self.weight = None
        self.kv_dest = None
        self.output = None
        torch.cuda.empty_cache()

    def get_config(self) -> BenchmarkConfig:
        return BenchmarkConfig(iterations=10, warmup=10)

    def get_workload_metadata(self) -> Optional[WorkloadMetadata]:
        return self._workload

    def validate_result(self) -> Optional[str]:
        if any(t is None for t in (self.input_chunks, self.weight, self.kv_dest)):
            return "Buffers not initialized"
        return None


def get_benchmark() -> BaseBenchmark:
    return DirectKVTransferBenchmark()
