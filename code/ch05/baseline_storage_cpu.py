"""baseline_storage_cpu.py - Storage read with pageable CPU staging."""

from __future__ import annotations

import os
import tempfile
from typing import Optional

import numpy as np
import torch

from ch05.storage_cpu_common import verify_storage_delivery
from core.benchmark.verification import resolve_verification_input_seed
from core.benchmark.verification_mixin import VerificationPayloadMixin
from core.harness.benchmark_harness import BaseBenchmark, BenchmarkConfig, WorkloadMetadata


class BaselineStorageCpuBenchmark(VerificationPayloadMixin, BaseBenchmark):
    """Storage -> pageable host -> GPU transfer on every benchmark iteration."""

    allowed_benchmark_fn_antipatterns = ("host_transfer", "io", "tensor_construction")
    
    def __init__(self):
        super().__init__()
        self.data: Optional[torch.Tensor] = None
        self.output: Optional[torch.Tensor] = None
        self.filepath: Optional[str] = None
        self._host_template: Optional[np.ndarray] = None
        self._device_buffer: Optional[torch.Tensor] = None
        self._output_buffer: Optional[torch.Tensor] = None
        self._verify_output_buffer: Optional[torch.Tensor] = None
        self.size_mb = 64  # Smaller for faster benchmark
        self.size = self.size_mb * 1024 * 1024 // 4  # float32 elements
        bytes_per_iter = self.size * 4  # read only; file is materialized in setup
        self._workload = WorkloadMetadata(
            requests_per_iteration=1.0,
            tokens_per_iteration=float(self.size),
            bytes_per_iteration=float(bytes_per_iter),
        )
    
    def setup(self) -> None:
        """Setup: materialize a deterministic tensor to on-disk storage."""
        seed = resolve_verification_input_seed(42)
        self._host_template = np.random.default_rng(seed).standard_normal(self.size, dtype=np.float32)
        
        f = tempfile.NamedTemporaryFile(suffix=".npy", delete=False)
        self.filepath = f.name
        f.close()
        np.save(self.filepath, self._host_template)
        self._host_template = np.load(self.filepath, mmap_mode="r+")
        self._device_buffer = torch.empty(self.size, device=self.device, dtype=torch.float32)
        self._output_buffer = torch.empty(1, device=self.device, dtype=torch.float32)
        self._verify_output_buffer = torch.empty_like(self._output_buffer)
        self._synchronize()
    
    def prepare_timed_iteration(self) -> None:
        assert self._device_buffer is not None
        assert self._output_buffer is not None
        self.data = None
        self.output = None
        self._device_buffer.fill_(float("nan"))
        self._output_buffer.fill_(float("nan"))
        self._synchronize()

    def benchmark_fn(self) -> None:
        """Benchmark: read the on-disk tensor through pageable host memory."""
        assert self.filepath is not None
        assert self._device_buffer is not None
        assert self._output_buffer is not None
        with torch.inference_mode(), self._nvtx_range("storage_cpu"):
            cpu_loaded = np.load(self.filepath)
            self._device_buffer.copy_(torch.from_numpy(cpu_loaded), non_blocking=False)
            self.data = self._device_buffer
            torch.sum(self.data, dim=0, keepdim=True, out=self._output_buffer)
        self.output = self._output_buffer

    def finalize_iteration_metrics(self) -> None:
        if (
            self._host_template is None or self.data is None or self.output is None
            or self.data is not self._device_buffer or self.output is not self._output_buffer
        ):
            raise RuntimeError("Timed storage read must produce its prepared data and reduction buffers")
        verify_storage_delivery(self.data, self.output, torch.from_numpy(self._host_template))

    def capture_verification_payload(self) -> None:
        if self._host_template is None or self.data is None or self.output is None or self._verify_output_buffer is None:
            raise RuntimeError("benchmark_fn() must run before capture_verification_payload()")
        self.finalize_iteration_metrics()
        self._verify_output_buffer.copy_(self.output)
        self._set_verification_payload(
            inputs={"data": torch.from_numpy(self._host_template)},
            output=self.data,
            batch_size=self.data.shape[0],
            parameter_count=0,
            precision_flags={
                "fp16": False,
                "bf16": False,
                "fp8": False,
                "tf32": torch.backends.cuda.matmul.allow_tf32 if torch.cuda.is_available() else False,
            },
            output_tolerance=(0.0, 0.0),
        )

    def get_verify_output(self) -> dict[str, torch.Tensor]:
        data = super().get_verify_output()
        assert self._verify_output_buffer is not None
        return {"data": data, "sum": self._verify_output_buffer.clone()}
    
    def teardown(self) -> None:
        """Teardown: Clean up resources."""
        if self.filepath and os.path.exists(self.filepath):
            os.unlink(self.filepath)
        self.data = None
        self.output = None
        self.filepath = None
        self._host_template = None
        self._device_buffer = None
        self._output_buffer = None
        self._verify_output_buffer = None
        torch.cuda.empty_cache()
    
    def get_config(self) -> BenchmarkConfig:
        """Return benchmark configuration."""
        return BenchmarkConfig(
            iterations=10,
            warmup=5,
            enable_memory_tracking=False,
            enable_profiling=False,
        )
    
    def get_workload_metadata(self) -> Optional[WorkloadMetadata]:
        return self._workload
    
    def get_custom_metrics(self) -> Optional[dict]:
        """Report the logical storage path without fake throughput numbers."""
        from ch05.metrics_common import compute_storage_path_metrics

        bytes_per_tensor = self.size * 4
        return compute_storage_path_metrics(
            bytes_read=bytes_per_tensor,
            bytes_written=0,
            file_count=1,
            uses_cpu_staging=True,
            simulates_gpu_direct=False,
        )

    def validate_result(self) -> Optional[str]:
        """Validate benchmark result."""
        if self.data is None:
            return "Data tensor not initialized"
        if self.data.shape[0] != self.size:
            return f"Data size mismatch: expected {self.size}, got {self.data.shape[0]}"
        if not torch.isfinite(self.data).all():
            return "Data contains non-finite values"
        return None



def get_benchmark() -> BaseBenchmark:
    """Factory function for benchmark discovery."""
    return BaselineStorageCpuBenchmark()
