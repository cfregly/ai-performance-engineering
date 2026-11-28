"""baseline_dataparallel.py - DataParallel baseline (anti-pattern)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.optim as optim


from typing import Optional

from core.harness.benchmark_harness import (  # noqa: E402
    BaseBenchmark,
    BenchmarkConfig,
    WorkloadMetadata,
)
from core.benchmark.verification import resolve_verification_input_seed, verification_input_seed
from core.benchmark.verification_mixin import VerificationPayloadMixin


class SimpleNet(nn.Module):
    """Lightweight network to expose DataParallel + H2D overhead."""
    
    def __init__(self, input_size: int):
        super().__init__()
        self.linear = nn.Linear(input_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class BaselineDataParallelBenchmark(VerificationPayloadMixin, BaseBenchmark):
    """DataParallel baseline - has GIL overhead and single-threaded execution."""
    
    def __init__(self):
        super().__init__()
        self.model = None
        self.optimizer = None
        self.data = None
        self.target = None
        self._gpu_data: Optional[torch.Tensor] = None
        self._gpu_target: Optional[torch.Tensor] = None
        self._verify_state: Optional[dict[str, torch.Tensor]] = None
        self._payload_parameter_count = 0
        # Large input to make per-iteration H2D copies dominate.
        self.input_size = 4096
        self.batch_size = 4096
        self.output: Optional[torch.Tensor] = None
        tokens = self.batch_size * self.input_size
        self._workload = WorkloadMetadata(
            requests_per_iteration=float(self.batch_size),
            tokens_per_iteration=float(tokens),
        )
    
    def setup(self) -> None:
        """Setup: Initialize model, optimizer, and data."""
        if not torch.cuda.is_available():
            raise RuntimeError("SKIPPED: requires CUDA")
        
        # Keep input tensors on CPU so DataParallel copies every iteration.
        model = SimpleNet(self.input_size).to(self.device)
        self._payload_parameter_count = sum(p.numel() for p in model.parameters())
        # IMPORTANT: Force DataParallel to a single device so baseline/optimized
        # remain comparable even on multi-GPU hosts.
        device_index = 0 if self.device.index is None else int(self.device.index)
        self.model = nn.DataParallel(model, device_ids=[device_index], output_device=device_index)
        self.optimizer = optim.SGD(self.model.parameters(), lr=0.01)
        self._verify_state = None
        if verification_input_seed.get() is not None:
            self._verify_state = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}

        data_gen = torch.Generator(device="cpu").manual_seed(resolve_verification_input_seed(1234))
        self.data = torch.randn(self.batch_size, self.input_size, dtype=torch.float32, device="cpu", generator=data_gen)
        self.target = torch.randn(self.batch_size, 1, dtype=torch.float32, device="cpu", generator=data_gen)
        self._gpu_data = torch.empty(self.batch_size, self.input_size, device=self.device, dtype=torch.float32)
        self._gpu_target = torch.empty(self.batch_size, 1, device=self.device, dtype=torch.float32)

        torch.cuda.synchronize(self.device)
    
    def benchmark_fn(self) -> None:
        """Benchmark: DataParallel training step."""
        assert self.model is not None and self.optimizer is not None
        assert self.data is not None and self.target is not None
        assert self._gpu_data is not None and self._gpu_target is not None
        if self._verify_state is not None and self.output is not None:
            self.model.module.load_state_dict(self._verify_state)
        with self._nvtx_range("dataparallel"):
            gpu_data = self._gpu_data
            gpu_target = self._gpu_target
            gpu_data.copy_(self.data, non_blocking=False)
            gpu_target.copy_(self.target, non_blocking=False)
            output = self.model(gpu_data)
            loss = nn.functional.mse_loss(output, gpu_target)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
        self.output = output.detach_()

    def capture_verification_payload(self) -> None:
        if (
            self.data is None
            or self.target is None
            or self.model is None
            or self.output is None
        ):
            raise RuntimeError("setup() and benchmark_fn() must be called before capture_verification_payload()")
        updated_parameters = [parameter.detach().reshape(-1) for parameter in self.model.parameters()]
        output = torch.cat([self.output.reshape(-1), *updated_parameters])
        self._set_verification_payload(
            inputs={"data": self.data, "target": self.target},
            output=output,
            batch_size=int(self.batch_size),
            parameter_count=self._payload_parameter_count,
            precision_flags={
                "fp16": False,
                "bf16": False,
                "fp8": False,
                "tf32": torch.backends.cuda.matmul.allow_tf32 if torch.cuda.is_available() else False,
            },
            output_tolerance=(1e-3, 1e-3),
        )

    
    def teardown(self) -> None:
        """Teardown: Clean up resources."""
        self.model = None
        self.optimizer = None
        self.data = None
        self.target = None
        self._gpu_data = None
        self._gpu_target = None
        self._verify_state = None
        self.output = None
        torch.cuda.empty_cache()
    
    def get_config(self) -> BenchmarkConfig:
        """Return benchmark configuration."""
        return BenchmarkConfig(
            iterations=20,
            warmup=5,
            adaptive_iterations=False,
            enable_memory_tracking=False,
            enable_profiling=False,
        )
    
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
        """Validate benchmark result."""
        if self.model is None:
            return "Model not initialized"
        if self.data is None:
            return "Data tensor not initialized"
        if self.target is None:
            return "Target tensor not initialized"
        # Check that model can produce valid output
        try:
            with torch.no_grad():
                test_output = self.model(self.data)
                if test_output.shape[0] != self.batch_size:
                    return f"Output batch size mismatch: expected {self.batch_size}, got {test_output.shape[0]}"
        except Exception as e:
            return f"Model forward pass failed: {e}"
        return None



def get_benchmark() -> BaseBenchmark:
    """Factory function for benchmark discovery."""
    return BaselineDataParallelBenchmark()
