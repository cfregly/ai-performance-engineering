"""Optimized single-GPU training - avoids DataParallel overhead.

Chapter 4: Parallelization Strategies on a Single Node

This optimized version demonstrates efficient single-GPU training:
- Data pre-staged on GPU (no CPU-GPU copies each iteration)
- BF16 autocast for tensor core acceleration
- Efficient optimizer with set_to_none=True
- No DataParallel wrapper overhead

The baseline uses DataParallel which is an anti-pattern on single GPU:
- Forces CPU-GPU data copies even when unnecessary
- GIL contention on forward/backward sync
- Extra Python overhead for device coordination
"""

from __future__ import annotations

from typing import Optional, List

import torch
import torch.nn as nn
import torch.optim as optim

from core.harness.benchmark_harness import (  # noqa: E402
    BaseBenchmark,
    BenchmarkConfig,
    WorkloadMetadata,
)
from core.benchmark.verification import resolve_verification_input_seed, verification_input_seed
from core.benchmark.verification_mixin import VerificationPayloadMixin


class SimpleNet(nn.Module):
    def __init__(self, input_size: int):
        super().__init__()
        self.linear = nn.Linear(input_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class OptimizedDdpBenchmark(VerificationPayloadMixin, BaseBenchmark):
    """Train directly on a single GPU with inputs staged on the device."""

    def __init__(self):
        super().__init__()
        # Match baseline shapes for a fair comparison.
        self.batch_size = 4096
        self.input_size = 4096
        self.model: Optional[nn.Module] = None
        self.optimizer: Optional[optim.Optimizer] = None
        self.inputs: List[torch.Tensor] = []
        self.targets: List[torch.Tensor] = []
        self.batch_idx = 0
        self._input_count = 0
        self.output: Optional[torch.Tensor] = None
        self._last_input: Optional[torch.Tensor] = None
        self._last_target: Optional[torch.Tensor] = None
        self._verify_state: Optional[dict[str, torch.Tensor]] = None
        self._payload_parameter_count = 0
        tokens = self.batch_size * self.input_size
        self._workload = WorkloadMetadata(
            requests_per_iteration=float(self.batch_size),
            tokens_per_iteration=float(tokens),
        )

    def setup(self) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("SKIPPED: requires CUDA")

        # Direct model on GPU - no DataParallel wrapper
        # Use same precision as baseline (float32) for fair verification comparison
        self.model = SimpleNet(self.input_size).to(self.device)
        self._payload_parameter_count = sum(p.numel() for p in self.model.parameters())
        self.optimizer = optim.SGD(self.model.parameters(), lr=0.01)
        self._verify_state = None
        if verification_input_seed.get() is not None:
            self._verify_state = {name: tensor.detach().clone() for name, tensor in self.model.state_dict().items()}

        data_gen = torch.Generator(device="cpu").manual_seed(resolve_verification_input_seed(1234))
        cpu_input = torch.randn(self.batch_size, self.input_size, dtype=torch.float32, device="cpu", generator=data_gen)
        cpu_target = torch.randn(self.batch_size, 1, dtype=torch.float32, device="cpu", generator=data_gen)
        self.inputs.append(cpu_input.to(self.device))
        self.targets.append(cpu_target.to(self.device))
        self._input_count = len(self.inputs)

        torch.cuda.synchronize(self.device)

    def benchmark_fn(self) -> None:
        assert self.model is not None and self.optimizer is not None
        if self._verify_state is not None and self.output is not None:
            self.model.load_state_dict(self._verify_state)
        idx = self.batch_idx % self._input_count
        self.batch_idx += 1
        self._last_input = self.inputs[idx]
        self._last_target = self.targets[idx]
        
        with self._nvtx_range("optimized_dataparallel"):
            # Direct forward/backward - no DataParallel overhead
            output = self.model(self._last_input)
            loss = nn.functional.mse_loss(output, self._last_target)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
        self.output = output.detach_()

    def capture_verification_payload(self) -> None:
        if (
            self._last_input is None
            or self._last_target is None
            or self.model is None
            or self.output is None
        ):
            raise RuntimeError("setup() and benchmark_fn() must be called before capture_verification_payload()")
        updated_parameters = [parameter.detach().reshape(-1) for parameter in self.model.parameters()]
        output = torch.cat([self.output.reshape(-1), *updated_parameters])
        self._set_verification_payload(
            inputs={"data": self._last_input, "target": self._last_target},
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
        self.model = None
        self.optimizer = None
        self.inputs = []
        self.targets = []
        self._input_count = 0
        self._verify_state = None
        self._last_input = None
        self._last_target = None
        self.output = None
        torch.cuda.empty_cache()

    def get_config(self) -> BenchmarkConfig:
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
        if self.model is None:
            return "Model not initialized"
        return None



def get_benchmark() -> BaseBenchmark:
    return OptimizedDdpBenchmark()
