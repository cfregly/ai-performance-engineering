"""optimized_precision_mixed.py - Mixed precision optimization (optimized)."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from torch.amp import autocast

from core.benchmark.verification_mixin import VerificationPayloadMixin
from core.harness.benchmark_harness import BaseBenchmark, BenchmarkConfig, WorkloadMetadata


class SimpleModel(nn.Module):
    """Simple model for precision comparison."""
    
    def __init__(self, hidden_dim: int = 1024, depth: int = 4):
        super().__init__()
        self.depth = depth
        self.in_proj = nn.Linear(hidden_dim, hidden_dim * 2)
        self.out_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        self.hidden = nn.ModuleList([
            nn.Linear(hidden_dim * 2, hidden_dim * 2) for _ in range(depth)
        ])
        self.act = nn.GELU()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.in_proj(x))
        for layer in self.hidden:
            x = self.act(layer(x))
        x = self.out_proj(x)
        return x

class OptimizedPrecisionMixedBenchmark(VerificationPayloadMixin, BaseBenchmark):
    """Mixed precision - uses autocast and torch.compile."""

    comparison_unavailable_reason = (
        "B200 full-output calibration is required because the former "
        "FP32-to-BF16 training tolerance accepts an all-zero output."
    )
    signature_equivalence_group = "ch13_precisionmixed_precision"
    signature_equivalence_ignore_fields = ("precision_flags",)
    
    def __init__(self):
        super().__init__()
        self.model = None
        self.inputs = None
        self.targets = None
        self.inputs_fp32 = None
        self.targets_fp32 = None
        self.optimizer = None
        self.criterion = None
        self.batch_size = 512
        # Match the larger GEMM-heavy workload so BF16 autocast is compared
        # against the same training shape as the FP32 baseline.
        self.hidden_dim = 3072
        self.micro_steps = 4
        self._micro_step_range = range(self.micro_steps)
        # Each input row is one token, and each micro step passes every row through
        # the model. hidden_dim is the feature width of a row, not a token count.
        tokens = self.batch_size * self.micro_steps
        self._workload = WorkloadMetadata(
            requests_per_iteration=float(self.micro_steps),
            tokens_per_iteration=float(tokens),
        )
        self.output = None
        self._verify_input: Optional[torch.Tensor] = None
        self._verify_output_buffer: Optional[torch.Tensor] = None
        self.parameter_count: int = 0
        self.register_workload_metadata(
            requests_per_iteration=float(self.micro_steps),
            tokens_per_iteration=float(tokens),
        )
    
    def setup(self) -> None:
        """Setup: Initialize model with mixed precision."""
        
        # Keep the "precision mixed" story focused: use bf16 autocast with FP32 weights.
        # BF16 keeps the FP32 exponent range and typically does not require gradient scaling.
        # without introducing torch.compile overhead into this specific benchmark.
        self.model = SimpleModel(hidden_dim=self.hidden_dim).to(self.device).train()
        self.parameter_count = sum(p.numel() for p in self.model.parameters())
        
        self.inputs_fp32 = torch.randn(self.batch_size, self.hidden_dim, device=self.device, dtype=torch.float32)
        self.targets_fp32 = torch.randn(self.batch_size, self.hidden_dim, device=self.device, dtype=torch.float32)
        self.inputs = self.inputs_fp32.to(dtype=torch.bfloat16)
        self.targets = self.targets_fp32.to(dtype=torch.bfloat16)
        self._micro_step_range = range(self.micro_steps)
        self._verify_input = self.inputs_fp32.detach().clone()
        self._verify_output_buffer = torch.empty_like(self._verify_input, dtype=torch.float32)
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=0.01)
        self.criterion = nn.MSELoss()
        
        for _ in range(3):
            self.optimizer.zero_grad(set_to_none=True)
            with autocast("cuda", dtype=torch.bfloat16):
                outputs = self.model(self.inputs)
                loss = self.criterion(outputs, self.targets)
            loss.backward()
            self.optimizer.step()
        self._synchronize()
        self.optimizer.zero_grad(set_to_none=True)
    
    def benchmark_fn(self) -> None:
        """Function to benchmark - mixed precision training."""
        if (
            self.model is None
            or self.inputs is None
            or self.targets is None
            or self.optimizer is None
            or self.criterion is None
        ):
            raise RuntimeError("Benchmark not configured")
        with self._nvtx_range("optimized_precision_mixed"):
            for _ in self._micro_step_range:
                self.optimizer.zero_grad(set_to_none=True)
                
                with autocast("cuda", dtype=torch.bfloat16):
                    outputs = self.model(self.inputs)
                    loss = self.criterion(outputs, self.targets)
                
                loss.backward()
                self.optimizer.step()
            self.output = outputs.detach_()
        if self._verify_input is None or self.output is None:
            raise RuntimeError("Verification input/output not initialized")

    def capture_verification_payload(self) -> None:
        if self._verify_input is None or self.output is None or self._verify_output_buffer is None:
            raise RuntimeError("Verification input/output not initialized")
        self._verify_output_buffer.copy_(self.output)
        self._set_verification_payload(
            inputs={"input": self._verify_input},
            output=self._verify_output_buffer,
            batch_size=self._verify_input.shape[0],
            parameter_count=self.parameter_count,
            precision_flags={
                "fp16": False,
                "bf16": True,
                "fp8": False,
                "tf32": torch.backends.cuda.matmul.allow_tf32,
            },
            output_tolerance=(0.5, 5.0),
        )

    def teardown(self) -> None:
        """Cleanup."""
        self.model = None
        self.inputs = None
        self.targets = None
        self.inputs_fp32 = None
        self.targets_fp32 = None
        self.optimizer = None
        self.criterion = None
        self.output = None
        self._verify_input = None
        self._verify_output_buffer = None
        super().teardown()
    
    def get_config(self) -> BenchmarkConfig:
        """Return benchmark configuration."""
        # Keep stateful training on the same update count in both arms.
        return BenchmarkConfig(
            adaptive_iterations=False,
            iterations=50,
            warmup=10,
            enable_memory_tracking=False,
            enable_profiling=False,
            backend_policy="fp32_strict",
        )
    def get_workload_metadata(self) -> Optional[WorkloadMetadata]:
        return self._workload
    
    def get_custom_metrics(self) -> Optional[dict]:
        return None

    def validate_result(self) -> Optional[str]:
        """Validate benchmark result."""
        if self.model is None:
            return "Model not initialized"
        return None

def get_benchmark() -> OptimizedPrecisionMixedBenchmark:
    """Factory function for harness discovery."""
    return OptimizedPrecisionMixedBenchmark()
