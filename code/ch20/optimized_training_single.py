"""optimized_training_single.py - Optimized single-GPU training loop.

Optimizations (Ch20):
- Compile the same FP32 model used by the eager baseline
- Keep the same unfused AdamW update semantics
- Use set_to_none=True for zero_grad
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


from ch20.training_single_verification import (
    capture_training_state,
    restore_seeded_parameters,
    restore_warmed_training_start,
    snapshot_seeded_parameters,
    snapshot_training_inputs,
    training_output_tolerances,
)
from core.benchmark.verification import verification_input_seed
from core.benchmark.verification_mixin import VerificationPayloadMixin
from core.harness.benchmark_harness import BaseBenchmark, BenchmarkConfig, WorkloadMetadata


class SimpleModel(nn.Module):
    """Simple model for training demonstration."""
    
    def __init__(self, hidden_dim: int = 1024):
        super().__init__()
        self.fc1 = nn.Linear(hidden_dim, hidden_dim * 2)
        self.fc2 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class OptimizedTrainingSingleBenchmark(VerificationPayloadMixin, BaseBenchmark):
    """Compiled single-GPU training loop with matched IEEE FP32 updates."""
    
    def __init__(self):
        super().__init__()
        self.model: Optional[nn.Module] = None
        self.inputs: Optional[torch.Tensor] = None
        self.targets: Optional[torch.Tensor] = None
        self.optimizer: Optional[torch.optim.Optimizer] = None
        self.criterion: Optional[nn.Module] = None
        self.output: Optional[torch.Tensor] = None
        self.loss: Optional[torch.Tensor] = None
        self.batch_size = 32
        self.hidden_dim = 8192
        self.train_steps = 6
        self._train_step_range = range(self.train_steps)
        # Each input row is one token, and each train step passes every row through the model.
        self._workload = WorkloadMetadata(
            requests_per_iteration=float(self.batch_size),
            tokens_per_iteration=float(self.batch_size * self.train_steps),
        )
        self._payload_parameter_count = 0
        self._seeded_parameters: dict[str, torch.Tensor] | None = None
        self._verification_start: dict[str, torch.Tensor] | None = None
        self._measured_start: dict[str, torch.Tensor] | None = None
    
    def setup(self) -> None:
        self._verification_start = None
        self._measured_start = None
        self._seeded_parameters = None
        base_model = SimpleModel(hidden_dim=self.hidden_dim).to(self.device).float().train()
        self.model = torch.compile(base_model, mode="reduce-overhead")
        self._payload_parameter_count = sum(p.numel() for p in self.model.parameters())
        
        self.inputs = torch.randn(self.batch_size, self.hidden_dim, device=self.device, dtype=torch.float32)
        self.targets = torch.randn(self.batch_size, self.hidden_dim, device=self.device, dtype=torch.float32)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.01)
        self._seeded_parameters = snapshot_seeded_parameters(self.model)
        if verification_input_seed.get() is not None:
            self._verification_start = self._seeded_parameters
        self.criterion = nn.MSELoss()
        self.output = None
        self.loss = None
        self._train_step_range = range(self.train_steps)
        self._synchronize()

    def prepare_timed_iteration(self) -> None:
        if self._measured_start is None:
            if self.model is None or self.optimizer is None:
                raise RuntimeError("setup() must initialize the model and AdamW before timing")
            if self._seeded_parameters is None:
                raise RuntimeError("setup() must retain the seeded model before timing")
            restore_warmed_training_start(
                self.model,
                self.optimizer,
                self._seeded_parameters,
            )
            self._measured_start = snapshot_training_inputs(self.model, self.optimizer)

    def benchmark_fn(self) -> None:
        assert self.model is not None and self.inputs is not None and self.targets is not None
        assert self.optimizer is not None and self.criterion is not None
        self.output = None
        self.loss = None
        with self._nvtx_range("training_optimized"):
            for _ in self._train_step_range:
                self.optimizer.zero_grad(set_to_none=True)
                outputs = self.model(self.inputs)
                loss = self.criterion(outputs, self.targets)
                loss.backward()
                self.optimizer.step()
            self.output = outputs
            self.loss = loss

    def capture_verification_payload(self) -> None:
        if (
            self.model is None
            or self.inputs is None
            or self.targets is None
            or self.output is None
            or self.loss is None
        ):
            raise RuntimeError("setup() and benchmark_fn() must be called before capture_verification_payload()")
        if self._measured_start is None:
            raise RuntimeError("The starting training state was not captured before timing")
        self._set_verification_payload(
            inputs={"inputs": self.inputs, "targets": self.targets, **self._measured_start},
            output=self.output,
            batch_size=self.batch_size,
            parameter_count=self._payload_parameter_count,
            output_tolerance=(1e-2, 1e-2),
            output_tolerances=training_output_tolerances(self.model),
        )

    def refresh_verification_inputs(self) -> None:
        if self.model is not None and self.optimizer is not None and self._verification_start is not None:
            restore_seeded_parameters(self.model, self._verification_start)
            self.optimizer.state.clear()
            self._measured_start = None

    def get_verify_output(self) -> dict[str, torch.Tensor]:
        """Return the measured predictions, loss, model and AdamW state."""
        predictions = super().get_verify_output()
        if self.model is None or self.optimizer is None or self.loss is None:
            raise RuntimeError("benchmark_fn() must retain its measured model, optimizer and loss")
        return {
            "predictions": predictions,
            "loss": self.loss.detach().clone(),
            **capture_training_state(self.model, self.optimizer, self._payload_parameter_count),
        }

    def teardown(self) -> None:
        self.model = None
        self.inputs = None
        self.targets = None
        self.optimizer = None
        self._seeded_parameters = None
        self._verification_start = None
        self._measured_start = None
        self.criterion = None
        self.output = None
        self.loss = None
        torch.cuda.empty_cache()
    
    def get_config(self) -> BenchmarkConfig:
        # Keep stateful training on the same update count in both arms.
        return BenchmarkConfig(
            adaptive_iterations=False,
            iterations=50,
            warmup=10,
            enable_memory_tracking=False,
            enable_profiling=False,
            backend_policy="fp32_strict",
        )
    
    def get_workload_metadata(self):
        return self._workload

    def get_custom_metrics(self) -> Optional[dict]:
        """Return domain-specific metrics using standardized helper."""
        from core.benchmark.metrics import compute_ai_optimization_metrics
        return compute_ai_optimization_metrics(
            original_time_ms=None,
            ai_optimized_time_ms=getattr(self, '_last_elapsed_ms', None),
            suggestions_applied=None,
            suggestions_total=None,
        )

    def validate_result(self) -> Optional[str]:
        if self.model is None:
            return "Model not initialized"
        if self.output is None or self.loss is None:
            return "Measured training output not initialized"
        if not torch.isfinite(self.output).all() or not torch.isfinite(self.loss).all():
            return "Measured training output contains non-finite values"
        return None

def get_benchmark() -> BaseBenchmark:
    return OptimizedTrainingSingleBenchmark()
