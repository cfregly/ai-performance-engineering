"""optimized_precisionfp8.py - torchao FP8 training benchmark."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

try:
    from torchao.float8.config import Float8LinearConfig, Float8LinearRecipeName
    from torchao.float8.float8_linear_utils import convert_to_float8_training
except Exception as exc:  # pragma: no cover
    Float8LinearConfig = None  # type: ignore[assignment]
    Float8LinearRecipeName = None  # type: ignore[assignment]
    convert_to_float8_training = None  # type: ignore[assignment]
    TORCHAO_IMPORT_ERROR = exc
else:
    TORCHAO_IMPORT_ERROR = None

from core.benchmark.verification_mixin import VerificationPayloadMixin
from core.harness.benchmark_harness import (
    BaseBenchmark,
    BenchmarkConfig,
    WorkloadMetadata,
)


class SimpleModel(nn.Module):
    """Two-layer MLP used for torchao Float8Linear runs.
    
    Note: Must match baseline_precisionfp8.py architecture for output verification.
    """

    def __init__(self, hidden_dim: int = 1024):
        super().__init__()
        self.fc1 = nn.Linear(hidden_dim, hidden_dim * 2)
        self.fc2 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.relu = nn.ReLU(inplace=True)  # Match baseline

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x


def _dequantize_fp8_training_output(raw_output: object) -> torch.Tensor:
    """Return the complete measured output as a plain tensor after timing."""
    with torch.inference_mode(False), torch.no_grad():
        if type(raw_output) is not torch.Tensor:
            to_original_precision = getattr(raw_output, "to_original_precision", None)
            if not callable(to_original_precision):
                raise TypeError(
                    "FP8 measured output is a tensor subclass without "
                    "to_original_precision()"
                )
            raw_output = to_original_precision()
        if type(raw_output) is not torch.Tensor:
            raise TypeError("FP8 dequantization did not return a plain torch.Tensor")
    return raw_output


class OptimizedFP8Benchmark(VerificationPayloadMixin, BaseBenchmark):
    """Optimized FP8 path using torchao Float8Linear training kernels."""

    signature_equivalence_group = "ch13_precisionfp8_precision"
    signature_equivalence_ignore_fields = ("precision_flags",)

    def __init__(self):
        super().__init__()
        self.model: Optional[nn.Module] = None
        self.inputs: Optional[torch.Tensor] = None
        self.inputs_fp16: Optional[torch.Tensor] = None
        self.targets: Optional[torch.Tensor] = None
        self.targets_fp16: Optional[torch.Tensor] = None
        self.optimizer: Optional[torch.optim.Optimizer] = None
        self.criterion: Optional[nn.Module] = None
        self.output: Optional[torch.Tensor] = None
        self.loss: Optional[torch.Tensor] = None
        self.parameter_count: int = 0
        self.batch_size = 8192
        self.hidden_dim = 8192
        tokens = self.batch_size * self.hidden_dim
        self._workload = WorkloadMetadata(
            requests_per_iteration=1.0,
            tokens_per_iteration=float(tokens),
        )
        self.register_workload_metadata(
            requests_per_iteration=1.0,
            tokens_per_iteration=float(tokens),
        )

    def setup(self) -> None:
        if TORCHAO_IMPORT_ERROR is not None:
            raise RuntimeError(
                f"SKIPPED: torchao is required for {self.__class__.__name__}: {TORCHAO_IMPORT_ERROR}"
            )
        # Harness provides seeding - creation order must match baseline
        model = SimpleModel(hidden_dim=self.hidden_dim).to(self.device).half().train()
        fp8_config = Float8LinearConfig.from_recipe_name(Float8LinearRecipeName.TENSORWISE)
        model = convert_to_float8_training(model, config=fp8_config)
        
        # Create inputs/targets in same order as baseline for verification
        self.inputs = torch.randn(
            self.batch_size,
            self.hidden_dim,
            device=self.device,
            dtype=torch.float32,
        )
        self.targets = torch.randn(
            self.batch_size,
            self.hidden_dim,
            device=self.device,
            dtype=torch.float32,
        )
        self.inputs_fp16 = self.inputs.to(torch.float16)
        self.targets_fp16 = self.targets.to(torch.float16)
        
        self.model = model
        self.parameter_count = sum(p.numel() for p in self.model.parameters())
        
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=0.01)
        self.criterion = nn.MSELoss()

        # Setup warmup advances both comparison arms by the same updates.
        for _ in range(5):
            self._train_step()
        self._synchronize()
        self.optimizer.zero_grad(set_to_none=True)
        self.register_workload_metadata(
            requests_per_iteration=self._workload.requests_per_iteration,
            tokens_per_iteration=self._workload.tokens_per_iteration,
        )

    def _train_step(self) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.model and self.inputs_fp16 is not None and self.targets_fp16 is not None
        assert self.optimizer and self.criterion is not None
        self.optimizer.zero_grad(set_to_none=True)
        outputs = self.model(self.inputs_fp16)
        loss = self.criterion(outputs, self.targets_fp16)
        loss.backward()
        self.optimizer.step()
        return outputs, loss

    def benchmark_fn(self) -> None:
        if self.inputs_fp16 is None or self.targets_fp16 is None:
            raise RuntimeError("Training inputs not initialized")
        self.output = None
        self.loss = None
        with self._nvtx_range("optimized_precisionfp8"):
            self.output, self.loss = self._train_step()

    def capture_verification_payload(self) -> None:
        if (
            self.output is None
            or self.loss is None
            or self.inputs_fp16 is None
            or self.targets_fp16 is None
        ):
            raise RuntimeError("setup() and benchmark_fn() must run before capture_verification_payload()")
        self.output = _dequantize_fp8_training_output(self.output)
        self._set_verification_payload(
            inputs={"input": self.inputs_fp16, "target": self.targets_fp16},
            output=self.output,
            batch_size=self.inputs_fp16.shape[0],
            parameter_count=self.parameter_count,
            precision_flags={
                "fp16": True,
                "bf16": False,
                "fp8": True,
                "tf32": torch.backends.cuda.matmul.allow_tf32 if torch.cuda.is_available() else False,
            },
            output_tolerance=(0.25, 2.0),
        )

    def get_verify_output(self) -> dict[str, torch.Tensor]:
        """Return the complete predictions and loss from the measured update."""
        predictions = super().get_verify_output()
        if self.loss is None:
            raise RuntimeError("benchmark_fn() must retain its measured loss")
        return {
            "predictions": predictions,
            "loss": self.loss.detach().clone(),
        }

    def teardown(self) -> None:
        self.model = None
        self.inputs = None
        self.inputs_fp16 = None
        self.targets = None
        self.targets_fp16 = None
        self.optimizer = None
        self.criterion = None
        self.output = None
        self.loss = None
        super().teardown()

    def get_config(self) -> BenchmarkConfig:
        # Keep stateful training on the same update count in both arms.
        return BenchmarkConfig(
            adaptive_iterations=False,
            iterations=50,
            warmup=10,
            enable_memory_tracking=False,
            enable_profiling=False,
        )

    def get_custom_metrics(self) -> Optional[dict]:
        """Return domain-specific metrics using standardized helper."""
        from core.benchmark.metrics import compute_precision_metrics
        return compute_precision_metrics(
            fp32_time_ms=None,
            reduced_precision_time_ms=getattr(self, '_last_elapsed_ms', None),
            precision_type="fp8",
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
    return OptimizedFP8Benchmark()
