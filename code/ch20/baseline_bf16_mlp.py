"""FP32 baseline for the Chapter 20 eager MLP precision comparison."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from ch20.bf16_mlp_common import EagerMLP, MLP_OUTPUT_TOLERANCE, MLP_SETUP_PREWARM_ITERATIONS
from core.benchmark.verification_mixin import VerificationPayloadMixin
from core.harness.benchmark_harness import BaseBenchmark, BenchmarkConfig, WorkloadMetadata


class BaselineBF16MLPBenchmark(VerificationPayloadMixin, BaseBenchmark):
    """Baseline: FP32 eager MLP used for the BF16 precision comparison."""

    signature_equivalence_group = "ch20_bf16_mlp_precision"
    signature_equivalence_ignore_fields = ("precision_flags",)
    
    def __init__(self):
        super().__init__()
        self.model: Optional[nn.Module] = None
        self.x: Optional[torch.Tensor] = None
        self.output: Optional[torch.Tensor] = None
        self._materialization_buffer: Optional[torch.Tensor] = None
        self._verify_output_buffer: Optional[torch.Tensor] = None
        self.batch_size = 128
        self.hidden_dim = 2048
        # Each input row is one token. hidden_dim is its feature width, not a token count.
        self._workload = WorkloadMetadata(
            requests_per_iteration=float(self.batch_size),
            tokens_per_iteration=float(self.batch_size),
        )
        self._payload_parameter_count = 0
    
    def setup(self) -> None:
        self._verification_payload = None
        if self.device.type not in ("cpu", "cuda"):
            raise RuntimeError("SKIPPED: The MLP precision comparison supports CPU and CUDA devices")
        self.model = EagerMLP(self.hidden_dim).to(device=self.device).eval()
        self._payload_parameter_count = sum(p.numel() for p in self.model.parameters())
        self.x = torch.randn(self.batch_size, self.hidden_dim, device=self.device, dtype=torch.float32)
        self.output = None
        self._materialization_buffer = torch.empty((), device=self.device, dtype=torch.float32)
        self._verify_output_buffer = torch.empty_like(self.x, dtype=torch.float32)
        for _ in range(MLP_SETUP_PREWARM_ITERATIONS):
            with torch.inference_mode():
                _ = self.model(self.x)
    
    def prepare_timed_iteration(self) -> None:
        self.output = None

    def benchmark_fn(self) -> None:
        assert self.model is not None and self.x is not None
        assert self._materialization_buffer is not None
        with self._nvtx_range("multiple_techniques_baseline"):
            with torch.inference_mode():
                out = self.model(self.x)
                torch.sum(out, dim=(0, 1), out=self._materialization_buffer)
                self.output = out

    def capture_verification_payload(self) -> None:
        assert (
            self.model is not None
            and self.x is not None
            and self.output is not None
            and self._verify_output_buffer is not None
        )
        if self.x.dtype != torch.float32 or self.output.dtype != torch.float32:
            raise RuntimeError("The baseline must consume and produce FP32 tensors")
        parameters = {}
        for name, parameter in self.model.named_parameters():
            if parameter.dtype != torch.float32:
                raise RuntimeError(f"Baseline parameter {name} is outside FP32")
            parameters[f"parameter.{name}"] = parameter.detach().cpu()
        self._verify_output_buffer.copy_(self.output, non_blocking=False)
        self._set_verification_payload(
            inputs={"x": self.x, **parameters},
            output=self._verify_output_buffer,
            batch_size=self.batch_size,
            parameter_count=self._payload_parameter_count,
            output_tolerance=MLP_OUTPUT_TOLERANCE,
            precision_flags={
                "tf32": self.device.type == "cuda" and torch.get_float32_matmul_precision() != "highest",
            },
        )
    
    def teardown(self) -> None:
        self.model = None
        self.x = None
        self.output = None
        self._materialization_buffer = None
        self._verify_output_buffer = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
    
    def get_config(self) -> BenchmarkConfig:
        return BenchmarkConfig(
            iterations=200,
            warmup=10,
            backend_policy="fp32_strict",
        )
    
    def get_workload_metadata(self):
        return self._workload

    def get_custom_metrics(self) -> Optional[dict]:
        """Return domain-specific metrics using standardized helper."""
        from core.benchmark.metrics import compute_ai_optimization_metrics
        return compute_ai_optimization_metrics(
            original_time_ms=getattr(self, '_last_elapsed_ms', None),
            ai_optimized_time_ms=None,
            suggestions_applied=None,
            suggestions_total=None,
        )

    def validate_result(self) -> Optional[str]:
        if self.model is None:
            return "Model not initialized"
        if self.x is None:
            return "Input tensor not initialized"
        return None

    def get_verify_output(self) -> torch.Tensor:
        return super().get_verify_output()


def get_benchmark() -> BaseBenchmark:
    return BaselineBF16MLPBenchmark()
