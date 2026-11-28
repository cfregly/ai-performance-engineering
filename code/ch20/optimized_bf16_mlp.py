"""Run the shared eager MLP with preconverted BF16 weights and activations."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from ch20.bf16_mlp_common import EagerMLP, MLP_OUTPUT_TOLERANCE, MLP_SETUP_PREWARM_ITERATIONS
from core.benchmark.verification_mixin import VerificationPayloadMixin
from core.harness.benchmark_harness import BaseBenchmark, BenchmarkConfig, WorkloadMetadata


class OptimizedBF16MLPBenchmark(VerificationPayloadMixin, BaseBenchmark):
    """Optimized: BF16 precision on the same eager MLP graph."""

    signature_equivalence_group = "ch20_bf16_mlp_precision"
    signature_equivalence_ignore_fields = ("precision_flags",)
    
    def __init__(self):
        super().__init__()
        self.model: Optional[nn.Module] = None
        self.x: Optional[torch.Tensor] = None
        self._x_model_dtype: Optional[torch.Tensor] = None
        self._model_dtype: Optional[torch.dtype] = None
        self._logical_parameters: dict[str, torch.Tensor] = {}
        self.output: Optional[torch.Tensor] = None
        self._materialization_buffer: Optional[torch.Tensor] = None
        self._verify_output_buffer: Optional[torch.Tensor] = None
        self.batch_size = 128
        self.hidden_dim = 2048  # Match baseline
        # Each input row is one token. hidden_dim is its feature width, not a token count.
        self._workload = WorkloadMetadata(
            requests_per_iteration=float(self.batch_size),
            tokens_per_iteration=float(self.batch_size),
        )
        self._payload_parameter_count = 0
        self._verification_payload = None
    
    def setup(self) -> None:
        self._verification_payload = None
        if self.device.type not in ("cpu", "cuda"):
            raise RuntimeError("SKIPPED: The MLP precision comparison supports CPU and CUDA devices")
        if self.device.type == "cuda":
            with torch.cuda.device(self.device):
                if not torch.cuda.is_bf16_supported(including_emulation=False):
                    raise RuntimeError("SKIPPED: The BF16 MLP requires native CUDA BF16 support")
        self._model_dtype = torch.bfloat16
        self.model = EagerMLP(self.hidden_dim)
        # Retain the logical FP32 source on CPU while moving the BF16 model to the measuring device.
        self._logical_parameters = {
            f"parameter.{name}": parameter.detach()
            for name, parameter in self.model.named_parameters()
        }
        self.model.to(device=self.device, dtype=self._model_dtype).eval()
        self._payload_parameter_count = sum(p.numel() for p in self.model.parameters())
        self.x = torch.randn(self.batch_size, self.hidden_dim, device=self.device, dtype=torch.float32)
        self.refresh_verification_inputs()
        self.output = None
        self._materialization_buffer = torch.empty((), device=self.device, dtype=self._model_dtype)
        self._verify_output_buffer = torch.empty_like(self.x, dtype=torch.float32)
        
        for _ in range(MLP_SETUP_PREWARM_ITERATIONS):
            with torch.inference_mode():
                _ = self.model(self._x_model_dtype)

    def refresh_verification_inputs(self) -> None:
        """Refresh the activation after setup or an untimed verifier perturbation."""
        if self.x is None or self._model_dtype is None:
            raise RuntimeError("setup() must initialize inputs before refresh")
        self._x_model_dtype = self.x.to(dtype=self._model_dtype)

    def prepare_timed_iteration(self) -> None:
        self.output = None

    def benchmark_fn(self) -> None:
        assert self.model is not None and self.x is not None and self._x_model_dtype is not None
        assert self._materialization_buffer is not None

        with self._nvtx_range("multiple_techniques_optimized"):
            with torch.inference_mode():
                self.output = self.model(self._x_model_dtype)
                torch.sum(self.output, dim=(0, 1), out=self._materialization_buffer)

    def capture_verification_payload(self) -> None:
        assert (
            self.model is not None
            and self.x is not None
            and self._x_model_dtype is not None
            and self.output is not None
            and self._verify_output_buffer is not None
        )
        if (
            self.x.dtype != torch.float32
            or self._x_model_dtype.dtype != torch.bfloat16
            or not torch.equal(self._x_model_dtype, self.x.to(dtype=torch.bfloat16))
        ):
            raise RuntimeError("The timed BF16 activation does not match its FP32 source")
        for name, parameter in self.model.named_parameters():
            logical = self._logical_parameters[f"parameter.{name}"]
            if (
                logical.dtype != torch.float32
                or parameter.dtype != torch.bfloat16
                or not torch.equal(parameter.detach().cpu(), logical.to(dtype=torch.bfloat16))
            ):
                raise RuntimeError(f"Timed BF16 parameter {name} does not match its FP32 source")
        if self.output.dtype != torch.bfloat16:
            raise RuntimeError("The timed MLP output is outside BF16")
        self._verify_output_buffer.copy_(self.output, non_blocking=False)
        self._set_verification_payload(
            inputs={"x": self.x, **self._logical_parameters},
            output=self._verify_output_buffer,
            batch_size=self.batch_size,
            parameter_count=self._payload_parameter_count,
            output_tolerance=MLP_OUTPUT_TOLERANCE,
            precision_flags={
                "bf16": self.output.dtype == torch.bfloat16,
            },
        )
    
    def teardown(self) -> None:
        self.model = None
        self.x = None
        self.output = None
        self._x_model_dtype = None
        self._model_dtype = None
        self._logical_parameters = {}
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
        """Report the measured arm's precision and eager execution."""
        return {
            "ch20.uses_bf16": float(self.output is not None and self.output.dtype == torch.bfloat16),
            "ch20.uses_fused_ops": 0.0,
            "ch20.no_redundant_compute": 1.0,
        }

    def validate_result(self) -> Optional[str]:
        if self.model is None:
            return "Model not initialized"
        if self.x is None:
            return "Input tensor not initialized"
        return None

    def get_verify_output(self) -> torch.Tensor:
        return super().get_verify_output()


def get_benchmark() -> BaseBenchmark:
    return OptimizedBF16MLPBenchmark()
