"""baseline_performance.py - Baseline performance benchmark (goodput measurement).

Implements BaseBenchmark for harness integration.
"""

from __future__ import annotations

import torch

from core.common.device_utils import get_usable_cuda_or_cpu
from core.utils.warning_filters import warn_optional_component_unavailable

try:
    import ch01.arch_config  # noqa: F401 - Apply chapter defaults
except ImportError as exc:
    warn_optional_component_unavailable(
        "ch01.arch_config",
        exc,
        impact="Chapter 1 architecture defaults were not applied; benchmark continues with stock runtime settings",
        context="ch01.baseline_performance import",
    )

from typing import Optional

from core.harness.benchmark_harness import BaseBenchmark, BenchmarkConfig
from core.benchmark.verification_mixin import VerificationPayloadMixin
from core.profiling.nvtx_helper import get_nvtx_enabled, nvtx_range
from ch01.performance_common import (
    build_training_mlp,
    PERFORMANCE_COMPARISON_UNAVAILABLE_REASON,
    TF32State,
    get_environment_custom_metrics,
    restore_tf32_state,
    set_tf32_state,
    TrainingVerificationMixin,
)
from ch01.workload_config import WORKLOAD


def _warn_cuda_probe_failure(message: str) -> None:
    print(f"WARNING: {message}")


class BaselinePerformanceBenchmark(TrainingVerificationMixin, VerificationPayloadMixin, BaseBenchmark):
    """Benchmark implementation following BaseBenchmark."""

    allow_cpu = True
    comparison_unavailable_reason = PERFORMANCE_COMPARISON_UNAVAILABLE_REASON
    signature_equivalence_group = "ch01_performance_precision"
    signature_equivalence_ignore_fields = ("precision_flags",)
    _manage_tf32_state = True
    _training_nvtx_label = "baseline_performance"
    
    def __init__(self):
        super().__init__()
        self.device = get_usable_cuda_or_cpu(warning_handler=_warn_cuda_probe_failure)
        self.model = None
        self.data = None
        self.target = None
        self.optimizer = None
        self.workload = WORKLOAD
        self.batch_size = self.workload.microbatch_size
        self.num_microbatches = self.workload.performance_microbatches
        self.fusion = 8
        self.hidden_dim = self.workload.performance_hidden_dim
        self.microbatches = None
        self.targets = None
        self._verify_input = None
        self.parameter_count = 0
        self._training_groups = None
        self._model_dtype = torch.float32
        self._enable_nvtx = False
        self._tf32_state: TF32State | None = None
        samples = float(self.batch_size * self.num_microbatches)
        self.register_workload_metadata(samples_per_iteration=samples)
    
    def setup(self) -> None:
        """Create matched logical operands and prepare the timed training groups."""
        if self._manage_tf32_state:
            self._tf32_state = set_tf32_state(False)
        self._verification_payload = None
        self._model_dtype = self._training_dtype()
        self.model = build_training_mlp(self.hidden_dim)
        logical_initial_parameters = None
        if self._model_dtype != torch.float32:
            logical_initial_parameters = tuple(
                (name, parameter.detach()) for name, parameter in self.model.named_parameters()
            )
        self.model.to(self.device, dtype=self._model_dtype).eval()
        self.parameter_count = sum(p.numel() for p in self.model.parameters())
        self.microbatches = [
            torch.randn(self.batch_size, self.hidden_dim, device=self.device, dtype=torch.float32)
            for _ in range(self.num_microbatches)
        ]
        self.targets = [
            torch.randint(0, 10, (self.batch_size,), device=self.device)
            for _ in range(self.num_microbatches)
        ]
        
        self._verify_input = self.microbatches[0]
        self._refresh_training_input_materialization()
        first_batch, first_target = self._training_groups[0][0][0]
        config = getattr(self, "_config", None) or self.get_config()
        self._enable_nvtx = get_nvtx_enabled(config) if config else False
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=1e-3)
        self._initialize_training_verification(
            updates_per_iteration=(len(self.microbatches) + self.fusion - 1) // self.fusion,
            microbatches_per_iteration=len(self.microbatches),
            samples_per_iteration=sum(int(batch.shape[0]) for batch in self.microbatches),
            logical_initial_parameters=logical_initial_parameters,
        )
        # Warm up: run a few iterations so kernel autotuning/caches are populated
        # before the harness starts timing (and to amortize compile overhead if enabled).
        for _ in range(3):
            self.optimizer.zero_grad(set_to_none=True)
            logits = self.model(first_batch)
            loss = torch.nn.functional.cross_entropy(logits, first_target)
            loss.backward()
            self.optimizer.step()
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self.optimizer.zero_grad(set_to_none=True)

    def _training_dtype(self) -> torch.dtype:
        return torch.float32

    def _refresh_training_input_materialization(self) -> None:
        self._training_groups = []
        for start in range(0, len(self.microbatches), self.fusion):
            data_group = tuple(
                batch.to(dtype=self._model_dtype)
                for batch in self.microbatches[start : start + self.fusion]
            )
            target_group = tuple(self.targets[start : start + self.fusion])
            paired_group = tuple(zip(data_group, target_group, strict=True))
            self._training_groups.append((paired_group, len(paired_group)))

    def _validate_training_input_materialization(self) -> None:
        offset = 0
        for group, group_size in self._training_groups:
            expected_size = min(self.fusion, len(self.microbatches) - offset)
            if group_size != expected_size or len(group) != expected_size:
                raise RuntimeError("Timed training groups do not cover the logical microbatches")
            for data, target in group:
                logical = self.microbatches[offset]
                if (
                    logical.dtype != torch.float32
                    or data.dtype != self._model_dtype
                    or data.device != logical.device
                    or not torch.equal(data, logical.to(dtype=self._model_dtype))
                    or target is not self.targets[offset]
                    or target.dtype != torch.int64
                ):
                    raise RuntimeError(f"Timed microbatch {offset} does not match its logical input and target")
                offset += 1
        if offset != len(self.microbatches):
            raise RuntimeError("Timed training groups do not cover the logical microbatches")
    
    def benchmark_fn(self) -> None:
        """Function to benchmark."""
        assert self._training_groups is not None
        with nvtx_range(self._training_nvtx_label, enable=self._enable_nvtx):
            for paired_group, group_size in self._training_groups:
                self.optimizer.zero_grad(set_to_none=True)
                for data, target in paired_group:
                    logits = self.model(data)
                    loss = torch.nn.functional.cross_entropy(logits, target)
                    (loss / group_size).backward()
                self.optimizer.step()

    def capture_verification_payload(self) -> None:
        if self.model is None or self._verify_input is None:
            raise RuntimeError("setup() and benchmark_fn() must run before capture_verification_payload()")
        if any(parameter.dtype != self._model_dtype for parameter in self.model.parameters()):
            raise RuntimeError(f"Timed model parameters must use {self._model_dtype}")
        model_dtype = next(self.model.parameters()).dtype
        training_inputs, training_result = self._capture_training_verification_result()
        self._set_verification_payload(
            inputs=training_inputs,
            output=training_result,
            batch_size=self._verify_input.shape[0],
            parameter_count=int(self.parameter_count),
            precision_flags={
                "fp16": model_dtype == torch.float16,
                "bf16": model_dtype == torch.bfloat16,
                "fp8": False,
                "tf32": torch.cuda.is_available() and bool(torch.backends.cuda.matmul.allow_tf32),
            },
            output_tolerance=(1e-4, 1e-5),
        )

    
    def teardown(self) -> None:
        """Cleanup."""
        self._clear_training_verification()
        del self.model, self.microbatches, self.targets, self.optimizer
        self._training_groups = None
        self._verify_input = None
        restore_tf32_state(self._tf32_state)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    def get_config(self) -> BenchmarkConfig:
        """Return benchmark-specific config."""
        # Keep stateful training on the same update count in both arms.
        return BenchmarkConfig(
            adaptive_iterations=False,
            iterations=5,
            warmup=10,
        )
    
    def get_custom_metrics(self) -> Optional[dict]:
        """Return real runtime environment metrics for this benchmark host."""
        return get_environment_custom_metrics()

    def validate_result(self) -> Optional[str]:
        """Validate benchmark result."""
        if self.model is None:
            return "Model not initialized"
        if not self.microbatches:
            return "Data not initialized"
        if self._training_result is None:
            return "Measured training state is unavailable"
        if not bool(torch.isfinite(self._training_result).all()):
            return "Measured training state contains non-finite values"
        return None


def get_benchmark() -> BaseBenchmark:
    """Factory function for harness discovery."""
    return BaselinePerformanceBenchmark()
