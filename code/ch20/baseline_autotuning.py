"""baseline_autotuning.py - Eager-mode baseline for autotuning benchmarks.

Pairs with `optimized_autotuning.py`, which uses `torch.compile(..., mode="max-autotune")`
to exercise Inductor autotuning paths while keeping outputs comparable.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

import ch20.arch_config  # noqa: F401 - Apply chapter defaults

from core.benchmark.verification_mixin import VerificationPayloadMixin
from core.harness.benchmark_harness import BaseBenchmark, BenchmarkConfig, WorkloadMetadata
from ch20.autotuning_common import AUTOTUNING_SETUP_PREWARM_ITERS, AutotuneModel


class BaselineAutotuningBenchmark(VerificationPayloadMixin, BaseBenchmark):
    """Runs the eager model to establish the autotuning baseline."""

    def __init__(self) -> None:
        super().__init__()
        self.model: Optional[nn.Module] = None
        self.inputs: Optional[torch.Tensor] = None
        # Use a pointwise-heavy workload so kernel-fusion wins are visible above noise.
        self.batch = 1024
        self.hidden_dim = 4096
        # Each input row is one token. hidden_dim is its feature width, not a token count.
        self._workload = WorkloadMetadata(
            requests_per_iteration=float(self.batch),
            tokens_per_iteration=float(self.batch),
        )
        self.output: Optional[torch.Tensor] = None
        self._payload_parameter_count = 0

    def setup(self) -> None:

        self.model = AutotuneModel(self.hidden_dim).to(self.device, dtype=torch.bfloat16).eval()
        self._payload_parameter_count = sum(p.numel() for p in self.model.parameters())
        self.inputs = torch.randn(self.batch, self.hidden_dim, device=self.device, dtype=torch.bfloat16)

        for _ in range(AUTOTUNING_SETUP_PREWARM_ITERS):
            with torch.inference_mode():
                _ = self.model(self.inputs)

    def benchmark_fn(self) -> None:
        if self.model is None or self.inputs is None:
            raise RuntimeError("Model/inputs not initialized")
        with self._nvtx_range("baseline_autotuning"):
            with torch.inference_mode():
                self.output = self.model(self.inputs)

    def capture_verification_payload(self) -> None:
        if self.inputs is None or self.output is None:
            raise RuntimeError("benchmark_fn() must produce the complete measured output")
        self._set_verification_payload(
            inputs={"input": self.inputs},
            output=self.output,
            batch_size=self.batch,
            parameter_count=self._payload_parameter_count,
            output_tolerance=(0.1, 1.0),
        )

    def teardown(self) -> None:
        self.model = None
        self.inputs = None
        self.output = None
        torch.cuda.empty_cache()

    def get_config(self) -> BenchmarkConfig:
        return BenchmarkConfig(
            iterations=20,
            warmup=5,
            use_subprocess=True,
        )

    def get_workload_metadata(self) -> Optional[WorkloadMetadata]:
        return self._workload


def get_benchmark() -> BaseBenchmark:
    return BaselineAutotuningBenchmark()
