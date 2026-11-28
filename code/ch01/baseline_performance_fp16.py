"""Compute-heavy FP32 baseline for the Chapter 1 precision comparison."""

from __future__ import annotations

from dataclasses import replace

from ch01.baseline_performance import BaselinePerformanceBenchmark
from ch01.performance_fp16_common import (
    CUDA_FP16_ACCURACY_HOLD,
    CUDA_FP16_REQUIRED,
    PERFORMANCE_FP16_WORKLOAD,
)
from core.harness.benchmark_harness import BaseBenchmark, BenchmarkConfig


class BaselinePerformanceFP16Benchmark(BaselinePerformanceBenchmark):
    """Use the shared training loop at the precision-only workload shape."""

    _manage_tf32_state = False
    _training_nvtx_label = "baseline_performance_fp16"

    def __init__(self):
        super().__init__()
        self.batch_size = PERFORMANCE_FP16_WORKLOAD.batch_size
        self.num_microbatches = PERFORMANCE_FP16_WORKLOAD.num_microbatches
        self.hidden_dim = PERFORMANCE_FP16_WORKLOAD.hidden_dim
        self.register_workload_metadata(
            samples_per_iteration=PERFORMANCE_FP16_WORKLOAD.samples_per_iteration,
        )

    def get_config(self) -> BenchmarkConfig:
        return replace(super().get_config(), backend_policy="fp32_strict")

    @property
    def comparison_unavailable_reason(self) -> str:
        if self.device.type == "cuda":
            return CUDA_FP16_ACCURACY_HOLD
        return CUDA_FP16_REQUIRED


def get_benchmark() -> BaseBenchmark:
    return BaselinePerformanceFP16Benchmark()
