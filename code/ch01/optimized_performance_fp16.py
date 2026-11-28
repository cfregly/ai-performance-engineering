"""FP16 training arm for the Chapter 1 precision-only benchmark."""

from __future__ import annotations

import torch

from ch01.baseline_performance_fp16 import BaselinePerformanceFP16Benchmark
from core.harness.benchmark_harness import BaseBenchmark


class OptimizedPerformanceFP16Benchmark(BaselinePerformanceFP16Benchmark):
    """Run the same optimizer schedule with preconverted FP16 operands on CUDA."""

    _training_nvtx_label = "optimized_performance_fp16"

    def _training_dtype(self) -> torch.dtype:
        return torch.float16 if self.device.type == "cuda" else torch.float32


def get_benchmark() -> BaseBenchmark:
    return OptimizedPerformanceFP16Benchmark()
