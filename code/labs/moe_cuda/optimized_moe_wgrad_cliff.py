"""Optimized routed MoE wgrad: single M=2048 FP32 beta=1 pass (CP4 compute-bound)."""

from __future__ import annotations

from core.benchmark.wrapper_utils import attach_benchmark_metadata
from core.harness.benchmark_harness import BaseBenchmark
from labs.moe_cuda.moe_wgrad_cliff_common import MoeWgradCliffBenchmark


def get_benchmark() -> BaseBenchmark:
    return attach_benchmark_metadata(MoeWgradCliffBenchmark(num_micro_passes=1), __file__)
