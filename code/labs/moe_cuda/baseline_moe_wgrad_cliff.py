"""Baseline routed MoE wgrad: two M=1024 FP32 beta=1 passes (CP8 HBM-bound cliff)."""

from __future__ import annotations

from core.benchmark.wrapper_utils import attach_benchmark_metadata
from core.harness.benchmark_harness import BaseBenchmark
from labs.moe_cuda.moe_wgrad_cliff_common import MoeWgradCliffBenchmark


def get_benchmark() -> BaseBenchmark:
    return attach_benchmark_metadata(MoeWgradCliffBenchmark(num_micro_passes=2), __file__)
