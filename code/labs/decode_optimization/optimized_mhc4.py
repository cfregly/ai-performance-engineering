"""Optimized mHC-4 hyper-connections: fused Triton 20-iter Sinkhorn-Knopp and single-pass stream mix."""

from __future__ import annotations

from core.benchmark.wrapper_utils import attach_benchmark_metadata
from core.harness.benchmark_harness import BaseBenchmark
from labs.decode_optimization.frontier_decode_benchmarks import Mhc4SinkhornBenchmark


def get_benchmark() -> BaseBenchmark:
    return attach_benchmark_metadata(Mhc4SinkhornBenchmark(fused=True), __file__)
