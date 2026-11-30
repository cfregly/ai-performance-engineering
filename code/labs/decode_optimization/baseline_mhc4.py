"""Baseline mHC-4 hyper-connections: eager PyTorch 20-iter Sinkhorn-Knopp and stream mix."""

from __future__ import annotations

from core.benchmark.wrapper_utils import attach_benchmark_metadata
from core.harness.benchmark_harness import BaseBenchmark
from labs.decode_optimization.frontier_decode_benchmarks import Mhc4SinkhornBenchmark


def get_benchmark() -> BaseBenchmark:
    return attach_benchmark_metadata(Mhc4SinkhornBenchmark(fused=False), __file__)
