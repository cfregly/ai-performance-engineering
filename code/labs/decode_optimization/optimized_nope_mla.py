"""Optimized NoPE MLA decode: absorb W_uk into query and attend over compressed latent KV."""

from __future__ import annotations

from core.benchmark.wrapper_utils import attach_benchmark_metadata
from core.harness.benchmark_harness import BaseBenchmark
from labs.decode_optimization.frontier_decode_benchmarks import NopeMlaDecodeBenchmark


def get_benchmark() -> BaseBenchmark:
    return attach_benchmark_metadata(NopeMlaDecodeBenchmark(absorbed=True), __file__)
