"""Optimized 2-GPU NVLink MoE EP step: DualPipeV-style dual-stream comm/compute overlap."""

from __future__ import annotations

from core.benchmark.wrapper_utils import attach_benchmark_metadata
from core.harness.benchmark_harness import BaseBenchmark
from labs.moe_cuda.moe_ep_overlap_common import MoeEpOverlapMultiGpuBenchmark


def get_benchmark() -> BaseBenchmark:
    return attach_benchmark_metadata(MoeEpOverlapMultiGpuBenchmark(overlap=True), __file__)
