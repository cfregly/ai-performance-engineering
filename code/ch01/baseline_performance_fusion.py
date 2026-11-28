"""FP32 training baseline for the fusion-only comparison."""

from ch01.baseline_performance import BaselinePerformanceBenchmark


def get_benchmark() -> BaselinePerformanceBenchmark:
    return BaselinePerformanceBenchmark()
