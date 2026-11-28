"""FP32 training baseline for the fusion-only comparison."""

from ch01.baseline_performance import BaselinePerformanceBenchmark


class BaselinePerformanceFusionBenchmark(BaselinePerformanceBenchmark):
    signature_equivalence_group = None
    signature_equivalence_ignore_fields = None
    _training_nvtx_label = "baseline_performance_fusion"


def get_benchmark() -> BaselinePerformanceFusionBenchmark:
    return BaselinePerformanceFusionBenchmark()
