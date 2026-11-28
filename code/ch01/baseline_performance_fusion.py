"""FP32 training baseline for the fusion-only comparison."""

from ch01.baseline_performance import BaselinePerformanceBenchmark


class BaselinePerformanceFusionBenchmark(BaselinePerformanceBenchmark):
    comparison_unavailable_reason = None
    signature_equivalence_group = None
    signature_equivalence_ignore_fields = None
    _training_nvtx_label = "baseline_performance_fusion"
    _capture_learning_rate_normalized_parameter_deltas = True


def get_benchmark() -> BaselinePerformanceFusionBenchmark:
    return BaselinePerformanceFusionBenchmark()
