from __future__ import annotations

import pytest
import torch

from ch13.baseline_fp4_perchannel import BaselineFP4PerTensorBenchmark
from ch13.baseline_fp8_perchannel import BaselineFP8PerChannelBenchmark
from ch13.baseline_precisionmixed import BaselinePrecisionMixedBenchmark
from ch13.baseline_quantization import BaselineQuantizationBenchmark
from ch13.baseline_torchao_quantization import BaselineTorchAOQuantizationBenchmark
from ch13.optimized_fp4_perchannel import OptimizedFP4PerChannelBenchmark
from ch13.optimized_fp8_perchannel import OptimizedFP8PerChannelBenchmark
from ch13.optimized_precisionmixed import OptimizedPrecisionMixedBenchmark
from ch13.optimized_quantization import OptimizedQuantizationBenchmark
from ch13.optimized_torchao_quantization import OptimizedTorchAOQuantizationBenchmark
from ch13.optimized_torchao_quantization_compiled import (
    OptimizedTorchAOQuantizationCompiledBenchmark,
)


@pytest.mark.parametrize(
    ("benchmark_types", "tolerance"),
    (
        (
            (BaselineQuantizationBenchmark, OptimizedQuantizationBenchmark),
            (1.0, 10.0),
        ),
        (
            (BaselineFP4PerTensorBenchmark, OptimizedFP4PerChannelBenchmark),
            (2.0, 20.0),
        ),
        (
            (BaselineFP8PerChannelBenchmark, OptimizedFP8PerChannelBenchmark),
            (0.5, 5.0),
        ),
        (
            (
                BaselineTorchAOQuantizationBenchmark,
                OptimizedTorchAOQuantizationBenchmark,
                OptimizedTorchAOQuantizationCompiledBenchmark,
            ),
            (1.0, 10.0),
        ),
        (
            (BaselinePrecisionMixedBenchmark, OptimizedPrecisionMixedBenchmark),
            (0.5, 5.0),
        ),
    ),
)
def test_zero_accepting_ch13_pairs_are_quarantined_pending_b200_calibration(
    benchmark_types: tuple[type, ...],
    tolerance: tuple[float, float],
) -> None:
    reference = torch.tensor([-2.0, -0.5, 0.25, 1.0, 2.0])
    zeros = torch.zeros_like(reference)

    assert torch.allclose(zeros, reference, rtol=tolerance[0], atol=tolerance[1])
    for benchmark_type in benchmark_types:
        reason = getattr(benchmark_type, "comparison_unavailable_reason", None)
        assert isinstance(reason, str)
        assert "B200 full-output calibration is required" in reason
        assert (
            "all-zero output" in reason
            or "zero and sign-flipped outputs" in reason
        )
