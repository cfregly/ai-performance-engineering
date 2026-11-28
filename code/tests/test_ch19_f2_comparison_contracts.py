from __future__ import annotations

import ast
from pathlib import Path

import pytest

from ch19.baseline_fp4_weight_quantization import (
    BaselineFP4WeightQuantizationBenchmark,
)
from ch19.baseline_mxfp8_moe import BaselineMXFP8MoEBenchmark
from ch19.baseline_nvfp4_training import BaselineNVFP4TrainingBenchmark
from ch19.optimized_fp4_weight_quantization import (
    OptimizedFP4WeightQuantizationBenchmark,
)
from ch19.optimized_mxfp8_moe import OptimizedMXFP8MoEBenchmark
from ch19.optimized_nvfp4_training import OptimizedNVFP4TrainingBenchmark


CH19_ROOT = Path(__file__).resolve().parents[1] / "ch19"


PAIR_CONTRACTS = (
    (
        BaselineMXFP8MoEBenchmark,
        OptimizedMXFP8MoEBenchmark,
        "across seeds",
    ),
    (
        BaselineNVFP4TrainingBenchmark,
        OptimizedNVFP4TrainingBenchmark,
        "optimizer state",
    ),
    (
        BaselineFP4WeightQuantizationBenchmark,
        OptimizedFP4WeightQuantizationBenchmark,
        "source weights and quantization scales",
    ),
)


@pytest.mark.parametrize(
    ("baseline_type", "optimized_type", "missing_evidence"),
    PAIR_CONTRACTS,
)
def test_ch19_f2_pairs_are_unavailable_until_their_oracle_is_calibrated(
    baseline_type: type,
    optimized_type: type,
    missing_evidence: str,
) -> None:
    baseline_reason = baseline_type.comparison_unavailable_reason
    optimized_reason = optimized_type.comparison_unavailable_reason

    assert baseline_reason == optimized_reason
    assert "Matched B200" in baseline_reason
    assert missing_evidence in baseline_reason
    assert "all-zero output" in baseline_reason


def _declared_output_tolerances(source_name: str) -> list[tuple[float, float]]:
    tree = ast.parse((CH19_ROOT / source_name).read_text(encoding="utf-8"))
    tolerances: list[tuple[float, float]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr != "_set_verification_payload":
            continue
        for keyword in node.keywords:
            if keyword.arg != "output_tolerance":
                continue
            value = ast.literal_eval(keyword.value)
            tolerances.append((float(value[0]), float(value[1])))
    return tolerances


@pytest.mark.parametrize(
    ("source_name", "unsafe_tolerance"),
    (
        ("baseline_mxfp8_moe.py", (0.5, 20.0)),
        ("optimized_mxfp8_moe.py", (0.5, 20.0)),
        ("baseline_nvfp4_training.py", (0.5, 5.0)),
        ("optimized_nvfp4_training.py", (0.5, 5.0)),
        ("baseline_fp4_weight_quantization.py", (0.5, 5.0)),
        ("optimized_fp4_weight_quantization.py", (0.5, 5.0)),
    ),
)
def test_ch19_f2_unavailable_status_covers_every_unsafe_tolerance_site(
    source_name: str,
    unsafe_tolerance: tuple[float, float],
) -> None:
    assert _declared_output_tolerances(source_name) == [unsafe_tolerance]


@pytest.mark.parametrize("rtol,atol", ((0.5, 20.0), (0.5, 5.0)))
def test_ch19_f2_former_tolerances_can_accept_zero_for_nonzero_reference(
    rtol: float,
    atol: float,
) -> None:
    reference = 1.0
    zero_candidate_error = abs(reference)

    assert zero_candidate_error <= atol + rtol * abs(reference)
