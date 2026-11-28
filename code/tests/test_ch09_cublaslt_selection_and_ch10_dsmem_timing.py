from pathlib import Path

import pytest

from ch10.baseline_dsmem_reduction import BaselineDSMEMReductionBenchmark
from ch10.optimized_dsmem_reduction import OptimizedDSMEMReductionBenchmark
from core.benchmark.timing_parser import parse_kernel_time_ms


CODE_ROOT = Path(__file__).resolve().parents[1]
CH10_ROOT = CODE_ROOT / "ch10"


@pytest.mark.parametrize(
    "source_name",
    (
        "ch09/optimized_cublaslt_gemm.cu",
        "ch09/optimized_cublaslt_gemm_fp16.cu",
        "ch09/optimized_cublaslt_gemm_fp8.cu",
        "ch09/optimized_cublaslt_gemm_fp4.cu",
        "ch09/optimized_cublas_gemm_fp4_perchannel.cu",
        "ch19/optimized_fp4_hardware_kernel.cu",
    ),
)
def test_cublaslt_precision_benchmarks_use_a_stable_selection_policy(
    source_name: str,
) -> None:
    source = (CODE_ROOT / source_name).read_text(encoding="utf-8")

    assert "constexpr int kRequestedAlgos = 1;" in source
    assert "using heuristic rank #0" in source
    assert "[0].algo" in source
    assert "SKIPPED:" in source
    assert "return 3;" in source
    assert "bestIdx" not in source
    assert "bestMs" not in source
    assert "auto-tuned" not in source


def test_cublaslt_fp16_never_falls_back_to_a_different_library_path() -> None:
    source = (CODE_ROOT / "ch09/optimized_cublaslt_gemm_fp16.cu").read_text(
        encoding="utf-8"
    )

    assert "cublasGemmStridedBatchedEx" not in source
    assert "use_cublas_fallback" not in source
    assert "blasHandle" not in source
    assert "compute_math:cublas_strided_batched" not in source


@pytest.mark.parametrize(
    ("benchmark_cls", "marker", "expected_ms"),
    (
        (
            BaselineDSMEMReductionBenchmark,
            "AISP_DSMEM_BASELINE_TIME_MS",
            0.035123456,
        ),
        (
            OptimizedDSMEMReductionBenchmark,
            "AISP_DSMEM_OPTIMIZED_TIME_MS",
            0.021987654,
        ),
    ),
)
def test_dsmem_wrappers_parse_only_their_anchored_high_precision_marker(
    benchmark_cls: type,
    marker: str,
    expected_ms: float,
) -> None:
    benchmark = benchmark_cls()
    stdout = (
        "Standard Two-Pass Reduction:\n"
        "  Time: 987.654321000 ms\n"
        f"{marker}: {expected_ms:.9f}\n"
        "Unrelated cleanup duration: 123.000000000 ms\n"
    )

    assert benchmark.time_regex is not None
    assert parse_kernel_time_ms(stdout, benchmark.time_regex) == expected_ms


@pytest.mark.parametrize(
    ("source_name", "marker"),
    (
        ("baseline_dsmem_reduction.cu", "AISP_DSMEM_BASELINE_TIME_MS"),
        ("optimized_dsmem_reduction.cu", "AISP_DSMEM_OPTIMIZED_TIME_MS"),
    ),
)
def test_dsmem_sources_emit_target_specific_timing_before_capture(
    source_name: str,
    marker: str,
) -> None:
    source = (CH10_ROOT / source_name).read_text(encoding="utf-8")
    marker_position = source.index(f'printf("{marker}: %.9f')
    capture_position = source.index("aisp_capture::write_host_tensor", marker_position)

    assert marker_position < capture_position
    assert 'printf("  Time: %.3f ms' not in source
