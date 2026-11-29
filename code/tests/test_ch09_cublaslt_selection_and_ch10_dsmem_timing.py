import shutil
import subprocess
from pathlib import Path

import pytest

from ch10.baseline_atomic_reduction import BaselineAtomicReductionBenchmark
from ch10.baseline_dsmem_reduction import BaselineDSMEMReductionBenchmark
from ch10.baseline_pipeline_3stage import BaselinePipeline3StageBenchmark
from ch10.optimized_atomic_reduction import OptimizedAtomicReductionBenchmark
from ch10.optimized_dsmem_reduction import OptimizedDSMEMReductionBenchmark
from ch10.optimized_dsmem_reduction_cluster_atomic import (
    OptimizedDSMEMClusterAtomicBenchmark,
)
from ch10.optimized_dsmem_reduction_v3 import OptimizedDSMEMReductionV3Benchmark
from ch10.optimized_dsmem_reduction_warp_specialized import (
    OptimizedDSMEMWarpSpecializedBenchmark,
)
from ch10.optimized_pipeline_3stage import OptimizedPipeline3StageBenchmark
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
    assert source.index("aisp::check_rank_zero_heuristic(") < source.index("[0].algo")
    assert "bestIdx" not in source
    assert "bestMs" not in source
    assert "auto-tuned" not in source


def test_ch19_native_nvfp4_rejects_older_devices_before_allocating() -> None:
    source = (CODE_ROOT / "ch19/optimized_fp4_hardware_kernel.cu").read_text(encoding="utf-8")
    capability_check = source.index("if (prop.major < 10)")
    end = source.index("std::cout", capability_check)
    assert source.index("cudaGetDeviceProperties(&prop, 0)") < capability_check
    assert 'SKIPPED: native NVFP4 requires Blackwell (SM 10.0+).' in source[capability_check:end]
    assert "return 3;" in source[capability_check:end]
    assert end < source.index("cudaMalloc", end)


def test_cublaslt_heuristic_distinguishes_unavailable_results_from_errors(tmp_path):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler required for the heuristic guard control")
    (tmp_path / "cublasLt.h").write_text(
        "enum cublasStatus_t { CUBLAS_STATUS_SUCCESS, CUBLAS_STATUS_NOT_SUPPORTED, CUBLAS_STATUS_INTERNAL_ERROR };\n"
        "struct cublasLtMatmulHeuristicResult_t { cublasStatus_t state; };\n",
        encoding="utf-8",
    )
    probe = tmp_path / "probe.cpp"
    probe.write_text(
        """
        #include "cublaslt_heuristic.cuh"
        #include <cassert>
        int main() {
            using aisp::check_rank_zero_heuristic;
            using aisp::datacenter_blackwell_requires_cublaslt_algorithm;
            static_assert(datacenter_blackwell_requires_cublaslt_algorithm(10));
            static_assert(!datacenter_blackwell_requires_cublaslt_algorithm(12));
            static_assert(!datacenter_blackwell_requires_cublaslt_algorithm(9));
            const auto ok = CUBLAS_STATUS_SUCCESS;
            const auto unavailable = CUBLAS_STATUS_NOT_SUPPORTED;
            const auto fault = CUBLAS_STATUS_INTERNAL_ERROR;
            assert(check_rank_zero_heuristic(ok, 1, {ok}, "FP4", true) == 0);
            assert(check_rank_zero_heuristic(ok, 0, {fault}, "FP4", false) == 3);
            assert(check_rank_zero_heuristic(unavailable, 0, {ok}, "FP4", false) == 3);
            assert(check_rank_zero_heuristic(ok, 1, {unavailable}, "FP4", false) == 3);
            assert(check_rank_zero_heuristic(ok, 0, {fault}, "FP4", true) == 1);
            assert(check_rank_zero_heuristic(unavailable, 0, {ok}, "FP4", true) == 1);
            assert(check_rank_zero_heuristic(ok, 1, {unavailable}, "FP4", true) == 1);
            assert(check_rank_zero_heuristic(ok, 1, {fault}, "FP4", true) == 1);
            assert(check_rank_zero_heuristic(fault, 0, {ok}, "FP4", false) == 1);
        }
        """,
        encoding="utf-8",
    )
    executable = tmp_path / "probe"
    subprocess.run(
        [compiler, "-std=c++17", "-I", str(tmp_path), "-I", str(CODE_ROOT / "core/common/headers"),
         str(probe), "-o", str(executable)],
        check=True,
    )
    result = subprocess.run([str(executable)], check=True, capture_output=True, text=True)
    assert result.stderr.count("SKIPPED:") == 3
    assert "algorithm failed validation" in result.stderr
    assert "heuristic query failed" in result.stderr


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
        (
            OptimizedDSMEMClusterAtomicBenchmark,
            "AISP_DSMEM_CLUSTER_ATOMIC_TIME_MS",
            0.019876543,
        ),
        (
            OptimizedDSMEMReductionV3Benchmark,
            "AISP_DSMEM_V3_TIME_MS",
            0.018765432,
        ),
        (
            OptimizedDSMEMWarpSpecializedBenchmark,
            "AISP_DSMEM_WARP_SPECIALIZED_TIME_MS",
            0.017654321,
        ),
        (
            BaselineAtomicReductionBenchmark,
            "AISP_ATOMIC_REDUCTION_BASELINE_TIME_MS",
            0.016543210,
        ),
        (
            OptimizedAtomicReductionBenchmark,
            "AISP_ATOMIC_REDUCTION_OPTIMIZED_TIME_MS",
            0.015432109,
        ),
        (
            BaselinePipeline3StageBenchmark,
            "AISP_PIPELINE_3STAGE_BASELINE_TIME_MS",
            0.014321098,
        ),
        (
            OptimizedPipeline3StageBenchmark,
            "AISP_PIPELINE_3STAGE_OPTIMIZED_TIME_MS",
            0.013210987,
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
        (
            "optimized_dsmem_reduction_cluster_atomic.cu",
            "AISP_DSMEM_CLUSTER_ATOMIC_TIME_MS",
        ),
        ("optimized_dsmem_reduction_v3.cu", "AISP_DSMEM_V3_TIME_MS"),
        (
            "optimized_dsmem_reduction_warp_specialized.cu",
            "AISP_DSMEM_WARP_SPECIALIZED_TIME_MS",
        ),
        (
            "baseline_atomic_reduction.cu",
            "AISP_ATOMIC_REDUCTION_BASELINE_TIME_MS",
        ),
        (
            "optimized_atomic_reduction.cu",
            "AISP_ATOMIC_REDUCTION_OPTIMIZED_TIME_MS",
        ),
        (
            "baseline_pipeline_3stage.cu",
            "AISP_PIPELINE_3STAGE_BASELINE_TIME_MS",
        ),
        (
            "optimized_pipeline_3stage.cu",
            "AISP_PIPELINE_3STAGE_OPTIMIZED_TIME_MS",
        ),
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
    if marker in {
        "AISP_DSMEM_BASELINE_TIME_MS",
        "AISP_DSMEM_OPTIMIZED_TIME_MS",
    }:
        assert 'printf("  Time: %.3f ms' not in source
