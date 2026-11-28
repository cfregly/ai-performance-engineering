"""Static regressions for measured native output liveness and record order."""

from __future__ import annotations

from pathlib import Path

import pytest


CODE_ROOT = Path(__file__).resolve().parents[1]


POISONED_OUTPUT_SOURCES = (
    "ch09/baseline_cublas_gemm_fp4_perchannel.cu",
    "ch09/optimized_cublas_gemm_fp4_perchannel.cu",
    "ch09/baseline_cublaslt_gemm_fp16.cu",
    "ch09/optimized_cublaslt_gemm_fp16.cu",
    "ch09/baseline_cublaslt_gemm_fp4.cu",
    "ch09/optimized_cublaslt_gemm_fp4.cu",
    "ch09/baseline_cublaslt_gemm_fp8.cu",
    "ch09/optimized_cublaslt_gemm_fp8.cu",
    "ch09/baseline_cute_dsl_nvfp4_gemm.cu",
    "ch09/optimized_cute_dsl_nvfp4_gemm.cu",
    "ch09/baseline_cutlass_gemm_fp16.cu",
    "ch09/optimized_cutlass_gemm_fp16.cu",
    "ch09/baseline_cutlass_gemm_fp4.cu",
    "ch09/optimized_cutlass_gemm_fp4.cu",
    "ch09/baseline_cutlass_gemm_fp4_all_concepts.cu",
    "ch09/optimized_cutlass_gemm_fp4_all_concepts.cu",
    "ch09/baseline_cutlass_gemm_fp4_perchannel.cu",
    "ch09/optimized_cutlass_gemm_fp4_perchannel.cu",
    "ch09/baseline_cutlass_gemm_fp8.cu",
    "ch09/optimized_cutlass_gemm_fp8.cu",
    "ch10/baseline_atomic_reduction.cu",
    "ch10/baseline_dsmem_reduction.cu",
    "ch10/optimized_dsmem_reduction.cu",
    "ch10/optimized_dsmem_reduction_cluster_atomic.cu",
    "ch10/optimized_dsmem_reduction_v3.cu",
    "ch10/optimized_dsmem_reduction_warp_specialized.cu",
    "ch10/baseline_flash_attn_tma_micro_pipeline.cu",
    "ch10/optimized_flash_attn_tma_micro_pipeline.cu",
    "ch10/baseline_warp_spec_pingpong.cu",
    "ch10/optimized_warp_spec_pingpong.cu",
    "ch10/baseline_warp_specialized_cluster_pipeline.cu",
    "ch10/optimized_warp_specialized_cluster_pipeline.cu",
    "ch10/baseline_warp_specialized_pipeline_enhanced.cu",
    "ch10/optimized_warp_specialized_pipeline_enhanced.cu",
    "ch10/optimized_cluster_group_no_dsmem.cu",
    "ch10/tma_2d_pipeline_blackwell.cu",
    "ch10/tma_multicast_baseline.cu",
    "ch10/tma_multicast_cluster.cu",
    "ch19/baseline_fp4_hardware_kernel.cu",
    "ch19/optimized_fp4_hardware_kernel.cu",
    "labs/nvfp4_gemm/baseline_nvfp4_gemm.cu",
    "labs/nvfp4_gemm/optimized_nvfp4_gemm.cu",
)


def _first_timing_start_after(source: str, offset: int) -> int:
    positions = []
    for marker in (
        "CUDA_CHECK(cudaEventRecord(start",
        "cudaEventRecord(start",
        "timer.start(",
        "timer.start();",
    ):
        position = source.find(marker, offset)
        if position >= 0:
            positions.append(position)
    assert positions, "source has no timer start after the output poison"
    return min(positions)


@pytest.mark.parametrize("relative_path", POISONED_OUTPUT_SOURCES)
def test_capture_output_is_poisoned_immediately_before_timing(
    relative_path: str,
) -> None:
    source = (CODE_ROOT / relative_path).read_text(encoding="utf-8")
    poison_pattern = (
        "0x3c" if relative_path.endswith("cublaslt_gemm_fp16.cu") else "0xff"
    )
    poison = source.rfind(poison_pattern)

    assert poison >= 0
    timing_start = _first_timing_start_after(source, poison)
    assert poison < timing_start


@pytest.mark.parametrize(
    "relative_path",
    (
        "ch09/baseline_cublaslt_gemm_fp16.cu",
        "ch09/optimized_cublaslt_gemm_fp16.cu",
    ),
)
def test_fp16_beta_zero_poison_is_finite(relative_path: str) -> None:
    source = (CODE_ROOT / relative_path).read_text(encoding="utf-8")

    assert "cudaMemset(d_C, 0x3c, size_C)" in source
    assert "cudaMemset(d_C, 0xff, size_C)" not in source


DEFERRED_MULTI_SHAPE_SOURCES = (
    "ch09/baseline_cute_dsl_nvfp4_gemm.cu",
    "ch09/optimized_cute_dsl_nvfp4_gemm.cu",
    "ch09/baseline_cutlass_gemm_fp4.cu",
    "ch09/optimized_cutlass_gemm_fp4.cu",
    "ch09/baseline_cutlass_gemm_fp4_all_concepts.cu",
    "ch09/optimized_cutlass_gemm_fp4_all_concepts.cu",
    "labs/nvfp4_gemm/baseline_nvfp4_gemm.cu",
    "labs/nvfp4_gemm/optimized_nvfp4_gemm.cu",
)


@pytest.mark.parametrize("relative_path", DEFERRED_MULTI_SHAPE_SOURCES)
def test_multi_shape_capture_records_follow_selected_time(
    relative_path: str,
) -> None:
    source = (CODE_ROOT / relative_path).read_text(encoding="utf-8")
    stored = source.index("aisp_capture::write_host_tensor_file")
    selected_time = source.rindex('std::cout << "TIME_MS: "')
    emitted = source.index("aisp_capture::emit_tensor_record")

    assert stored < selected_time < emitted
    assert source.count("aisp_capture::write_host_tensor_file") == 5
    assert source.count("aisp_capture::emit_tensor_record") == 5
    assert "aisp_capture::write_host_tensor(" not in source


def test_ozaki_capture_records_follow_selected_time() -> None:
    source = (
        CODE_ROOT / "labs" / "ozaki_scheme" / "ozaki_scheme_common.cuh"
    ).read_text(encoding="utf-8")

    stored = source.index("aisp_capture::write_host_tensor_file")
    selected_time = source.index('std::cout << "TIME_MS: "')
    emitted = source.index("aisp_capture::emit_tensor_record")
    call = source.index("emit_capture_records(options)")

    assert stored < selected_time < emitted < call
    assert source.count("aisp_capture::write_host_tensor_file") == 3
    assert source.count("aisp_capture::emit_tensor_record") == 3
    assert "aisp_capture::write_host_tensor(" not in source


@pytest.mark.parametrize(
    ("relative_path", "reset_marker", "launch_marker"),
    (
        (
            "ch10/baseline_cluster_group.cu",
            "cudaMemsetAsync(d_sum",
            "baseline_atomic_kernel<<<",
        ),
        (
            "ch10/baseline_cluster_group_no_dsmem.cu",
            "cudaMemsetAsync(d_sum",
            "baseline_no_dsmem_kernel<<<",
        ),
        (
            "ch10/optimized_cluster_group_single_cta.cu",
            "cudaMemsetAsync(d_sum",
            "optimized_single_cta_kernel<<<",
        ),
        (
            "ch10/optimized_atomic_reduction.cu",
            "cudaMemset(d_output",
            "single_pass_atomic_reduction<<<",
        ),
    ),
)
def test_timed_reset_precedes_each_accumulating_launch(
    relative_path: str, reset_marker: str, launch_marker: str
) -> None:
    source = (CODE_ROOT / relative_path).read_text(encoding="utf-8")
    timing_start = source.index("cudaEventRecord(start")
    timing_stop = source.index("cudaEventRecord(stop", timing_start)
    timed_region = source[timing_start:timing_stop]

    reset = timed_region.index(reset_marker)
    launch = timed_region.index(launch_marker)
    assert reset < launch


@pytest.mark.parametrize(
    "relative_path",
    (
        "ch10/baseline_cooperative_persistent.cu",
        "ch10/optimized_cooperative_persistent.cu",
    ),
)
def test_in_place_pipeline_captures_the_actual_timed_input(relative_path: str) -> None:
    source = (CODE_ROOT / relative_path).read_text(encoding="utf-8")
    warmup_complete = source.index("cudaDeviceSynchronize()")
    timed_input_copy = source.index("h_timed_input.data()", warmup_complete)
    timing_start = source.index("cudaEventRecord(start", timed_input_copy)
    input_record = source.index('"input", "timed_input"', timing_start)

    assert warmup_complete < timed_input_copy < timing_start < input_record


def test_device_capture_api_requires_completed_producing_streams() -> None:
    source = (
        CODE_ROOT / "core" / "common" / "headers" / "cuda_capture.cuh"
    ).read_text(encoding="utf-8")

    assert "Every stream that can write device_data must be complete" in source
    assert "cannot\n// infer dependencies from nonblocking streams" in source
    assert "cudaMemcpyDeviceToHost" in source


def test_cluster_pipeline_poison_precedes_timing_on_the_producing_stream() -> None:
    source = (
        CODE_ROOT / "ch10" / "baseline_warp_specialized_cluster_pipeline.cu"
    ).read_text(encoding="utf-8")

    poison = source.index("cudaMemsetAsync(d_C, 0xff, bytes, stream)")
    timing_start = source.index("cudaEventRecord(start, stream)")
    assert poison < timing_start
