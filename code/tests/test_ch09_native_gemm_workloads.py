"""Matched workload contracts for Chapter 9 native GEMM pairs."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest
import torch

from ch09.native_gemm_workload import gemm_flops, register_reported_gemm_workload
from core.harness.benchmark_harness import BaseBenchmark


_LEADERBOARD_SHAPES = (
    (128, 7168, 16384),
    (128, 4096, 7168),
    (128, 7168, 2048),
)

_PAIR_WORKLOADS = (
    ("cublas_gemm_fp4_perchannel", ((4096, 4096, 4096),), 0),
    ("cublaslt_gemm_fp16", ((2048, 2048, 2048),), 0),
    ("cublaslt_gemm_fp4", ((4096, 4096, 4096),), 0),
    ("cublaslt_gemm_fp8", ((4096, 4096, 4096),), 0),
    ("cute_dsl_nvfp4_gemm", _LEADERBOARD_SHAPES, 0),
    ("cutlass_gemm_fp16", ((2048, 2048, 2048),), 0),
    ("cutlass_gemm_fp4", _LEADERBOARD_SHAPES, 0),
    ("cutlass_gemm_fp4_all_concepts", _LEADERBOARD_SHAPES, 0),
    ("cutlass_gemm_fp4_perchannel", ((4096, 4096, 4096),), 1),
    ("cutlass_gemm_fp8", ((4096, 4096, 4096),), 0),
    ("micro_tiling_matmul", ((2048, 2048, 2048),), 0),
)

_CAPTURE_BYTES = {
    "cublas_gemm_fp4_perchannel": (136_331_264, 33_554_432),
    "cublaslt_gemm_fp16": (1_073_741_824, 536_870_912),
    "cublaslt_gemm_fp4": (1_090_519_040, 268_435_456),
    "cublaslt_gemm_fp8": (268_435_456, 268_435_456),
    "cute_dsl_nvfp4_gemm": (92_676_096, 4_718_592),
    "cutlass_gemm_fp16": (16_777_216, 8_388_608),
    "cutlass_gemm_fp4": (92_676_096, 4_718_592),
    "cutlass_gemm_fp4_all_concepts": (92_676_096, 4_718_592),
    "cutlass_gemm_fp4_perchannel": (18_890_752, 33_554_432),
    "cutlass_gemm_fp8": (33_554_432, 33_554_432),
    "micro_tiling_matmul": (33_554_432, 16_777_216),
}


class _MetadataProbe(BaseBenchmark):
    allow_cpu = True

    def benchmark_fn(self) -> None:
        return None


def _expected_reported_operations(
    shapes: tuple[tuple[int, int, int], ...],
    post_ops_per_output: int,
) -> float:
    probe = _MetadataProbe()
    return register_reported_gemm_workload(
        probe,
        shapes=shapes,
        post_ops_per_output=post_ops_per_output,
    )


@pytest.mark.parametrize(("stem", "shapes", "post_ops_per_output"), _PAIR_WORKLOADS)
def test_native_pair_signatures_and_reported_operations_match(
    stem: str,
    shapes: tuple[tuple[int, int, int], ...],
    post_ops_per_output: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(BaseBenchmark, "_resolve_device", lambda self: torch.device("cpu"))
    pair = []
    for arm in ("baseline", "optimized"):
        module = importlib.import_module(f"ch09.{arm}_{stem}")
        benchmark = module.get_benchmark()
        metadata = benchmark.get_workload_metadata()
        assert metadata is not None
        assert metadata.custom_unit_name == "FLOPs"
        assert metadata.custom_units_per_iteration == pytest.approx(
            _expected_reported_operations(shapes, post_ops_per_output)
        )
        pair.append(benchmark)

    assert pair[0].get_input_signature() == pair[1].get_input_signature()
    assert pair[0].capture_spec is not None
    assert pair[0].capture_spec == pair[1].capture_spec
    expected_input_bytes, expected_output_bytes = _CAPTURE_BYTES[stem]
    assert sum(spec.byte_count for spec in pair[0].capture_spec.inputs) == expected_input_bytes
    assert sum(spec.byte_count for spec in pair[0].capture_spec.outputs) == expected_output_bytes


def test_leaderboard_signature_names_every_timed_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(BaseBenchmark, "_resolve_device", lambda self: torch.device("cpu"))
    module = importlib.import_module("ch09.baseline_cutlass_gemm_fp4")
    benchmark = module.get_benchmark()

    assert benchmark._workload_params["shape_count"] == 3
    for index, (m, n, k) in enumerate(_LEADERBOARD_SHAPES):
        assert benchmark._workload_params[f"shape_{index}_M"] == m
        assert benchmark._workload_params[f"shape_{index}_N"] == n
        assert benchmark._workload_params[f"shape_{index}_K"] == k


def test_single_gemm_counter_uses_one_reported_gemm_not_internal_repetitions() -> None:
    assert gemm_flops((2048, 2048, 2048)) == 17_179_869_184
    assert gemm_flops((4096, 4096, 4096)) == 137_438_953_472
    assert gemm_flops((4096, 4096, 4096), post_ops_per_output=1) == 137_455_730_688


def test_cublaslt_fp4_pair_uses_matched_kmajor_b_and_canonical_output() -> None:
    chapter_dir = Path(__file__).parents[1] / "ch09"
    baseline = (chapter_dir / "baseline_cublaslt_gemm_fp4.cu").read_text()
    optimized = (chapter_dir / "optimized_cublaslt_gemm_fp4.cu").read_text()

    assert "col * (K / 2) + k_row / 2" in baseline
    assert "quantize_to_fp4(h_B_kmajor" in baseline
    assert "h_C_row_major" in optimized
    assert "batch_offset + row + static_cast<size_t>(col) * M" in optimized
    assert optimized.index("h_C_row_major") > optimized.index(
        "cudaEventSynchronize(stop)"
    )


@pytest.mark.parametrize(
    ("module_name", "expected_shapes"),
    (
        (
            "ch09.baseline_cublaslt_gemm_fp4",
            ((8, 4096, 256), (8, 4096, 256)),
        ),
        (
            "ch09.baseline_cublas_gemm_fp4_perchannel",
            ((4096, 256), (4096, 256)),
        ),
    ),
)
def test_dense_fp4_capture_orders_real_block_scales_after_operands(
    module_name: str,
    expected_shapes: tuple[tuple[int, ...], tuple[int, ...]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(BaseBenchmark, "_resolve_device", lambda self: torch.device("cpu"))
    benchmark = importlib.import_module(module_name).get_benchmark()
    assert benchmark.capture_spec is not None

    inputs = benchmark.capture_spec.inputs
    assert tuple(spec.name for spec in inputs[:4]) == (
        "A",
        "B",
        "A_scale",
        "B_scale",
    )
    assert inputs[2].shape == expected_shapes[0]
    assert inputs[3].shape == expected_shapes[1]
    assert inputs[2].dtype == inputs[3].dtype == "uint8"


def test_dense_fp4_sources_canonicalize_physical_scale_layout_after_timing() -> None:
    chapter_dir = Path(__file__).parents[1] / "ch09"
    optimized_cublaslt = (chapter_dir / "optimized_cublaslt_gemm_fp4.cu").read_text()
    for arm in ("baseline", "optimized"):
        perchannel = (
            chapter_dir / f"{arm}_cublas_gemm_fp4_perchannel.cu"
        ).read_text()
        assert "h_A_scales_canonical" in perchannel
        assert "h_B_scales_canonical" in perchannel
        assert "nvfp4_vec16_scale_offset" in perchannel
        assert perchannel.index("h_A_scales_canonical") > perchannel.index(
            "cudaEventSynchronize(stop)"
        )

    assert "h_A_scales_canonical" in optimized_cublaslt
    assert "h_B_scales_canonical" in optimized_cublaslt
    assert optimized_cublaslt.index("h_A_scales_canonical") > optimized_cublaslt.index(
        "cudaEventSynchronize(stop)"
    )
