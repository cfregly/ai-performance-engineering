"""Full-input capture contract for the NVFP4 GEMM lab."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest
import torch

from ch09.native_gemm_workload import register_reported_gemm_workload
from core.harness.benchmark_harness import BaseBenchmark


_SHAPES = (
    (128, 7168, 16384),
    (128, 4096, 7168),
    (128, 7168, 2048),
)


class _MetadataProbe(BaseBenchmark):
    allow_cpu = True

    def benchmark_fn(self) -> None:
        return None


def _expected_reported_flops() -> float:
    probe = _MetadataProbe()
    return register_reported_gemm_workload(probe, shapes=_SHAPES)


def test_nvfp4_lab_pair_captures_data_scales_and_outputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(BaseBenchmark, "_resolve_device", lambda self: torch.device("cpu"))
    pair = []
    for arm in ("baseline", "optimized"):
        module = importlib.import_module(f"labs.nvfp4_gemm.{arm}_nvfp4_gemm")
        benchmark = module.get_benchmark()
        metadata = benchmark.get_workload_metadata()
        assert metadata is not None
        assert metadata.custom_unit_name == "FLOPs"
        assert metadata.custom_units_per_iteration == pytest.approx(
            _expected_reported_flops()
        )
        pair.append(benchmark)

    assert pair[0].get_input_signature() == pair[1].get_input_signature()
    assert pair[0].capture_spec is not None
    assert pair[0].capture_spec == pair[1].capture_spec
    assert [spec.name for spec in pair[0].capture_spec.inputs] == [
        "A0",
        "B0",
        "SFA0",
        "SFB0",
        "A1",
        "B1",
        "SFA1",
        "SFB1",
        "A2",
        "B2",
        "SFA2",
        "SFB2",
    ]
    assert [spec.name for spec in pair[0].capture_spec.outputs] == ["C0", "C1", "C2"]
    assert sum(spec.byte_count for spec in pair[0].capture_spec.inputs) == 92_676_096
    assert sum(spec.byte_count for spec in pair[0].capture_spec.outputs) == 4_718_592
    scales = {
        spec.name: spec.shape for spec in pair[0].capture_spec.inputs if "SF" in spec.name
    }
    assert scales == {
        "SFA0": (131_072,),
        "SFB0": (7_340_032,),
        "SFA1": (57_344,),
        "SFB1": (1_835_008,),
        "SFA2": (16_384,),
        "SFB2": (917_504,),
    }


@pytest.mark.parametrize("arm", ("baseline", "optimized"))
def test_nvfp4_lab_emits_actual_scale_storage_after_timing(arm: str) -> None:
    source = (
        Path(__file__).parents[1]
        / "labs"
        / "nvfp4_gemm"
        / f"{arm}_nvfp4_gemm.cu"
    ).read_text()
    assert "block_SFA.host_data()" in source
    assert "block_SFB.host_data()" in source
    assert source.index("aisp_capture::write_host_tensor_file") > source.index(
        "const float avg_ms"
    )
