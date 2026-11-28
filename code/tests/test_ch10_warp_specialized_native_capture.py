"""Measured workload contracts for Chapter 10 warp-specialized native pairs."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest
import torch

from core.harness.benchmark_harness import BaseBenchmark


_PAIR_EXPECTATIONS = (
    (
        "warp_specialized_pipeline",
        25_165_824,
        268_435_456,
        "FLOPs",
        16_777_216,
        8_388_608,
    ),
    (
        "warp_specialized_pipeline_enhanced",
        50_331_648,
        4_194_304,
        "output_elements",
        33_554_432,
        16_777_216,
    ),
    (
        "warp_specialized_cluster_pipeline",
        884_736,
        56_991_744,
        "FLOPs",
        589_824,
        294_912,
    ),
)


@pytest.mark.parametrize(
    (
        "stem",
        "reported_bytes",
        "reported_units",
        "unit_name",
        "input_bytes",
        "output_bytes",
    ),
    _PAIR_EXPECTATIONS,
)
def test_warp_specialized_pair_has_matched_work_and_complete_capture(
    stem: str,
    reported_bytes: int,
    reported_units: int,
    unit_name: str,
    input_bytes: int,
    output_bytes: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(BaseBenchmark, "_resolve_device", lambda self: torch.device("cpu"))
    pair = []
    for arm in ("baseline", "optimized"):
        module = importlib.import_module(f"ch10.{arm}_{stem}")
        benchmark = module.get_benchmark()
        metadata = benchmark.get_workload_metadata()
        assert metadata is not None
        assert metadata.bytes_per_iteration == pytest.approx(reported_bytes)
        assert metadata.custom_units_per_iteration == pytest.approx(reported_units)
        assert metadata.custom_unit_name == unit_name
        pair.append(benchmark)

    assert pair[0].get_input_signature() == pair[1].get_input_signature()
    assert pair[0].capture_spec is not None
    assert pair[0].capture_spec == pair[1].capture_spec
    assert [spec.name for spec in pair[0].capture_spec.inputs] == ["A", "B"]
    assert [spec.name for spec in pair[0].capture_spec.outputs] == ["C"]
    assert sum(spec.byte_count for spec in pair[0].capture_spec.inputs) == input_bytes
    assert sum(spec.byte_count for spec in pair[0].capture_spec.outputs) == output_bytes


@pytest.mark.parametrize(
    "source_name",
    [
        f"{arm}_{stem}.cu"
        for stem, *_ in _PAIR_EXPECTATIONS
        for arm in ("baseline", "optimized")
    ],
)
def test_warp_specialized_capture_is_after_cuda_event_timing(source_name: str) -> None:
    source = (Path(__file__).parents[1] / "ch10" / source_name).read_text()
    assert "cuda_capture.cuh" in source
    timing_end = source.index("cudaEventSynchronize(stop)")
    capture_start = source.index("aisp_capture::write_host_tensor")
    assert capture_start > timing_end
