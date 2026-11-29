"""Record the selected Python workload's size before any setup or timing."""

from __future__ import annotations

import pytest
import torch

from core.harness import run_benchmarks
from core.harness.benchmark_harness import BaseBenchmark, BenchmarkConfig


@pytest.mark.parametrize(
    ("config_fields", "visible", "device_type", "single_device", "requested"),
    [
        ({"required_world_size": 2}, 4, "cuda", False, 2),
        ({"minimum_visible_gpus": 2}, 4, "cuda", False, 4),
        ({"multi_gpu_required": True}, 0, "cuda", False, 2),
        ({"minimum_visible_gpus": 1, "single_gpu": True}, 4, "cuda", True, 1),
        ({}, 4, "cuda", True, 1),
        ({}, 0, "cpu", True, None),
    ],
    ids=["exact", "scalable", "missing-devices", "masked", "single", "cpu"],
)
def test_python_attempt_size_follows_the_launch_contract(
    monkeypatch, config_fields, visible, device_type, single_device, requested,
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: bool(visible))
    monkeypatch.setattr(torch.cuda, "device_count", lambda: visible)
    monkeypatch.setattr(run_benchmarks, "_observed_cuda_model", lambda _: "NVIDIA B200")
    config = BenchmarkConfig(**config_fields)
    benchmark = BaseBenchmark()
    device = torch.device("cuda:0" if device_type == "cuda" else "cpu")
    result = {}

    run_benchmarks._record_baseline_device(result, benchmark, device, config, single_device=single_device)
    assert result.get("python_attempt") == (
        None if requested is None else {"requested_device_count": requested}
    )
    if device_type == "cuda" and not single_device:
        assert result["hardware_key"] is None
