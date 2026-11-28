"""Measured transfer device identity and result attribution on the CPU."""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest
import torch

from ch04.transfer_verification import CompleteTransferVerificationMixin
from core.analysis.performance_analyzer import load_benchmark_data
from core.harness.run_benchmarks import _append_benchmark_result
from tests.comparison_fixtures import comparison_receipts, comparison_summary


GPU_0 = "GPU-00000000-0000-0000-0000-000000000010"
GPU_1 = "GPU-00000000-0000-0000-0000-000000000020"
GPU_2 = "GPU-00000000-0000-0000-0000-000000000030"
MEASURED = [
    {"ordinal": 0, "uuid": GPU_0, "model": "NVIDIA B200"},
    {"ordinal": 1, "uuid": GPU_1, "model": "NVIDIA B200"},
]


def test_verified_capture_keeps_worker_identity_metadata_after_tensor_cleanup():
    class StoryMetadata:
        def get_story_metadata(self):
            return {"pair_role": "comparison"}

    class Capture(CompleteTransferVerificationMixin, StoryMetadata):
        multi_gpu_required = True

    verified = Capture()
    source = torch.tensor([1.0, 2.0, 3.0])
    destination = source.clone()

    verified._capture_complete_transfers([(source, destination)])
    verified._clear_complete_transfer_capture()

    assert verified.get_story_metadata() == {"pair_role": "comparison", "transfer_cuda_devices": []}


def test_capture_queries_only_the_devices_used_by_transfer_tensors(monkeypatch):
    requests = []

    def properties(device):
        requests.append(device.index)
        if device.index == 5:
            raise RuntimeError("device property unavailable")
        return SimpleNamespace(name="NVIDIA B200", uuid=GPU_0[4:])

    def unexpected_visibility_query():
        pytest.fail("Transfer attribution queried the visible device count")

    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    monkeypatch.setattr(torch.cuda, "device_count", unexpected_visibility_query)
    selected = {torch.device("cuda:2"), torch.device("cuda:5")}

    observed = CompleteTransferVerificationMixin._describe_transfer_cuda_devices(selected)

    assert requests == [2, 5]
    assert observed == [
        {"ordinal": 2, "uuid": GPU_0, "model": "NVIDIA B200"},
        {"ordinal": 5},
    ]


def test_baseline_identity_and_verified_summary_cannot_replace_an_optimized_device_receipt():
    row = {
        "example": "nvlink_multigpu",
        "status": "succeeded",
        "baseline_device": "cuda:0",
        "hardware_key": None,
        "validity_profile": "strict",
        "baseline_time_ms": 10.0,
        "best_speedup": 2.0,
        "baseline_transfer_cuda_devices": MEASURED,
        **comparison_summary(2.0, 5.0),
    }

    _append_benchmark_result([], row)

    assert row["hardware_key"] is None
    assert "No admitted optimization" in row["hardware_attribution_error"]


@pytest.mark.parametrize(
    ("case", "diagnostic"),
    [
        ("matched", None),
        ("reordered_receipt", None),
        ("rejected_variant", None),
        ("candidate_uuid", "same CUDA device identities"),
        ("different_ordinal_mapping", "same CUDA device identities"),
        ("missing_optimized", "same CUDA device identities"),
        ("mixed_models", "different GPU models"),
        ("duplicate_gpu", "complete CUDA device identities"),
        ("missing_uuid", "complete CUDA device identities"),
        ("no_receipt", "complete hardware and validity cohort"),
    ],
)
def test_report_uses_only_matching_measured_transfer_receipts(tmp_path, case, diagnostic):
    baseline = copy.deepcopy(MEASURED)
    optimized = copy.deepcopy(MEASURED)
    if case == "reordered_receipt":
        optimized.reverse()
    elif case == "candidate_uuid":
        optimized[1]["uuid"] = GPU_2
    elif case == "different_ordinal_mapping":
        optimized[0]["ordinal"], optimized[1]["ordinal"] = 1, 0
    elif case == "missing_optimized":
        optimized = None
    elif case == "mixed_models":
        baseline[1]["model"] = optimized[1]["model"] = "NVIDIA H100"
    elif case == "duplicate_gpu":
        baseline[1]["uuid"] = optimized[1]["uuid"] = GPU_0
    elif case == "missing_uuid":
        del baseline[1]["uuid"]

    optimizations = [{
        "status": "succeeded",
        "speedup": 2.0,
        "time_ms": 5.0,
        "transfer_cuda_devices": optimized,
        **comparison_receipts(),
    }]
    if case == "rejected_variant":
        optimizations.append({"status": "failed_verification", "speedup": 20.0, "time_ms": 0.5})
    row = {
        "example": "nvlink_multigpu",
        "status": "succeeded",
        "baseline_device": "cuda:0",
        "hardware_key": None,
        "validity_profile": "strict",
        "baseline_time_ms": 10.0,
        "best_speedup": 2.0,
        "optimizations": optimizations,
    }
    if case != "no_receipt":
        row["baseline_transfer_cuda_devices"] = baseline
    rows = []
    _append_benchmark_result(rows, row)
    source = tmp_path / "benchmark_test_results.json"
    source.write_text(json.dumps({
        "run_id": "local-test",
        "hardware_key": "8x_b200",
        "hardware_inventory": {
            "visible_cuda_device_count": 8,
            "visible_cuda_models": ["NVIDIA B200"] * 8,
        },
        "results": [{"chapter": "ch04", "benchmarks": rows}],
    }))

    report = load_benchmark_data(data_file=source)

    if diagnostic is None:
        (current,) = report["benchmarks"]
        assert current["hardware_key"] == "2x_b200"
        assert current["validity_profile"] == "strict"
        assert current["speedup"] == 2.0
        assert report["summary"]["unattributed_history_count"] == 0
    else:
        assert report["benchmarks"] == []
        (retained,) = report["unattributed_history"]
        assert retained["status"] == "unattributed"
        assert retained["comparison_verified"] is True
        assert diagnostic in retained["error"]
    assert GPU_0 not in json.dumps(report)
    if case != "no_receipt":
        assert GPU_0 in source.read_text()
