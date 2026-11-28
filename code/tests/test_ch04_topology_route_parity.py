"""Regressions for matched multi-GPU transfer routes."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from ch04 import baseline_nvlink_topology_aware_multigpu as baseline_topology
from ch04 import optimized_nvlink_topology_aware_multigpu as optimized_topology
from ch04.transfer_verification import (
    CompleteTransferVerificationMixin,
    build_peer_cycle_pairs,
)
from core.benchmark import metrics as benchmark_metrics


@pytest.mark.parametrize("device_count", (4, 5))
def test_topology_pair_uses_one_matched_peer_cycle_on_mocked_gpus(
    device_count: int,
    monkeypatch,
) -> None:
    device_ids = list(range(device_count))
    expected_pairs = [
        (device_id, device_ids[(index + 1) % device_count])
        for index, device_id in enumerate(device_ids)
    ]
    real_randn = torch.randn
    real_empty = torch.empty

    monkeypatch.setattr(torch.cuda, "device_count", lambda: device_count)
    monkeypatch.setattr(
        torch.cuda,
        "can_device_access_peer",
        lambda source, destination: source != destination,
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(
        torch.cuda,
        "Stream",
        lambda device=None: SimpleNamespace(device=device),
    )
    monkeypatch.setattr(baseline_topology, "require_min_gpus", lambda *args: None)
    monkeypatch.setattr(optimized_topology, "require_min_gpus", lambda *args: None)
    monkeypatch.setattr(
        torch,
        "randn",
        lambda size, *, device, dtype: real_randn(size, dtype=dtype),
    )
    monkeypatch.setattr(
        torch,
        "empty",
        lambda size, *, device, dtype: real_empty(size, dtype=dtype),
    )
    monkeypatch.setattr(
        benchmark_metrics,
        "compute_memory_transfer_metrics",
        lambda **kwargs: kwargs,
    )

    baseline = baseline_topology.BaselineNvlinkTopologyAwareBenchmark()
    optimized = optimized_topology.OptimizedNvlinkTopologyAwareBenchmark()
    baseline.numel = optimized.numel = 7
    baseline.setup()
    optimized.setup()

    assert baseline.pairs == optimized.pairs == expected_pairs
    assert {source for source, _ in baseline.pairs} == set(device_ids)
    assert {destination for _, destination in baseline.pairs} == set(device_ids)
    assert all(source != destination for source, destination in baseline.pairs)
    assert len(baseline._copy_groups) == len(optimized._copy_groups) == device_count

    baseline_workload = baseline.get_workload_metadata()
    optimized_workload = optimized.get_workload_metadata()
    assert baseline_workload is not None and optimized_workload is not None
    assert baseline_workload.requests_per_iteration == device_count
    assert optimized_workload.requests_per_iteration == device_count
    assert baseline_workload.tokens_per_iteration == 7 * device_count
    assert optimized_workload.tokens_per_iteration == 7 * device_count

    assert baseline.get_custom_metrics()["bytes_transferred"] == 7 * 2 * 2 * device_count
    assert optimized.get_custom_metrics()["bytes_transferred"] == 7 * 2 * device_count

    baseline_keys = [
        CompleteTransferVerificationMixin._transfer_name(
            index,
            torch.device("cuda", source),
            torch.device("cuda", destination),
        )
        for index, (source, destination) in enumerate(baseline.pairs)
    ]
    optimized_keys = [
        CompleteTransferVerificationMixin._transfer_name(
            index,
            torch.device("cuda", source),
            torch.device("cuda", destination),
        )
        for index, (source, destination) in enumerate(optimized.pairs)
    ]
    assert baseline_keys == optimized_keys


def test_peer_cycle_search_uses_available_routes_and_rejects_no_cycle() -> None:
    allowed = {(0, 2), (2, 1), (1, 3), (3, 0)}

    assert build_peer_cycle_pairs(
        [0, 1, 2, 3],
        lambda source, destination: (source, destination) in allowed,
    ) == [
        (0, 2),
        (2, 1),
        (1, 3),
        (3, 0),
    ]
    with pytest.raises(RuntimeError, match="peer-access cycle"):
        build_peer_cycle_pairs([0, 1, 2], lambda source, destination: source < destination)
