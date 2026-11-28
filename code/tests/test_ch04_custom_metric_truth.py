"""Contracts for truthful Chapter 4 transfer metrics and model signatures."""

from __future__ import annotations

import importlib
import math
from pathlib import Path

import pytest
import torch

from core.harness.benchmark_harness import BaseBenchmark

CODE_ROOT = Path(__file__).parents[1]
CHAPTER_ROOT = CODE_ROOT / "ch04"

NO_TRANSFER_METRIC_WRAPPERS = (
    "baseline_dataparallel.py",
    "baseline_dataparallel_multigpu.py",
    "baseline_disaggregated.py",
    "baseline_disaggregated_multigpu.py",
    "baseline_grace_blackwell_locality.py",
    "baseline_nvshmem_pipeline_parallel_multigpu.py",
    "baseline_nvshmem_training_example_multigpu.py",
    "baseline_nvshmem_training_patterns_multigpu.py",
    "baseline_reinit_comm.py",
    "baseline_reinit_comm_multigpu.py",
    "ddp_no_overlap.py",
    "ddp_nvlink_naive.py",
    "ddp_nvlink_overlap.py",
    "ddp_overlap.py",
    "optimized_cpu_reduction.py",
    "optimized_dataparallel.py",
    "optimized_dataparallel_multigpu.py",
    "optimized_disaggregated.py",
    "optimized_disaggregated_multigpu.py",
    "optimized_grace_blackwell_locality.py",
    "optimized_nvshmem_pipeline_parallel_multigpu.py",
    "optimized_nvshmem_training_example_multigpu.py",
    "optimized_nvshmem_training_patterns_multigpu.py",
    "optimized_reinit_comm.py",
    "optimized_reinit_comm_multigpu.py",
    "optimizer_central_nvlink.py",
    "optimizer_replicated.py",
)

TRANSFER_METRIC_CASES = (
    ("baseline_nvlink_topology_aware", 67_108_864.0, 0.0),
    ("optimized_nvlink_topology_aware", 67_108_864.0, 0.0),
    ("baseline_pcie_staging", 160_000_000.0, 0.0),
    ("optimized_pcie_staging", 160_000_000.0, 0.0),
    ("nvls_collectives", 4_096.0, 1.0),
    ("baseline_symmetric_memory_multigpu", 2_097_152.0, 1.0),
    ("optimized_symmetric_memory_multigpu", 2_097_152.0, 1.0),
)


def _source(name: str) -> str:
    return (CHAPTER_ROOT / name).read_text(encoding="utf-8")


def test_audited_wrappers_never_fabricate_a_default_transfer() -> None:
    audited = set(NO_TRANSFER_METRIC_WRAPPERS)
    audited.update(f"{module_name}.py" for module_name, _, _ in TRANSFER_METRIC_CASES)
    assert len(audited) == 34
    for name in audited:
        source = _source(name)
        assert "getattr(self, 'N', 1024) * 4" not in source
        assert 'getattr(self, "N", 1024) * 4' not in source


@pytest.mark.parametrize("name", NO_TRANSFER_METRIC_WRAPPERS)
def test_mixed_workloads_do_not_claim_transfer_bandwidth(name: str) -> None:
    assert "def get_custom_metrics" not in _source(name)


@pytest.mark.parametrize(
    ("module_name", "expected_bytes", "expected_type"),
    TRANSFER_METRIC_CASES,
)
def test_transfer_workloads_report_declared_payload_and_actual_timing(
    monkeypatch: pytest.MonkeyPatch,
    module_name: str,
    expected_bytes: float,
    expected_type: float,
) -> None:
    monkeypatch.setattr(BaseBenchmark, "_resolve_device", lambda self: torch.device("cpu"))
    benchmark = importlib.import_module(f"ch04.{module_name}").get_benchmark()
    benchmark._last_elapsed_ms = 2.0

    metrics = benchmark.get_custom_metrics()
    assert metrics is not None
    assert metrics["transfer.bytes"] == expected_bytes
    assert metrics["transfer.type"] == expected_type
    assert math.isclose(
        metrics["transfer.achieved_gbps"],
        expected_bytes / 1e9 / 0.002,
    )

    metadata = benchmark.get_workload_metadata()
    assert metadata is not None
    assert metadata.bytes_per_iteration == expected_bytes


@pytest.mark.parametrize(
    "module_name",
    ("baseline_grace_blackwell_locality", "optimized_grace_blackwell_locality"),
)
def test_locality_pair_keeps_payload_count_without_inventing_a_route(
    monkeypatch: pytest.MonkeyPatch,
    module_name: str,
) -> None:
    monkeypatch.setattr(BaseBenchmark, "_resolve_device", lambda self: torch.device("cpu"))
    benchmark = importlib.import_module(f"ch04.{module_name}").get_benchmark()
    metadata = benchmark.get_workload_metadata()
    assert metadata is not None
    assert metadata.requests_per_iteration == 1.0
    assert metadata.tokens_per_iteration == 67_108_864.0
    assert metadata.bytes_per_iteration == 268_435_456.0
    assert benchmark.get_custom_metrics() is None


@pytest.mark.parametrize(
    ("name", "assignment"),
    (
        (
            "baseline_disaggregated.py",
            "self._payload_parameter_count = sum(p.numel() for p in self.model.parameters())",
        ),
        (
            "baseline_disaggregated_multigpu.py",
            "self._payload_parameter_count = sum(p.numel() for p in self.model.parameters())",
        ),
        (
            "optimized_disaggregated.py",
            "self._payload_parameter_count = model_param_count",
        ),
        (
            "optimized_disaggregated_multigpu.py",
            "self._payload_parameter_count = model_param_count",
        ),
    ),
)
def test_disaggregated_signature_counts_one_logical_model(
    name: str,
    assignment: str,
) -> None:
    source = _source(name)
    assert assignment in source
    assert "self._payload_parameter_count = model_param_count * 2" not in source
    assert "self.model.parameters()) * 2" not in source
    assert "parameter_count=self._payload_parameter_count" in source
