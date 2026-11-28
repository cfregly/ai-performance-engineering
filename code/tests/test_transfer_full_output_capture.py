"""Regressions for complete Ch02 and Ch04 transfer-output capture."""

from __future__ import annotations

import importlib
from types import SimpleNamespace

import pytest
import torch

from ch02.baseline_grace_coherent_memory import GraceCoherentMemoryBenchmark
from ch02.baseline_memory_transfer import BaselineMemoryTransferBenchmark
from ch02.optimized_grace_coherent_memory import OptimizedGraceCoherentMemoryBenchmark
from ch02.optimized_memory_transfer import OptimizedMemoryTransferBenchmark
from ch04.transfer_verification import CompleteTransferVerificationMixin
from core.benchmark.verification_mixin import VerificationPayloadMixin
from core.benchmark.verify_runner import VerifyRunner
from core.harness.benchmark_harness import BaseBenchmark


class _TransferCapture(CompleteTransferVerificationMixin):
    pass


class _CpuTransferBenchmark(
    CompleteTransferVerificationMixin,
    VerificationPayloadMixin,
    BaseBenchmark,
):
    allow_cpu = True

    def __init__(self) -> None:
        super().__init__()
        self.source: torch.Tensor | None = None
        self.destination: torch.Tensor | None = None
        self.register_workload_metadata(
            requests_per_iteration=1.0,
            bytes_per_iteration=64.0,
        )

    def setup(self) -> None:
        self.source = torch.randn(16)
        self.destination = torch.empty_like(self.source)

    def benchmark_fn(self) -> None:
        assert self.source is not None and self.destination is not None
        self.destination.copy_(self.source)

    def _verification_transfers(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        assert self.source is not None and self.destination is not None
        return [(self.source, self.destination)]

    def teardown(self) -> None:
        self.source = None
        self.destination = None
        self._clear_complete_transfer_capture()

    def validate_result(self) -> str | None:
        if self.destination is None:
            return "Destination missing"
        return None


def test_ch04_complete_capture_keeps_every_pair_and_detects_tail_corruption(
    tmp_path,
) -> None:
    first_source = torch.arange(8, dtype=torch.float32)
    second_source = torch.arange(8, dtype=torch.float32) + 100
    first_destination = first_source.clone()
    second_destination = second_source.clone()
    capture = _TransferCapture()

    capture._capture_complete_transfers(
        (
            (first_source, first_destination),
            (second_source, second_destination),
        )
    )

    inputs = capture.get_verify_inputs()
    outputs = capture.get_verify_output()
    assert list(inputs) == [
        "transfer_000_cpu_to_cpu",
        "transfer_001_cpu_to_cpu",
    ]
    assert list(outputs) == list(inputs)
    assert inputs["transfer_000_cpu_to_cpu"] is first_source
    assert inputs["transfer_001_cpu_to_cpu"] is second_source
    assert outputs["transfer_000_cpu_to_cpu"] is first_destination
    assert outputs["transfer_001_cpu_to_cpu"] is second_destination
    assert sum(tensor.numel() for tensor in outputs.values()) == 16

    signature = capture.get_input_signature()
    assert signature.batch_size == 2
    assert signature.shapes["transfer_001_cpu_to_cpu"] == (8,)
    VerifyRunner(cache_dir=tmp_path)._validate_inputs_match_signature(signature, inputs)

    corrupted = {name: tensor.clone() for name, tensor in outputs.items()}
    corrupted["transfer_001_cpu_to_cpu"][-1].add_(1)
    result = VerifyRunner(cache_dir=tmp_path).compare_perf_outputs(
        outputs,
        corrupted,
        (0.0, 0.0),
    )
    assert not result.passed
    assert result.max_diff == 1.0


def test_ch04_complete_capture_passes_direct_verification_lifecycle(tmp_path) -> None:
    result = VerifyRunner(cache_dir=tmp_path).verify_pair(
        _CpuTransferBenchmark(),
        _CpuTransferBenchmark(),
    )

    assert result.passed, result.to_dict()


def test_ch04_gate_rejects_a_destination_left_over_from_setup(tmp_path) -> None:
    class UnwrittenTransfer(_CpuTransferBenchmark):
        def setup(self) -> None:
            self.source = torch.randn(16)
            self.destination = self.source.clone()

        def benchmark_fn(self) -> None:
            pass

    result = VerifyRunner(cache_dir=tmp_path).verify_pair(
        _CpuTransferBenchmark(),
        UnwrittenTransfer(),
    )

    assert not result.passed
    assert "Timed transfer left unwritten values" in result.reason


@pytest.mark.parametrize(
    ("module_name", "expected_type"),
    (
        (
            "ch04.baseline_bandwidth_benchmark_suite",
            "BandwidthSuiteMultiGPU",
        ),
        (
            "ch04.optimized_bandwidth_benchmark_suite",
            "OptimizedBandwidthSuiteMultiGPU",
        ),
    ),
)
def test_ch04_bandwidth_alias_factories_use_complete_capture(
    module_name: str,
    expected_type: str,
) -> None:
    benchmark = importlib.import_module(module_name).get_benchmark()
    assert type(benchmark).__name__ == expected_type
    assert isinstance(benchmark, CompleteTransferVerificationMixin)


@pytest.mark.parametrize(
    ("module_name", "class_name", "layout", "pair_count"),
    (
        (
            "ch04.baseline_bandwidth_benchmark_suite_multigpu",
            "BandwidthSuiteMultiGPU",
            "pairs",
            2,
        ),
        (
            "ch04.optimized_bandwidth_benchmark_suite_multigpu",
            "OptimizedBandwidthSuiteMultiGPU",
            "pairs",
            2,
        ),
        (
            "ch04.baseline_nvlink_topology_aware",
            "BaselineNvlinkTopologyAwareBenchmark",
            "single",
            1,
        ),
        (
            "ch04.optimized_nvlink_topology_aware",
            "OptimizedNvlinkTopologyAwareBenchmark",
            "single",
            1,
        ),
        (
            "ch04.baseline_nvlink_multigpu",
            "BaselineNVLinkBenchmark",
            "lists",
            2,
        ),
        (
            "ch04.optimized_nvlink_multigpu",
            "OptimizedNVLinkBenchmark",
            "lists",
            2,
        ),
        (
            "ch04.baseline_nvlink_topology_aware_multigpu",
            "BaselineNvlinkTopologyAwareBenchmark",
            "lists",
            2,
        ),
        (
            "ch04.optimized_nvlink_topology_aware_multigpu",
            "OptimizedNvlinkTopologyAwareBenchmark",
            "lists",
            2,
        ),
        (
            "ch04.baseline_pcie_staging",
            "BaselinePcieStagingBenchmark",
            "data",
            1,
        ),
        (
            "ch04.optimized_pcie_staging",
            "OptimizedPcieStagingBenchmark",
            "data",
            1,
        ),
    ),
)
def test_ch04_factories_capture_full_destinations(
    module_name: str,
    class_name: str,
    layout: str,
    pair_count: int,
) -> None:
    benchmark_type = getattr(importlib.import_module(module_name), class_name)
    benchmark = benchmark_type()
    sources = [
        torch.arange(11, dtype=torch.float32) + 100 * index
        for index in range(pair_count)
    ]
    destinations = [source.clone() for source in sources]

    if layout == "pairs":
        benchmark.pairs = list(zip(sources, destinations, strict=True))
    elif layout == "lists":
        benchmark.src = sources
        benchmark.dst = destinations
    elif layout == "single":
        benchmark.src = sources[0]
        benchmark.dst = destinations[0]
    elif layout == "data":
        benchmark.data_gpu0 = sources[0]
        benchmark.data_gpu1 = destinations[0]
    else:  # pragma: no cover - the parameter table is closed above
        raise AssertionError(f"Unknown transfer layout {layout}")

    benchmark.capture_verification_payload()
    captured_inputs = benchmark.get_verify_inputs()
    captured_outputs = benchmark.get_verify_output()

    assert len(captured_inputs) == pair_count
    assert len(captured_outputs) == pair_count
    assert sum(tensor.numel() for tensor in captured_outputs.values()) == 11 * pair_count
    for index, (input_tensor, output_tensor) in enumerate(
        zip(captured_inputs.values(), captured_outputs.values(), strict=True)
    ):
        assert input_tensor is sources[index]
        assert output_tensor is destinations[index]
        assert output_tensor[-1] == sources[index][-1]


@pytest.mark.parametrize(
    "benchmark_type",
    (BaselineMemoryTransferBenchmark, OptimizedMemoryTransferBenchmark),
)
def test_ch02_memory_transfer_capture_returns_every_moved_element(
    benchmark_type,
) -> None:
    benchmark = benchmark_type()
    benchmark.N = 13
    benchmark.host_data = torch.arange(13, dtype=torch.float32)
    benchmark.device_data = benchmark.host_data.clone()
    benchmark._synchronize = lambda: None

    benchmark.capture_verification_payload()

    output = benchmark.get_verify_output()
    assert output.shape == (13,)
    assert torch.equal(output, benchmark.device_data)
    assert output[-1] == 12
    signature = benchmark.get_input_signature()
    assert signature.shapes["host_data"] == (13,)
    assert signature.shapes["output"] == (13,)

    benchmark.prepare_timed_iteration()
    with pytest.raises(RuntimeError, match="Timed host transfer left unwritten"):
        benchmark.capture_verification_payload()


def test_ch02_memory_transfer_comparison_detects_last_element_corruption(
    tmp_path,
) -> None:
    source = torch.arange(13, dtype=torch.float32)
    baseline = BaselineMemoryTransferBenchmark()
    optimized = OptimizedMemoryTransferBenchmark()
    for benchmark in (baseline, optimized):
        benchmark.N = source.numel()
        benchmark.host_data = source.clone()
        benchmark.device_data = source.clone()
        benchmark._synchronize = lambda: None
    optimized.device_data[-1].add_(1)

    baseline.capture_verification_payload()
    optimized.capture_verification_payload()
    result = VerifyRunner(cache_dir=tmp_path).compare_perf_outputs(
        baseline.get_verify_output(),
        optimized.get_verify_output(),
        (0.0, 0.0),
    )

    assert not result.passed
    assert result.location == (12,)


@pytest.mark.parametrize(
    "benchmark_type",
    (GraceCoherentMemoryBenchmark, OptimizedGraceCoherentMemoryBenchmark),
)
def test_ch02_grace_capture_copies_the_complete_live_host_result(
    benchmark_type,
) -> None:
    benchmark = object.__new__(benchmark_type)
    BaseBenchmark.__init__(benchmark)
    initial_input = torch.arange(17, dtype=torch.float32)
    live_result = initial_input.mul(2).add(1)
    benchmark._impl = SimpleNamespace(cpu_data=live_result)
    benchmark._verify_input = initial_input.clone()
    benchmark._verify_output_buffer = torch.empty_like(live_result)
    benchmark.output = None

    benchmark.capture_verification_payload()

    output = benchmark.get_verify_output()
    assert output.shape == (17,)
    assert output[-1] == 33
    assert benchmark.get_verify_inputs()["cpu_data"] is benchmark._verify_input
    assert torch.equal(benchmark._verify_input, initial_input)
    assert benchmark._verify_input.data_ptr() != live_result.data_ptr()
    assert benchmark.get_input_signature().shapes["output"] == (17,)

    benchmark._verify_input[-1] = 50
    benchmark.refresh_verification_inputs()
    benchmark._impl.cpu_data.mul_(2).add_(1)
    benchmark.output = None
    benchmark.capture_verification_payload()

    jittered_output = benchmark.get_verify_output()
    assert jittered_output.shape == (17,)
    assert jittered_output[-1] == 101
