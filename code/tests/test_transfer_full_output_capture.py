"""Regressions for complete Ch02 and Ch04 transfer-output capture."""

from __future__ import annotations

import importlib
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from ch02.baseline_grace_coherent_memory import GraceCoherentMemoryBenchmark
from ch02.baseline_memory_transfer import BaselineMemoryTransferBenchmark
from ch02.optimized_grace_coherent_memory import OptimizedGraceCoherentMemoryBenchmark
from ch02.optimized_memory_transfer import OptimizedMemoryTransferBenchmark
from ch04.transfer_verification import (
    CompleteTransferVerificationMixin,
    create_device_distinct_transfer_source,
)
from core.benchmark.verification_mixin import VerificationPayloadMixin
from core.benchmark.verified_comparison import compare_verified_benchmark_runs
from core.benchmark.verify_runner import VerifyRunner
from core.harness.benchmark_harness import BaseBenchmark
from tests.test_evaluation_harness_integration import _harness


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


def test_ch04_in_process_comparison_retains_measured_signature_after_teardown() -> None:
    class FixedInputTransfer(_CpuTransferBenchmark):
        def setup(self) -> None:
            self.source = torch.arange(16, dtype=torch.float32)
            self.destination = torch.empty_like(self.source)

    harness = _harness()
    baseline = FixedInputTransfer()
    optimized = FixedInputTransfer()
    baseline_run = harness.benchmark_with_manifest(baseline, capture_input_hashes=True)
    optimized_run = harness.benchmark_with_manifest(optimized, capture_input_hashes=True)

    for arm, run in ((baseline, baseline_run), (optimized, optimized_run)):
        assert not run.result.errors, run.result.errors
        assert arm.source is None and arm.destination is None
        with pytest.raises(RuntimeError, match="must register complete transfers"):
            arm.get_verify_inputs()
        assert arm.get_input_signature().shapes == {"transfer_000_cpu_to_cpu": (16,)}

    comparison = compare_verified_benchmark_runs(baseline, optimized, baseline_run, optimized_run)
    assert comparison["input_verification"]["passed"]
    assert comparison["verification"]["passed"]


@pytest.mark.parametrize(
    ("fault", "expected_error"),
    [("omit", "Timed transfer left unwritten values"), ("wrong_source", "Timed transfer destination differs")],
)
def test_ch04_early_measured_transfer_fault_cannot_be_overwritten(fault, expected_error) -> None:
    class FaultyTransfer(_CpuTransferBenchmark):
        def __init__(self):
            super().__init__()
            self.sample = 0

        def prepare_timed_iteration(self):
            super().prepare_timed_iteration()
            self.sample += 1

        def benchmark_fn(self):
            if self.sample == 1 and fault == "omit":
                return
            super().benchmark_fn()
            if self.sample == 1 and fault == "wrong_source":
                self.destination[-1].add_(1)

    benchmark = FaultyTransfer()
    run = _harness().benchmark_with_manifest(benchmark, capture_input_hashes=True)

    assert benchmark.sample == 1
    assert run.result.timing.iterations == 0
    assert any(expected_error in error for error in run.result.errors)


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


def test_ch04_device_markers_expose_wrong_source_delivery(tmp_path) -> None:
    runner = VerifyRunner(cache_dir=tmp_path)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20261128)
        unmarked_zero = torch.randn(16)
        torch.manual_seed(20261128)
        unmarked_one = torch.randn(16)

        unmarked_expected = {
            "device_0": unmarked_zero,
            "device_1": unmarked_one,
        }
        unmarked_misrouted = {
            "device_0": unmarked_one,
            "device_1": unmarked_zero,
        }
        assert runner.compare_perf_outputs(
            unmarked_expected,
            unmarked_misrouted,
            (0.0, 0.0),
        ).passed

        torch.manual_seed(20261128)
        marked_zero = create_device_distinct_transfer_source(
            16,
            device="cpu",
            dtype=torch.float32,
            source_device_id=0,
        )
        torch.manual_seed(20261128)
        marked_one = create_device_distinct_transfer_source(
            16,
            device="cpu",
            dtype=torch.float32,
            source_device_id=1,
        )

    assert torch.all(marked_zero != marked_one)
    wrong_chunk = marked_zero.clone()
    wrong_chunk[8:12] = marked_one[8:12]
    marked_result = runner.compare_perf_outputs(
        {"device_0": marked_zero},
        {"device_0": wrong_chunk},
        (0.0, 0.0),
    )
    assert not marked_result.passed
    with pytest.raises(RuntimeError, match="destination differs from its source"):
        _TransferCapture()._capture_complete_transfers([(marked_zero, wrong_chunk)])


@pytest.mark.parametrize(
    ("module_name", "class_name"),
    (
        ("ch04.baseline_nvlink_multigpu", "BaselineNVLinkBenchmark"),
        ("ch04.optimized_nvlink_multigpu", "OptimizedNVLinkBenchmark"),
        (
            "ch04.baseline_nvlink_topology_aware_multigpu",
            "BaselineNvlinkTopologyAwareBenchmark",
        ),
        (
            "ch04.optimized_nvlink_topology_aware_multigpu",
            "OptimizedNvlinkTopologyAwareBenchmark",
        ),
        (
            "ch04.baseline_bandwidth_benchmark_suite_multigpu",
            "BandwidthSuiteMultiGPU",
        ),
        (
            "ch04.optimized_bandwidth_benchmark_suite_multigpu",
            "OptimizedBandwidthSuiteMultiGPU",
        ),
    ),
)
def test_ch04_multigpu_transfers_mark_sources_and_complete_every_device(
    module_name: str,
    class_name: str,
    monkeypatch,
) -> None:
    class FakeStream:
        def __init__(self, device=None) -> None:
            self.device = device

    class FakeCurrentStream:
        def wait_stream(self, stream) -> None:
            assert isinstance(stream, FakeStream)

    class FakeEvent:
        def __init__(self, enable_timing: bool = False) -> None:
            self.enable_timing = enable_timing

        def record(self, stream=None) -> None:
            return None

        def synchronize(self) -> None:
            return None

        def elapsed_time(self, end_event) -> float:
            assert isinstance(end_event, FakeEvent)
            return 1.0

    real_empty = torch.empty
    real_empty_like = torch.empty_like
    real_full = torch.full
    sync_calls: list[int] = []

    def fake_empty(*size, device=None, dtype=None, **kwargs):
        return real_empty(*size, dtype=dtype, **kwargs)

    def fake_empty_like(tensor, *, device=None, **kwargs):
        return real_empty_like(tensor, **kwargs)

    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.setattr(
        torch.cuda,
        "can_device_access_peer",
        lambda source, destination: source != destination,
    )
    monkeypatch.setattr(torch.cuda, "synchronize", sync_calls.append)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "Stream", FakeStream)
    monkeypatch.setattr(torch.cuda, "Event", FakeEvent)
    monkeypatch.setattr(torch.cuda, "device", lambda device=None: nullcontext())
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda device=None: FakeCurrentStream(),
    )
    monkeypatch.setattr(
        torch,
        "rand",
        lambda numel, *, device, dtype: real_full((numel,), 0.25, dtype=dtype),
    )
    monkeypatch.setattr(torch, "empty", fake_empty)
    monkeypatch.setattr(torch, "empty_like", fake_empty_like)

    module = importlib.import_module(module_name)
    monkeypatch.setattr(module, "require_min_gpus", lambda *args: None)
    benchmark = getattr(module, class_name)()
    benchmark._nvtx_range = lambda name: nullcontext()
    if hasattr(benchmark, "numel"):
        benchmark.numel = 64
    if hasattr(benchmark, "size_mb"):
        benchmark.size_mb = 1.0 / 1024.0
        benchmark.inner_iterations = 1
    benchmark.setup()

    if hasattr(benchmark, "src"):
        sources = benchmark.src
        source_device_ids = [source for source, _ in benchmark.pairs]
    else:
        sources = [source for source, _ in benchmark.pairs]
        source_device_ids = list(range(len(sources)))

    for source, device_id in zip(sources, source_device_ids, strict=True):
        assert torch.all(source == 0.25 + 2 * device_id)

    sync_calls.clear()
    benchmark.prepare_timed_iteration()
    benchmark.benchmark_fn()
    assert sync_calls == [0, 1, 2, 3]

    benchmark.capture_verification_payload()
    captured_inputs = benchmark.get_verify_inputs()
    captured_outputs = benchmark.get_verify_output()
    assert len(captured_inputs) == len(captured_outputs) == 4
    assert all(
        torch.equal(source, destination)
        for source, destination in zip(
            captured_inputs.values(),
            captured_outputs.values(),
            strict=True,
        )
    )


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
