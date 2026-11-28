"""Measured-delivery regressions for the Chapter 11 Python stream pairs."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest
import torch

from ch11.baseline_streams import BaselineStreamsBenchmark
from ch11.baseline_tensor_cores_streams import BaselineTensorCoresStreamsBenchmark
from ch11.optimized_streams import OptimizedStreamsBenchmark
from ch11.optimized_tensor_cores_streams import OptimizedTensorCoresStreamsBenchmark
from ch11.stream_overlap_base import ConcurrentStreamOptimized, StridedStreamBaseline
from core.harness.benchmark_harness import BaseBenchmark


CODE_ROOT = Path(__file__).resolve().parents[1]

TARGET_MODULES = (
    "ch11.baseline_streams",
    "ch11.optimized_streams",
    "ch11.baseline_gemm_streams",
    "ch11.optimized_gemm_streams",
    "ch11.baseline_adaptive_streams",
    "ch11.optimized_adaptive_streams",
    "ch11.baseline_distributed_streams",
    "ch11.optimized_distributed_streams",
    "ch11.baseline_stream_ordered_kv_cache",
    "ch11.optimized_stream_ordered_kv_cache",
    "ch11.baseline_warp_specialization_multistream",
    "ch11.optimized_warp_specialization_multistream",
    "ch11.baseline_tensor_cores_streams",
    "ch11.optimized_tensor_cores_streams",
)


class _SynchronizedStream:
    def __init__(self) -> None:
        self.synchronized = False

    def synchronize(self) -> None:
        self.synchronized = True


@pytest.mark.parametrize("module_name", TARGET_MODULES)
def test_all_affected_ch11_python_targets_expose_measured_preparation(
    module_name: str,
) -> None:
    module = importlib.import_module(module_name)
    benchmark_types = [
        value
        for value in vars(module).values()
        if isinstance(value, type)
        and value.__module__ == module_name
        and callable(getattr(value, "benchmark_fn", None))
    ]

    assert len(benchmark_types) == 1
    assert callable(getattr(benchmark_types[0], "prepare_timed_iteration", None))
    assert (
        benchmark_types[0].finalize_iteration_metrics
        is not BaseBenchmark.finalize_iteration_metrics
    )


@pytest.mark.parametrize(
    "benchmark_type",
    (StridedStreamBaseline, ConcurrentStreamOptimized),
)
def test_shared_stream_pair_rejects_a_missing_later_host_delivery(
    monkeypatch: pytest.MonkeyPatch,
    benchmark_type: type,
) -> None:
    benchmark = object.__new__(benchmark_type)
    benchmark.device = torch.device("cpu")
    benchmark.host_input = torch.arange(8, dtype=torch.float32)
    benchmark.host_output = torch.full((8,), 17.0)
    benchmark._verify_output_buffer = torch.full((8,), 17.0)
    benchmark.device_chunks = [torch.full((4,), 17.0), torch.full((4,), 17.0)]
    benchmark.host_out_chunks = list(torch.chunk(benchmark.host_output, 2))
    benchmark._verification_payload = None

    benchmark.prepare_timed_iteration()

    assert torch.isnan(benchmark.host_output).all()
    assert torch.isnan(benchmark._verify_output_buffer).all()
    assert all(torch.isnan(chunk).all() for chunk in benchmark.device_chunks)

    for chunk in benchmark.device_chunks:
        chunk.fill_(3.0)
    benchmark.host_output[:4].fill_(3.0)
    stream = _SynchronizedStream()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: stream)

    with pytest.raises(
        RuntimeError,
        match="Timed Chapter 11 stream workload left unwritten destination values",
    ):
        benchmark.finalize_iteration_metrics()
    with pytest.raises(
        RuntimeError,
        match="Timed Chapter 11 stream workload left unwritten destination values",
    ):
        benchmark.capture_verification_payload()

    benchmark.prepare_timed_iteration()
    for chunk in benchmark.device_chunks:
        chunk.fill_(3.0)
    benchmark.host_output.fill_(3.0)
    assert benchmark.finalize_iteration_metrics() is None
    benchmark.capture_verification_payload()
    torch.testing.assert_close(
        benchmark.get_verify_output(),
        benchmark.host_output,
        rtol=0.0,
        atol=0.0,
    )
    if benchmark_type is ConcurrentStreamOptimized:
        assert stream.synchronized


@pytest.mark.parametrize(
    "benchmark_type",
    (BaselineStreamsBenchmark, OptimizedStreamsBenchmark),
)
def test_streams_pair_rejects_a_missing_later_device_result(
    benchmark_type: type,
) -> None:
    benchmark = object.__new__(benchmark_type)
    benchmark.N = 4
    benchmark.num_chunks = 2
    benchmark.host_data = [
        torch.arange(4, dtype=torch.float32),
        torch.arange(4, dtype=torch.float32) + 10.0,
    ]
    benchmark.device_data = [torch.full((4,), 19.0), torch.full((4,), 19.0)]
    benchmark.results = [torch.full((4,), 19.0), torch.full((4,), 19.0)]
    benchmark._scratch0 = torch.full((4,), 19.0)
    benchmark._scratch1 = torch.full((4,), 19.0)
    benchmark._verify_output = torch.full((8,), 19.0)
    benchmark._verification_payload = None

    benchmark.prepare_timed_iteration()

    assert all(torch.isnan(tensor).all() for tensor in benchmark.device_data)
    assert all(torch.isnan(tensor).all() for tensor in benchmark.results)
    assert torch.isnan(benchmark._scratch0).all()
    assert torch.isnan(benchmark._scratch1).all()
    assert torch.isnan(benchmark._verify_output).all()

    for tensor in benchmark.device_data:
        tensor.fill_(5.0)
    benchmark._scratch0.fill_(5.0)
    benchmark._scratch1.fill_(5.0)
    benchmark.results[0].fill_(5.0)

    with pytest.raises(
        RuntimeError,
        match="Timed Chapter 11 streams workload left unwritten destination values",
    ):
        benchmark.finalize_iteration_metrics()
    with pytest.raises(
        RuntimeError,
        match="Timed Chapter 11 streams workload left unwritten destination values",
    ):
        benchmark.capture_verification_payload()

    benchmark.prepare_timed_iteration()
    for tensor in (*benchmark.device_data, *benchmark.results):
        tensor.fill_(5.0)
    benchmark._scratch0.fill_(5.0)
    benchmark._scratch1.fill_(5.0)
    assert benchmark.finalize_iteration_metrics() is None
    benchmark.capture_verification_payload()
    torch.testing.assert_close(
        benchmark.get_verify_output(),
        torch.cat(benchmark.results),
        rtol=0.0,
        atol=0.0,
    )


@pytest.mark.parametrize(
    "benchmark_type",
    (BaselineTensorCoresStreamsBenchmark, OptimizedTensorCoresStreamsBenchmark),
)
def test_tensor_core_pair_rejects_a_missing_later_host_delivery(
    monkeypatch: pytest.MonkeyPatch,
    benchmark_type: type,
) -> None:
    benchmark = object.__new__(benchmark_type)
    benchmark.device = torch.device("cpu")
    benchmark.dtype = torch.float16
    benchmark.host_A = torch.ones((2, 2), dtype=torch.float16)
    benchmark.host_B = torch.ones((2, 2), dtype=torch.float16)
    benchmark.host_output = torch.full((2, 2), 23.0, dtype=torch.float16)
    benchmark._verify_output_buffer = torch.full_like(benchmark.host_output, 23.0)
    benchmark._verification_payload = None
    if benchmark_type is BaselineTensorCoresStreamsBenchmark:
        benchmark.device_A_slot = torch.full((2, 2), 23.0, dtype=torch.float16)
        benchmark.device_B_slot = torch.full((2, 2), 23.0, dtype=torch.float16)
        benchmark.device_C_slot = torch.full((2, 2), 23.0, dtype=torch.float16)
        device_tensors = (
            benchmark.device_A_slot,
            benchmark.device_B_slot,
            benchmark.device_C_slot,
        )
    else:
        benchmark.device_A_slots = [torch.full((2, 2), 23.0, dtype=torch.float16)]
        benchmark.device_B_slots = [torch.full((2, 2), 23.0, dtype=torch.float16)]
        benchmark.device_C_slots = [torch.full((2, 2), 23.0, dtype=torch.float16)]
        device_tensors = (
            *benchmark.device_A_slots,
            *benchmark.device_B_slots,
            *benchmark.device_C_slots,
        )

    benchmark.prepare_timed_iteration()

    assert torch.isnan(benchmark.host_output).all()
    assert torch.isnan(benchmark._verify_output_buffer).all()
    assert all(torch.isnan(tensor).all() for tensor in device_tensors)

    for tensor in device_tensors:
        tensor.fill_(7.0)
    benchmark.host_output[0].fill_(7.0)
    stream = _SynchronizedStream()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: stream)

    with pytest.raises(
        RuntimeError,
        match=(
            "Timed Chapter 11 tensor-core stream workload left unwritten "
            "destination values"
        ),
    ):
        benchmark.finalize_iteration_metrics()
    with pytest.raises(
        RuntimeError,
        match=(
            "Timed Chapter 11 tensor-core stream workload left unwritten "
            "destination values"
        ),
    ):
        benchmark.capture_verification_payload()

    benchmark.prepare_timed_iteration()
    for tensor in device_tensors:
        tensor.fill_(7.0)
    benchmark.host_output.fill_(7.0)
    assert benchmark.finalize_iteration_metrics() is None
    benchmark.capture_verification_payload()
    torch.testing.assert_close(
        benchmark.get_verify_output(),
        benchmark.host_output,
        rtol=0.0,
        atol=0.0,
    )
    assert stream.synchronized


@pytest.mark.parametrize(
    "relative_path",
    (
        "ch11/stream_overlap_base.py",
        "ch11/baseline_streams.py",
        "ch11/optimized_streams.py",
        "ch11/baseline_tensor_cores_streams.py",
        "ch11/optimized_tensor_cores_streams.py",
    ),
)
def test_ch11_python_poisoning_stays_outside_the_measured_function(
    relative_path: str,
) -> None:
    source = (CODE_ROOT / relative_path).read_text(encoding="utf-8")
    benchmark_sections = source.split("def benchmark_fn")[1:]

    assert benchmark_sections
    for section in benchmark_sections:
        measured_body = section.split("def capture_verification_payload", maxsplit=1)[0]
        assert "_poison_measured_destinations(" not in measured_body
        measured_body = measured_body.split("def finalize_iteration_metrics", maxsplit=1)[0]
        assert "_require_complete_measured_delivery(" not in measured_body
