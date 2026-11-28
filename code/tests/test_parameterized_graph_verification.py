"""Check the measured-slot contract of the parameterized graph lab on the host."""

import pytest
import torch

from labs.parameterized_cuda_graphs.parameterized_cuda_graphs_common import (
    ParameterizedGraphBenchmarkBase,
    ParameterizedGraphConfig,
    _ResidualScaleBlock,
)


class _CpuRequestBenchmark(ParameterizedGraphBenchmarkBase):
    def __init__(self) -> None:
        super().__init__(ParameterizedGraphConfig(batch_size=2, hidden_size=4, request_slots=3))
        self.device = torch.device("cpu")
        self.model = _ResidualScaleBlock(hidden_size=4, expansion_factor=2).eval()
        self.host_inputs = [torch.arange(8, dtype=torch.float32).reshape(2, 4) + slot for slot in range(3)]
        self.host_scales = [torch.tensor([0.5 + slot]) for slot in range(3)]
        self.host_outputs = [torch.empty_like(value) for value in self.host_inputs]
        self.device_input = torch.empty_like(self.host_inputs[0])
        self.device_scale = torch.empty_like(self.host_scales[0])
        self.device_output = torch.empty_like(self.host_outputs[0])

    def benchmark_fn(self) -> None:
        self._schedule_request_program(self._next_slot())


def test_measured_payload_requires_and_keeps_every_request_slot():
    benchmark = _CpuRequestBenchmark()
    for _ in range(2):
        benchmark.prepare_timed_iteration()
        benchmark.benchmark_fn()
        benchmark.finalize_iteration_metrics()
    with pytest.raises(RuntimeError, match="must measure every configured request slot"):
        benchmark.capture_verification_payload()

    benchmark.prepare_timed_iteration()
    benchmark.benchmark_fn()
    benchmark.finalize_iteration_metrics()
    benchmark.capture_verification_payload()

    measured = benchmark.get_verify_output()
    with torch.inference_mode():
        expected = torch.stack([
            benchmark.model(value, scale)
            for value, scale in zip(benchmark.host_inputs, benchmark.host_scales, strict=True)
        ])
    torch.testing.assert_close(measured, expected)
    inputs = benchmark.get_verify_inputs()
    for slot, value in enumerate(benchmark.host_inputs):
        assert inputs[f"x_{slot}"] is value
        assert inputs[f"scale_{slot}"] is benchmark.host_scales[slot]


def test_late_request_slot_cannot_reuse_its_warmup_output():
    benchmark = _CpuRequestBenchmark()
    for output in benchmark.host_outputs:
        output.zero_()
    for _ in range(2):
        benchmark.prepare_timed_iteration()
        benchmark.benchmark_fn()
        benchmark.finalize_iteration_metrics()

    benchmark.prepare_timed_iteration()
    assert benchmark._next_slot() == 2
    with pytest.raises(RuntimeError, match="did not write all of slot 2"):
        benchmark.finalize_iteration_metrics()
