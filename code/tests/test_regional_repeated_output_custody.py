"""Measured-output custody for repeated Chapter 13 and 14 shape buckets."""

from __future__ import annotations

from typing import Type

import pytest
import torch

from ch13.baseline_regional_compile import BaselineFullGraphCompileBenchmark
from ch13.optimized_regional_compile import OptimizedRegionalCompileBenchmark
from ch14.baseline_regional_triton import BaselineRegionalTritonBenchmark
from ch14.optimized_regional_triton import OptimizedRegionalTritonBenchmark
from core.harness.benchmark_harness import (
    BaseBenchmark,
    BenchmarkConfig,
    BenchmarkHarness,
    WorkloadMetadata,
)


REGIONAL_BENCHMARKS = (
    BaselineFullGraphCompileBenchmark,
    OptimizedRegionalCompileBenchmark,
    BaselineRegionalTritonBenchmark,
    OptimizedRegionalTritonBenchmark,
)


class _CpuRegionalLifecycleBenchmark(BaselineFullGraphCompileBenchmark):
    allow_cpu = True

    def __init__(self, *, corrupt_first_sample: bool) -> None:
        super().__init__()
        self.corrupt_first_sample = corrupt_first_sample
        self._measured_visits: dict[int, int] = {}

    def setup(self) -> None:
        self.device = torch.device("cpu")
        self.batch_size = 1
        self.hidden = 2
        self.sequence_schedule = [2, 3]
        self._step = 0
        self._verify_all_shapes = False
        self._verify_outputs.clear()
        self._verify_sequence_lengths.clear()
        self._measured_sequence_lengths.clear()
        self._latest_sequence_length = None
        self._measured_capture_started = False
        self._measured_visits.clear()
        self.inputs = {
            seq_len: torch.arange(seq_len * 2, dtype=torch.float32).reshape(1, seq_len, 2)
            for seq_len in self.sequence_schedule
        }
        self.model = torch.nn.Identity()
        self.compiled_model = self._run_fixed_input
        self._verify_output_buffer = torch.empty(10, dtype=torch.float32)
        self._workload = WorkloadMetadata(requests_per_iteration=1.0)
        self.register_workload_metadata(requests_per_iteration=1.0)

    def _run_fixed_input(self, value: torch.Tensor) -> torch.Tensor:
        seq_len = value.shape[1]
        if not self._measured_capture_started:
            return value + seq_len
        visits = self._measured_visits.get(seq_len, 0) + 1
        self._measured_visits[seq_len] = visits
        output = value + seq_len
        if self.corrupt_first_sample and seq_len == 2 and visits == 1:
            output = output + 1
        return output


def _cpu_harness_config() -> BenchmarkConfig:
    return BenchmarkConfig(
        device=torch.device("cpu"),
        iterations=4,
        warmup=5,
        adaptive_iterations=False,
        use_subprocess=False,
        enable_profiling=False,
        enable_memory_tracking=False,
        enforce_environment_validation=False,
    )


@pytest.fixture(params=REGIONAL_BENCHMARKS, ids=lambda cls: cls.__name__)
def regional_benchmark(request: pytest.FixtureRequest) -> BaseBenchmark:
    benchmark_type: Type[BaseBenchmark] = request.param
    benchmark = benchmark_type()
    benchmark.device = torch.device("cpu")
    benchmark.batch_size = 1
    benchmark.hidden = 2
    benchmark.sequence_schedule = [2, 3]
    benchmark.inputs = {
        seq_len: torch.arange(seq_len * 2, dtype=torch.float32).reshape(1, seq_len, 2)
        for seq_len in benchmark.sequence_schedule
    }
    benchmark.model = torch.nn.Identity()
    benchmark._verify_output_buffer = torch.empty(10, dtype=torch.float32)
    benchmark._payload_dtype = torch.float32
    if hasattr(benchmark, "parameter_count"):
        benchmark.parameter_count = 0
    return benchmark


def _record_measured_output(
    benchmark: BaseBenchmark,
    seq_len: int,
    output: torch.Tensor,
) -> None:
    benchmark.prepare_timed_iteration()
    benchmark._latest_sequence_length = seq_len
    benchmark.output = output
    benchmark.finalize_iteration_metrics()


def _retained_output(benchmark: BaseBenchmark, seq_len: int) -> torch.Tensor:
    outputs = getattr(benchmark, "_verify_outputs", None)
    if outputs is not None:
        return outputs[seq_len]
    return benchmark._output_slice(seq_len)


def test_first_measured_output_owns_its_snapshot(
    regional_benchmark: BaseBenchmark,
) -> None:
    first = torch.arange(4, dtype=torch.float32).reshape(1, 2, 2)
    _record_measured_output(regional_benchmark, 2, first)
    retained = _retained_output(regional_benchmark, 2)
    expected = first.reshape(-1).clone()

    assert retained.untyped_storage().data_ptr() != first.untyped_storage().data_ptr()
    first.add_(100)
    torch.testing.assert_close(retained.reshape(-1), expected, rtol=0, atol=0)


def test_later_valid_output_cannot_hide_earlier_finite_wrong_sample(
    regional_benchmark: BaseBenchmark,
) -> None:
    wrong = torch.full((1, 2, 2), 7.0)
    valid = torch.arange(4, dtype=torch.float32).reshape(1, 2, 2)
    _record_measured_output(regional_benchmark, 2, wrong)

    with pytest.raises(
        RuntimeError,
        match="Repeated measured output changed for sequence bucket 2",
    ):
        _record_measured_output(regional_benchmark, 2, valid)


def test_same_size_wrong_output_shape_is_rejected(
    regional_benchmark: BaseBenchmark,
) -> None:
    wrong_shape = torch.arange(4, dtype=torch.float32).reshape(1, 1, 4)

    with pytest.raises(
        RuntimeError,
        match="Unexpected output shape for sequence bucket 2",
    ):
        _record_measured_output(regional_benchmark, 2, wrong_shape)


def test_identical_repeats_keep_first_output_and_full_schedule_order(
    regional_benchmark: BaseBenchmark,
) -> None:
    expected_by_shape = {
        2: torch.arange(4, dtype=torch.float32).reshape(1, 2, 2),
        3: torch.arange(6, dtype=torch.float32).reshape(1, 3, 2) + 20,
    }
    measured_schedule = [2, 3, 2, 3]
    for seq_len in measured_schedule:
        _record_measured_output(
            regional_benchmark,
            seq_len,
            expected_by_shape[seq_len].clone(),
        )

    regional_benchmark.capture_verification_payload()

    expected_output = torch.cat(
        [expected_by_shape[seq_len].reshape(-1) for seq_len in (2, 3)]
    )
    torch.testing.assert_close(
        regional_benchmark.get_verify_output(),
        expected_output,
        rtol=0,
        atol=0,
    )
    assert regional_benchmark.get_verify_inputs()["sequence_lengths"].tolist() == measured_schedule


def test_real_cpu_harness_rejects_an_earlier_wrong_measured_sample() -> None:
    result = BenchmarkHarness(config=_cpu_harness_config()).benchmark(
        _CpuRegionalLifecycleBenchmark(corrupt_first_sample=True)
    )

    assert any(
        "Repeated measured output changed for sequence bucket 2" in error
        for error in result.errors
    )


def test_real_cpu_harness_accepts_stable_repeated_outputs() -> None:
    result = BenchmarkHarness(config=_cpu_harness_config()).benchmark(
        _CpuRegionalLifecycleBenchmark(corrupt_first_sample=False)
    )

    assert not result.errors, result.errors
    assert result.timing.iterations == 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("benchmark_type", REGIONAL_BENCHMARKS)
def test_cuda_repeated_output_check_uses_owned_mixed_precision_snapshot(
    benchmark_type: Type[BaseBenchmark],
) -> None:
    benchmark = benchmark_type()
    benchmark.device = torch.device("cuda")
    benchmark.batch_size = 1
    benchmark.hidden = 2
    benchmark.sequence_schedule = [2]
    benchmark.inputs = {
        2: torch.arange(4, device="cuda", dtype=torch.bfloat16).reshape(1, 2, 2)
    }
    benchmark.model = torch.nn.Identity().cuda()
    benchmark._verify_output_buffer = torch.empty(4, device="cuda", dtype=torch.float32)
    benchmark._payload_dtype = torch.bfloat16

    wrong = torch.full((1, 2, 2), 7.0, device="cuda", dtype=torch.bfloat16)
    valid = benchmark.inputs[2].clone()
    _record_measured_output(benchmark, 2, wrong)

    with pytest.raises(
        RuntimeError,
        match="Repeated measured output changed for sequence bucket 2",
    ):
        _record_measured_output(benchmark, 2, valid)
