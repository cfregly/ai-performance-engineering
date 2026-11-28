from __future__ import annotations

from dataclasses import replace

import pytest
import torch
import torch.nn as nn

from ch13 import optimized_precisionfp8 as tensorwise_module
from ch13 import optimized_precisionfp8_rowwise as rowwise_module
from ch13 import optimized_precisionfp8_rowwise_gw_hp as gw_hp_module
from ch13.baseline_precisionfp8 import BaselinePrecisionFP8Benchmark
from ch13.optimized_precisionfp8 import (
    OptimizedFP8Benchmark,
    _dequantize_fp8_training_output,
)
from ch13.optimized_precisionfp8_rowwise import OptimizedFP8RowwiseBenchmark
from ch13.optimized_precisionfp8_rowwise_gw_hp import (
    OptimizedFP8RowwiseGWHpBenchmark,
)

BENCHMARK_TYPES = (
    BaselinePrecisionFP8Benchmark,
    OptimizedFP8Benchmark,
    OptimizedFP8RowwiseBenchmark,
    OptimizedFP8RowwiseGWHpBenchmark,
)
OPTIMIZED_TYPES = (
    OptimizedFP8Benchmark,
    OptimizedFP8RowwiseBenchmark,
    OptimizedFP8RowwiseGWHpBenchmark,
)


class _Float8LikeOutput:
    def __init__(self, high_precision: torch.Tensor) -> None:
        self.high_precision = high_precision
        self.dequantized = False

    def to_original_precision(self) -> torch.Tensor:
        self.dequantized = True
        return self.high_precision


@pytest.mark.parametrize("benchmark_type", BENCHMARK_TYPES)
def test_fp8_capture_retains_complete_measured_output_and_live_fp16_data(
    benchmark_type,
) -> None:
    benchmark = benchmark_type()
    benchmark.inputs_fp16 = torch.arange(63, dtype=torch.float16).reshape(9, 7)
    benchmark.targets_fp16 = torch.arange(63, dtype=torch.float16).reshape(9, 7).neg()
    benchmark.output = torch.arange(63, dtype=torch.float16).reshape(9, 7).add(10)
    benchmark.loss = torch.tensor(1.25, dtype=torch.float32)
    benchmark.parameter_count = 0

    benchmark.capture_verification_payload()

    verify_inputs = benchmark.get_verify_inputs()
    assert set(verify_inputs) == {"input", "target"}
    assert verify_inputs["input"].data_ptr() == benchmark.inputs_fp16.data_ptr()
    assert verify_inputs["target"].data_ptr() == benchmark.targets_fp16.data_ptr()
    assert verify_inputs["input"].dtype is torch.float16
    assert verify_inputs["target"].dtype is torch.float16

    verify_output = benchmark.get_verify_output()
    assert set(verify_output) == {"predictions", "loss"}
    assert verify_output["predictions"].shape == (9, 7)
    assert verify_output["predictions"].dtype is torch.float16
    assert torch.equal(verify_output["predictions"], benchmark.output)
    assert verify_output["loss"].shape == ()
    assert verify_output["loss"].dtype is torch.float32
    assert torch.equal(verify_output["loss"], benchmark.loss)
    assert benchmark.get_output_tolerance() == (0.25, 2.0)

    changed_output = benchmark.output.clone()
    changed_output[-1, -1].add_(1)
    benchmark.output = changed_output
    benchmark.capture_verification_payload()
    assert benchmark.get_verify_output()["predictions"][-1, -1] != verify_output["predictions"][-1, -1]


@pytest.mark.parametrize("benchmark_type", OPTIMIZED_TYPES)
def test_optimized_payload_dequantizes_complete_measured_output_without_replay(
    benchmark_type,
) -> None:
    full_output = torch.arange(63, dtype=torch.float16).reshape(9, 7)
    subclass_output = _Float8LikeOutput(full_output)
    benchmark = benchmark_type()
    benchmark.inputs_fp16 = torch.randn(9, 7, dtype=torch.float16)
    benchmark.targets_fp16 = torch.randn(9, 7, dtype=torch.float16)
    benchmark.output = subclass_output
    benchmark.loss = torch.tensor(0.5, dtype=torch.float32)
    benchmark.parameter_count = 0

    with torch.inference_mode():
        benchmark.capture_verification_payload()

    assert subclass_output.dequantized is True
    assert type(benchmark.output) is torch.Tensor
    verify_output = benchmark.get_verify_output()
    assert torch.equal(verify_output["predictions"], full_output)
    assert verify_output["predictions"].dtype is torch.float16


@pytest.mark.parametrize(
    "recipe_name",
    ["TENSORWISE", "ROWWISE", "ROWWISE_WITH_GW_HP"],
)
def test_pinned_torchao_recipe_capture_is_sensitive_to_declared_input(
    recipe_name: str,
) -> None:
    torchao_config = pytest.importorskip("torchao.float8.config")
    torchao_utils = pytest.importorskip("torchao.float8.float8_linear_utils")

    config = torchao_config.Float8LinearConfig.from_recipe_name(
        getattr(torchao_config.Float8LinearRecipeName, recipe_name)
    )
    config = replace(config, emulate=True)
    linear = nn.Linear(16, 16, bias=False).half()
    with torch.no_grad():
        linear.weight.copy_(torch.eye(16, dtype=torch.float16))
    model = torchao_utils.convert_to_float8_training(
        nn.Sequential(linear),
        config=config,
    )
    verify_input = torch.linspace(0.125, 2.0, 8 * 16).reshape(8, 16)

    with torch.inference_mode(False), torch.no_grad():
        first_raw_output = model(verify_input.half())
        first_output = _dequantize_fp8_training_output(first_raw_output).clone()
        verify_input.add_(0.5)
        second_raw_output = model(verify_input.half())
        second_output = _dequantize_fp8_training_output(second_raw_output).clone()

    assert type(first_output) is torch.Tensor
    assert first_output.shape == (8, 16)
    assert torch.isfinite(first_output).all()
    assert torch.isfinite(second_output).all()
    assert not torch.equal(first_output, second_output)


def _small_seeded_run(benchmark_type, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    benchmark = benchmark_type()
    benchmark._device = torch.device("cpu")
    benchmark.batch_size = 4
    benchmark.hidden_dim = 16
    torch.manual_seed(seed)
    try:
        benchmark.setup()
        benchmark.benchmark_fn()
        benchmark.capture_verification_payload()
        output = benchmark.get_verify_output()
        return (
            benchmark.get_verify_inputs()["input"].clone(),
            output["predictions"],
        )
    finally:
        benchmark.teardown()


def test_baseline_setup_respects_external_verification_seed() -> None:
    first_input, first_output = _small_seeded_run(
        BaselinePrecisionFP8Benchmark,
        42,
    )
    second_input, second_output = _small_seeded_run(
        BaselinePrecisionFP8Benchmark,
        1042,
    )

    assert not torch.equal(first_input, second_input)
    assert not torch.equal(first_output, second_output)


@pytest.mark.parametrize(
    ("module", "benchmark_type"),
    [
        (tensorwise_module, OptimizedFP8Benchmark),
        (rowwise_module, OptimizedFP8RowwiseBenchmark),
        (gw_hp_module, OptimizedFP8RowwiseGWHpBenchmark),
    ],
)
def test_pinned_torchao_setup_respects_external_verification_seed(
    monkeypatch,
    module,
    benchmark_type,
) -> None:
    torchao_config = pytest.importorskip("torchao.float8.config")
    pytest.importorskip("torchao.float8.float8_linear_utils")

    class _EmulatedConfigFactory:
        @staticmethod
        def from_recipe_name(recipe):
            config = torchao_config.Float8LinearConfig.from_recipe_name(recipe)
            return replace(config, emulate=True)

    monkeypatch.setattr(module, "Float8LinearConfig", _EmulatedConfigFactory)

    baseline_input, baseline_output = _small_seeded_run(
        BaselinePrecisionFP8Benchmark,
        42,
    )
    first_input, first_output = _small_seeded_run(benchmark_type, 42)
    second_input, second_output = _small_seeded_run(benchmark_type, 1042)

    torch.testing.assert_close(first_input, baseline_input, rtol=0, atol=0)
    torch.testing.assert_close(first_output, baseline_output, rtol=0.25, atol=2.0)
    assert not torch.equal(first_input, second_input)
    assert not torch.equal(first_output, second_output)
