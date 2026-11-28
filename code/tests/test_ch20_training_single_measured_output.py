from __future__ import annotations

import inspect

import pytest
import torch
import torch.nn as nn

from ch20.baseline_training_single import (
    BaselineTrainingSingleBenchmark,
    SimpleModel as BaselineSimpleModel,
)
from ch20.optimized_training_single import (
    OptimizedTrainingSingleBenchmark,
    SimpleModel as OptimizedSimpleModel,
)


BENCHMARKS = (
    (BaselineTrainingSingleBenchmark, BaselineSimpleModel),
    (OptimizedTrainingSingleBenchmark, OptimizedSimpleModel),
)


def _configured_cpu_benchmark(benchmark_type, model_type, seed: int):
    torch.manual_seed(seed)
    benchmark = benchmark_type()
    benchmark.device = torch.device("cpu")
    benchmark.batch_size = 4
    benchmark.hidden_dim = 32
    benchmark.train_steps = 6
    benchmark._train_step_range = range(benchmark.train_steps)
    benchmark.model = model_type(hidden_dim=benchmark.hidden_dim).train()
    benchmark.inputs = torch.randn(benchmark.batch_size, benchmark.hidden_dim)
    benchmark.targets = torch.randn(benchmark.batch_size, benchmark.hidden_dim)
    benchmark.optimizer = torch.optim.AdamW(benchmark.model.parameters(), lr=0.01)
    benchmark.criterion = nn.MSELoss()
    benchmark._payload_parameter_count = sum(
        parameter.numel() for parameter in benchmark.model.parameters()
    )
    return benchmark


@pytest.mark.parametrize(("benchmark_type", "model_type"), BENCHMARKS)
def test_training_single_retains_complete_sixth_step_output_without_replay(
    benchmark_type,
    model_type,
) -> None:
    benchmark = _configured_cpu_benchmark(benchmark_type, model_type, seed=20261128)
    assert benchmark.model is not None
    initial_parameters = {
        name: parameter.detach().clone()
        for name, parameter in benchmark.model.named_parameters()
    }
    forward_calls = 0

    def count_forward(_module, _args, _result) -> None:
        nonlocal forward_calls
        forward_calls += 1

    hook = benchmark.model.register_forward_hook(count_forward)
    try:
        benchmark.benchmark_fn()
        assert forward_calls == 6
        assert benchmark.output is not None
        assert benchmark.loss is not None
        measured_predictions = benchmark.output.detach().clone()
        measured_loss = benchmark.loss.detach().clone()
        changed_parameter_names = {
            name
            for name, parameter in benchmark.model.named_parameters()
            if not torch.equal(parameter, initial_parameters[name])
        }
        assert {"fc1.weight", "fc2.weight"} <= changed_parameter_names

        benchmark.capture_verification_payload()
        assert forward_calls == 6

        verify_inputs = benchmark.get_verify_inputs()
        assert set(verify_inputs) == {"inputs", "targets"}
        assert verify_inputs["inputs"].data_ptr() == benchmark.inputs.data_ptr()
        assert verify_inputs["targets"].data_ptr() == benchmark.targets.data_ptr()

        verify_output = benchmark.get_verify_output()
        expected_parameters = {
            f"model.{name}": parameter.detach().clone()
            for name, parameter in benchmark.model.named_parameters()
        }
        expected_optimizer_states = {
            f"adamw.{name}.{state_name}": benchmark.optimizer.state[parameter][state_name]
            for name, parameter in benchmark.model.named_parameters()
            for state_name in ("step", "exp_avg", "exp_avg_sq")
        }
        assert set(verify_output) == {
            "predictions",
            "loss",
            *expected_parameters,
            *expected_optimizer_states,
        }
        assert verify_output["predictions"].shape == (
            benchmark.batch_size,
            benchmark.hidden_dim,
        )
        assert verify_output["predictions"].dtype is torch.float32
        assert torch.equal(verify_output["predictions"], measured_predictions)
        assert verify_output["loss"].shape == ()
        assert torch.equal(verify_output["loss"], measured_loss)
        for name, expected_parameter in expected_parameters.items():
            assert torch.equal(verify_output[name], expected_parameter), name
        for name, expected_state in expected_optimizer_states.items():
            assert torch.equal(verify_output[name], expected_state), name
        assert benchmark.get_output_tolerances()["adamw.fc2.bias.step"] == (0.0, 0.0)
        assert benchmark.get_output_tolerance() == (1e-2, 1e-2)
        assert benchmark.get_input_signature().parameter_count == sum(
            parameter.numel() for parameter in benchmark.model.parameters()
        )

        changed_output = benchmark.output.detach().clone()
        changed_output[-1, -1].add_(1)
        benchmark.output = changed_output
        benchmark.capture_verification_payload()
        assert (
            benchmark.get_verify_output()["predictions"][-1, -1]
            != verify_output["predictions"][-1, -1]
        )

        parameter_name = "model.fc2.weight"
        with torch.no_grad():
            benchmark.model.fc2.weight[-1, -1].add_(1)
        recaptured_output = benchmark.get_verify_output()
        assert recaptured_output[parameter_name][-1, -1] != verify_output[parameter_name][-1, -1]
    finally:
        hook.remove()
        benchmark.teardown()


@pytest.mark.parametrize(("benchmark_type", "_model_type"), BENCHMARKS)
def test_training_single_capture_routes_only_measured_tensors(
    benchmark_type,
    _model_type,
) -> None:
    benchmark_source = inspect.getsource(benchmark_type.benchmark_fn)
    capture_source = inspect.getsource(benchmark_type.capture_verification_payload)

    assert "for _ in self._train_step_range:" in benchmark_source
    assert "self.output = outputs" in benchmark_source
    assert "self.loss = loss" in benchmark_source
    assert "self.model(" not in capture_source
    assert "fc1.weight" not in capture_source
    assert "output=self.output" in capture_source
    assert 'inputs={"inputs": self.inputs, "targets": self.targets}' in capture_source


def test_training_single_uses_matched_ieee_adamw_with_compile_only() -> None:
    baseline_setup = inspect.getsource(BaselineTrainingSingleBenchmark.setup)
    optimized_setup = inspect.getsource(OptimizedTrainingSingleBenchmark.setup)
    baseline_config = BaselineTrainingSingleBenchmark().get_config()
    optimized_config = OptimizedTrainingSingleBenchmark().get_config()

    assert baseline_config.backend_policy == "fp32_strict"
    assert optimized_config.backend_policy == "fp32_strict"
    assert "torch.compile" not in baseline_setup
    assert 'torch.compile(base_model, mode="reduce-overhead")' in optimized_setup
    assert "torch.optim.AdamW(self.model.parameters(), lr=0.01)" in baseline_setup
    assert "torch.optim.AdamW(self.model.parameters(), lr=0.01)" in optimized_setup
    assert "fused=True" not in optimized_setup
    assert "allow_tf32" not in optimized_setup


class _CompiledLikeWrapper(nn.Module):
    def __init__(self, original_model: nn.Module) -> None:
        super().__init__()
        self._orig_mod = original_model

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self._orig_mod(inputs)


def test_training_single_parameter_keys_unwrap_the_original_model() -> None:
    benchmark = _configured_cpu_benchmark(
        OptimizedTrainingSingleBenchmark,
        OptimizedSimpleModel,
        seed=20261128,
    )
    try:
        benchmark.benchmark_fn()
        benchmark.capture_verification_payload()
        assert benchmark.model is not None
        benchmark.model = _CompiledLikeWrapper(benchmark.model)

        verify_output = benchmark.get_verify_output()

        assert "model.fc1.weight" in verify_output
        assert "model.fc2.weight" in verify_output
        assert not any("_orig_mod" in name for name in verify_output)
    finally:
        benchmark.teardown()
