from __future__ import annotations

import inspect
import os
import subprocess
import sys
from pathlib import Path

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
from ch20.training_single_verification import snapshot_seeded_parameters
from core.benchmark.verification import hash_verification_inputs
from core.benchmark.verified_comparison import VerifiedComparisonError, require_matching_python_inputs
from core.benchmark.verify_runner import VerifyConfig, VerifyRunner
from core.utils.python_entrypoints import build_repo_python_env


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
    benchmark._seeded_parameters = snapshot_seeded_parameters(benchmark.model)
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
        benchmark.prepare_timed_iteration()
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
        expected_weights = {f"model.{name}" for name in initial_parameters}
        assert set(verify_inputs) == {"inputs", "targets", *expected_weights}
        assert verify_inputs["inputs"].data_ptr() == benchmark.inputs.data_ptr()
        assert verify_inputs["targets"].data_ptr() == benchmark.targets.data_ptr()
        for name, parameter in initial_parameters.items():
            assert torch.equal(verify_inputs[f"model.{name}"], parameter), name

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
    assert 'inputs={"inputs": self.inputs, "targets": self.targets, **self._measured_start}' in capture_source
    assert "snapshot_training_inputs" not in benchmark_source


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
        benchmark.model = _CompiledLikeWrapper(benchmark.model)
        benchmark.prepare_timed_iteration()
        benchmark.benchmark_fn()
        benchmark.capture_verification_payload()

        verify_inputs = benchmark.get_verify_inputs()
        verify_output = benchmark.get_verify_output()

        assert "model.fc1.weight" in verify_inputs
        assert "model.fc2.weight" in verify_inputs
        assert not any("_orig_mod" in name for name in verify_inputs)
        assert "model.fc1.weight" in verify_output
        assert "model.fc2.weight" in verify_output
        assert not any("_orig_mod" in name for name in verify_output)
    finally:
        benchmark.teardown()


def test_training_single_jitter_restarts_the_measured_trajectory(tmp_path: Path) -> None:
    benchmark = BaselineTrainingSingleBenchmark()
    benchmark.device = torch.device("cpu")
    benchmark.batch_size = 4
    benchmark.hidden_dim = 32
    runner = VerifyRunner(cache_dir=tmp_path, persist_golden=False)

    passed, reason = runner._run_live_jitter_check(benchmark, VerifyConfig(seed=20261128))

    assert passed
    assert reason is None
    assert not any(name.startswith("adamw.") for name in benchmark.get_verify_inputs())


@pytest.mark.parametrize("changed_input", [None, "model.fc1.weight", "adamw.fc1.weight.exp_avg"])
def test_training_single_restores_seeded_start_and_catches_witness_corruption(
    changed_input: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    cpu_compile = torch.compile
    monkeypatch.setattr(torch, "compile", lambda model, **_kwargs: cpu_compile(model, backend="aot_eager"))
    baseline = BaselineTrainingSingleBenchmark()
    optimized = OptimizedTrainingSingleBenchmark()
    try:
        for benchmark in (baseline, optimized):
            torch.manual_seed(20261128)
            benchmark.device = torch.device("cpu")
            benchmark.batch_size = 4
            benchmark.hidden_dim = 32
            benchmark.setup()
            # A zero input makes the first layer's weights invisible to the predictions.
            benchmark.inputs.zero_()
            benchmark.benchmark_fn()
            model = getattr(benchmark.model, "_orig_mod", benchmark.model)
            parameter = model.fc1.weight
            adamw = benchmark.optimizer.state[parameter]
            parameter_pointer = parameter.data_ptr()
            state_pointers = {
                name: value.data_ptr()
                for name, value in adamw.items()
            }
            benchmark.prepare_timed_iteration()
            assert parameter.data_ptr() == parameter_pointer
            assert {
                name: value.data_ptr()
                for name, value in adamw.items()
            } == state_pointers
            assert benchmark._measured_start is not None
            torch.testing.assert_close(
                parameter,
                benchmark._seeded_parameters["fc1.weight"],
                rtol=0.0,
                atol=0.0,
            )
            for value in adamw.values():
                assert torch.count_nonzero(value).item() == 0
            if benchmark is optimized:
                with torch.no_grad():
                    if changed_input == "model.fc1.weight":
                        parameter[0, 0].add_(1)
                        benchmark._measured_start[changed_input][0, 0].add_(1)
                    elif changed_input == "adamw.fc1.weight.exp_avg":
                        adamw["exp_avg"][0, 0].add_(1)
                        benchmark._measured_start[changed_input][0, 0].add_(1)
            starting_weight = parameter.detach().clone()
            starting_moments = {name: value.clone() for name, value in adamw.items()}
            for _ in range(2):
                benchmark.prepare_timed_iteration()
                benchmark.benchmark_fn()
            benchmark.capture_verification_payload()
            inputs = benchmark.get_verify_inputs()
            assert inputs["model.fc1.weight"].data_ptr() != parameter.data_ptr()
            torch.testing.assert_close(inputs["model.fc1.weight"], starting_weight, rtol=0.0, atol=0.0)
            for name, value in starting_moments.items():
                torch.testing.assert_close(inputs[f"adamw.fc1.weight.{name}"], value, rtol=0.0, atol=0.0)
            assert inputs["adamw.fc1.weight.step"].item() == 0
            assert adamw["step"].item() == 2 * benchmark.train_steps
            benchmark._verification_input_hashes = hash_verification_inputs(inputs)

        baseline_output = baseline.get_verify_output()
        optimized_output = optimized.get_verify_output()
        for name in ("predictions", "loss"):
            torch.testing.assert_close(optimized_output[name], baseline_output[name], rtol=0.0, atol=0.0)
        if changed_input is None:
            assert require_matching_python_inputs(baseline, optimized)["input_values_match"] is True
        else:
            with pytest.raises(VerifiedComparisonError) as error:
                require_matching_python_inputs(baseline, optimized)
            assert error.value.code == "input_values_mismatch"
            assert error.value.evidence["mismatched_inputs"] == [changed_input]
    finally:
        baseline.teardown()
        optimized.teardown()


def _check_real_cpu_inductor_training_start() -> None:
    baseline = BaselineTrainingSingleBenchmark()
    optimized = OptimizedTrainingSingleBenchmark()
    try:
        for benchmark in (baseline, optimized):
            torch.manual_seed(42)
            benchmark.device = torch.device("cpu")
            benchmark.batch_size = 32
            benchmark.hidden_dim = 64
            benchmark.setup()
            for _ in range(benchmark.get_config().warmup):
                benchmark.benchmark_fn()
            model = getattr(benchmark.model, "_orig_mod", benchmark.model)
            assert {
                benchmark.optimizer.state[parameter]["step"].item()
                for parameter in model.parameters()
            } == {60}
            parameter_pointers = {
                name: parameter.data_ptr()
                for name, parameter in model.named_parameters()
            }
            state_pointers = {
                (name, state_name): tensor.data_ptr()
                for name, parameter in model.named_parameters()
                for state_name, tensor in benchmark.optimizer.state[parameter].items()
            }

            benchmark.prepare_timed_iteration()

            assert parameter_pointers == {
                name: parameter.data_ptr()
                for name, parameter in model.named_parameters()
            }
            assert state_pointers == {
                (name, state_name): tensor.data_ptr()
                for name, parameter in model.named_parameters()
                for state_name, tensor in benchmark.optimizer.state[parameter].items()
            }
            benchmark.benchmark_fn()
            benchmark.capture_verification_payload()
            benchmark._verification_input_hashes = hash_verification_inputs(
                benchmark.get_verify_inputs()
            )

        assert baseline._measured_start is not None
        assert optimized._measured_start is not None
        assert baseline._measured_start.keys() == optimized._measured_start.keys()
        for name in baseline._measured_start:
            torch.testing.assert_close(
                baseline._measured_start[name],
                optimized._measured_start[name],
                rtol=0.0,
                atol=0.0,
            )
            if name.startswith("adamw."):
                assert torch.count_nonzero(baseline._measured_start[name]).item() == 0
        assert require_matching_python_inputs(baseline, optimized)["input_values_match"] is True
    finally:
        baseline.teardown()
        optimized.teardown()


def test_training_single_real_cpu_inductor_restores_equal_first_measured_state(tmp_path: Path) -> None:
    # Keep compiler configuration and precompiled headers isolated from other tests.
    repo_code = Path(__file__).resolve().parents[1]
    env = build_repo_python_env(repo_code, base_env={
        **os.environ,
        "TORCHINDUCTOR_CACHE_DIR": str(tmp_path / "inductor"),
    })
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from tests.test_ch20_training_single_measured_output import "
            "_check_real_cpu_inductor_training_start; _check_real_cpu_inductor_training_start()",
        ],
        cwd=repo_code,
        env=env,
        check=True,
    )
