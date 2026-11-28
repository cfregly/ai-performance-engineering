from __future__ import annotations

import inspect

import pytest
import torch

from ch13.autograd_standard_common import (
    allocate_autograd_standard_state,
    snapshot_autograd_standard_boundary,
)
from ch13.baseline_autograd_standard import (
    BaselineAutogradStandardBenchmark,
    SimpleModel as BaselineSimpleModel,
)
from ch13.optimized_autograd_standard import (
    OptimizedAutogradCompiledBenchmark,
    SimpleModel as OptimizedSimpleModel,
)
from core.benchmark.verification import hash_verification_inputs
from core.benchmark.verify_runner import VerifyRunner


AUTOGRAD_STANDARD_TYPES = (
    BaselineAutogradStandardBenchmark,
    OptimizedAutogradCompiledBenchmark,
)


def _configured_cpu_benchmark(benchmark_type):
    torch.manual_seed(20261128)
    benchmark = benchmark_type()
    benchmark._device = torch.device("cpu")
    benchmark.batch_size = 2
    benchmark.hidden_dim = 4
    model_type = (
        BaselineSimpleModel
        if benchmark_type is BaselineAutogradStandardBenchmark
        else OptimizedSimpleModel
    )
    benchmark.model = model_type(hidden_dim=benchmark.hidden_dim).train()
    benchmark.inputs = torch.arange(8, dtype=torch.float32).reshape(2, 4) / 8
    benchmark.targets = torch.arange(8, dtype=torch.float32).reshape(2, 4) / 5
    benchmark.output_buffer = torch.empty_like(benchmark.inputs)
    benchmark.loss_buffer = torch.empty((), dtype=torch.float32)
    benchmark._verify_output_buffer = torch.empty_like(benchmark.inputs)
    benchmark.optimizer = torch.optim.SGD(benchmark.model.parameters(), lr=0.01)
    benchmark.criterion = torch.nn.MSELoss()
    benchmark._training_state = allocate_autograd_standard_state(benchmark.model)
    return benchmark


def _run_measured_cpu_step(benchmark) -> None:
    assert benchmark.model is not None
    assert benchmark.inputs is not None
    assert benchmark.targets is not None
    assert benchmark.output_buffer is not None
    assert benchmark._training_state is not None

    if isinstance(benchmark, BaselineAutogradStandardBenchmark):
        benchmark.prepare_timed_iteration()
    else:
        benchmark.output_buffer.fill_(float("nan"))
        snapshot_autograd_standard_boundary(benchmark.model, benchmark._training_state)
        benchmark._training_boundary_ready = True
    benchmark._train_step(
        benchmark.inputs,
        benchmark.targets,
        capture_output=True,
    )
    benchmark.output = benchmark.output_buffer
    benchmark.loss = benchmark.loss_buffer
    benchmark.capture_verification_payload()


@pytest.mark.parametrize("benchmark_type", AUTOGRAD_STANDARD_TYPES)
def test_autograd_standard_binds_boundary_state_and_full_training_result(
    benchmark_type,
) -> None:
    benchmark = _configured_cpu_benchmark(benchmark_type)

    _run_measured_cpu_step(benchmark)

    verify_inputs = benchmark.get_verify_inputs()
    verify_output = benchmark.get_verify_output()
    assert set(verify_inputs) == {
        "input",
        "targets",
        "initial_parameter.fc1.weight",
        "initial_parameter.fc1.bias",
        "initial_parameter.fc2.weight",
        "initial_parameter.fc2.bias",
    }
    assert verify_inputs["input"].data_ptr() == benchmark.inputs.data_ptr()
    assert verify_inputs["targets"].data_ptr() == benchmark.targets.data_ptr()
    assert set(verify_output) == {
        "predictions",
        "loss",
        "updated_parameter.fc1.weight",
        "updated_parameter.fc1.bias",
        "updated_parameter.fc2.weight",
        "updated_parameter.fc2.bias",
        "gradient.fc1.weight",
        "gradient.fc1.bias",
        "gradient.fc2.weight",
        "gradient.fc2.bias",
    }
    assert torch.isfinite(verify_output["predictions"]).all()
    assert verify_output["predictions"].dtype == torch.float32
    assert torch.isfinite(verify_output["loss"]).all()
    assert any(
        not torch.equal(
            verify_inputs[f"initial_parameter.{name}"],
            verify_output[f"updated_parameter.{name}"],
        )
        for name, _ in benchmark.model.named_parameters()
    )
    assert benchmark.get_output_tolerance() == (0.0, 0.0)
    with pytest.raises(RuntimeError, match="prepare_timed_iteration"):
        benchmark.capture_verification_payload()


@pytest.mark.parametrize("benchmark_type", AUTOGRAD_STANDARD_TYPES)
def test_autograd_standard_rejects_a_missing_optimizer_update(benchmark_type) -> None:
    benchmark = _configured_cpu_benchmark(benchmark_type)
    assert benchmark.model is not None
    assert benchmark.inputs is not None
    assert benchmark.targets is not None
    assert benchmark.output_buffer is not None
    assert benchmark.optimizer is not None
    assert benchmark.criterion is not None
    assert benchmark._training_state is not None

    snapshot_autograd_standard_boundary(benchmark.model, benchmark._training_state)
    benchmark._training_boundary_ready = True
    benchmark.optimizer.zero_grad(set_to_none=False)
    predictions = benchmark.model(benchmark.inputs)
    benchmark.output_buffer.copy_(predictions)
    benchmark.output = benchmark.output_buffer
    loss = benchmark.criterion(predictions, benchmark.targets)
    benchmark.loss = loss.detach()
    loss.backward()

    with pytest.raises(RuntimeError, match="does not match its gradient"):
        benchmark.capture_verification_payload()


def test_optimized_autograd_standard_rejects_a_noop_graph_replay() -> None:
    benchmark = _configured_cpu_benchmark(OptimizedAutogradCompiledBenchmark)
    assert benchmark.model is not None
    assert benchmark.output_buffer is not None
    assert benchmark._training_state is not None

    snapshot_autograd_standard_boundary(benchmark.model, benchmark._training_state)
    benchmark._training_boundary_ready = True
    benchmark.output_buffer.fill_(float("nan"))
    benchmark.output = benchmark.output_buffer
    benchmark.loss = torch.tensor(float("nan"))

    with pytest.raises(RuntimeError, match="stale or non-finite logits"):
        benchmark.capture_verification_payload()


def test_autograd_standard_boundary_receipt_detects_an_earlier_noop_step() -> None:
    baseline = _configured_cpu_benchmark(BaselineAutogradStandardBenchmark)
    optimized = _configured_cpu_benchmark(OptimizedAutogradCompiledBenchmark)

    _run_measured_cpu_step(baseline)
    _run_measured_cpu_step(baseline)
    _run_measured_cpu_step(optimized)

    baseline_hashes = hash_verification_inputs(baseline.get_verify_inputs())
    optimized_hashes = hash_verification_inputs(optimized.get_verify_inputs())
    assert baseline_hashes["input"] == optimized_hashes["input"]
    assert baseline_hashes["targets"] == optimized_hashes["targets"]
    assert any(
        baseline_hashes[name] != optimized_hashes[name]
        for name in baseline_hashes
        if name.startswith("initial_parameter.")
    )


@pytest.mark.parametrize("benchmark_type", AUTOGRAD_STANDARD_TYPES)
def test_autograd_standard_receipt_distinguishes_a_later_input_change(
    benchmark_type,
) -> None:
    benchmark = _configured_cpu_benchmark(benchmark_type)
    _run_measured_cpu_step(benchmark)
    first_hashes = hash_verification_inputs(benchmark.get_verify_inputs())

    assert benchmark.inputs is not None
    benchmark.inputs[-1, -1].add_(0.5)
    _run_measured_cpu_step(benchmark)
    changed_hashes = hash_verification_inputs(benchmark.get_verify_inputs())

    assert first_hashes["input"] != changed_hashes["input"]
    assert first_hashes["targets"] == changed_hashes["targets"]


def test_optimized_autograd_standard_poison_and_snapshot_use_capture_stream() -> None:
    source = inspect.getsource(
        OptimizedAutogradCompiledBenchmark.prepare_timed_iteration
    )

    assert "with torch.no_grad(), torch.cuda.stream(self.capture_stream):" in source
    assert 'self.output_buffer.fill_(float("nan"))' in source
    assert 'self.loss_buffer.fill_(float("nan"))' in source
    assert "snapshot_autograd_standard_boundary(self.model, self._training_state)" in source
    assert "self.capture_stream.synchronize()" in source


@pytest.mark.skipif(
    not torch.cuda.is_available() or "B200" not in torch.cuda.get_device_name(0),
    reason="requires one B200 for eager-versus-CUDA-graph full-state verification",
)
def test_autograd_standard_b200_full_state_and_noop_replay_probe() -> None:
    baseline = BaselineAutogradStandardBenchmark()
    optimized = OptimizedAutogradCompiledBenchmark()
    try:
        torch.manual_seed(20261128)
        baseline.setup()
        torch.manual_seed(20261128)
        optimized.setup()

        baseline.prepare_timed_iteration()
        optimized.prepare_timed_iteration()
        baseline.benchmark_fn()
        optimized.benchmark_fn()
        baseline.capture_verification_payload()
        optimized.capture_verification_payload()

        assert hash_verification_inputs(
            baseline.get_verify_inputs()
        ) == hash_verification_inputs(optimized.get_verify_inputs())
        comparison = VerifyRunner().compare_perf_outputs(
            baseline.get_verify_output(),
            optimized.get_verify_output(),
            (0.0, 0.0),
        )
        assert comparison.passed, comparison.to_dict()

        class _NoopGraph:
            @staticmethod
            def replay() -> None:
                return None

        optimized.prepare_timed_iteration()
        optimized.graph = _NoopGraph()  # type: ignore[assignment]
        optimized.benchmark_fn()
        with pytest.raises(RuntimeError, match="stale or non-finite logits"):
            optimized.capture_verification_payload()
    finally:
        baseline.teardown()
        optimized.teardown()
