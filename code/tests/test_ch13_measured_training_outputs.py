from __future__ import annotations

import inspect
from contextlib import nullcontext

import pytest
import torch
import torch.nn as nn

from ch13.baseline_training_speed import BaselineTrainingSpeedBenchmark
from ch13.baseline_training_standard import BaselineTrainingBenchmark
from ch13.optimized_training_speed import OptimizedTrainingSpeedBenchmark
from ch13.optimized_training_standard import OptimizedTrainingBenchmark
from ch13.training_speed_common import TrainingSpeedConfig


TRAINING_BENCHMARK_TYPES = (
    BaselineTrainingSpeedBenchmark,
    OptimizedTrainingSpeedBenchmark,
    BaselineTrainingBenchmark,
    OptimizedTrainingBenchmark,
)


class _CountingTokenModel(nn.Module):
    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        weight = torch.linspace(-0.5, 0.5, vocab_size * vocab_size).reshape(
            vocab_size,
            vocab_size,
        )
        self.weight = nn.Parameter(weight)
        self.forward_calls = 0

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        self.forward_calls += 1
        return torch.nn.functional.embedding(input_ids, self.weight)


@pytest.mark.parametrize("benchmark_type", TRAINING_BENCHMARK_TYPES)
def test_training_capture_retains_complete_measured_predictions_loss_and_data(
    benchmark_type,
) -> None:
    benchmark = benchmark_type()
    batch_size = 2
    seq_len = 3
    vocab_size = 5
    if isinstance(benchmark, BaselineTrainingSpeedBenchmark):
        benchmark.cfg = TrainingSpeedConfig(
            hidden_dim=8,
            num_layers=1,
            num_heads=1,
            seq_len=seq_len,
            batch_size=batch_size,
            vocab_size=vocab_size,
        )
        prediction_dtype = torch.bfloat16
        expected_tolerance = (0.2, 2.0)
    else:
        benchmark.batch_size = batch_size
        benchmark.seq_len = seq_len
        benchmark.vocab_size = vocab_size
        prediction_dtype = torch.float32
        expected_tolerance = (0.5, 10.0)

    benchmark.input_ids = torch.tensor([[0, 1, 2], [2, 3, 4]], dtype=torch.long)
    benchmark.targets = torch.tensor([[1, 2, 3], [3, 4, 0]], dtype=torch.long)
    benchmark.output = torch.arange(
        batch_size * seq_len * vocab_size,
        dtype=prediction_dtype,
    ).reshape(batch_size, seq_len, vocab_size)
    benchmark.loss = torch.tensor(1.75, dtype=torch.float32)
    benchmark.parameter_count = 0

    benchmark.capture_verification_payload()

    verify_inputs = benchmark.get_verify_inputs()
    assert set(verify_inputs) == {"input_ids", "targets"}
    assert verify_inputs["input_ids"].data_ptr() == benchmark.input_ids.data_ptr()
    assert verify_inputs["targets"].data_ptr() == benchmark.targets.data_ptr()
    assert torch.equal(verify_inputs["input_ids"], benchmark.input_ids)
    assert torch.equal(verify_inputs["targets"], benchmark.targets)

    verify_output = benchmark.get_verify_output()
    assert set(verify_output) == {"predictions", "loss"}
    assert verify_output["predictions"].shape == (batch_size, seq_len, vocab_size)
    assert verify_output["predictions"].dtype is prediction_dtype
    assert torch.equal(verify_output["predictions"], benchmark.output)
    assert verify_output["loss"].shape == ()
    assert verify_output["loss"].dtype is torch.float32
    assert torch.equal(verify_output["loss"], benchmark.loss)
    assert benchmark.get_output_tolerance() == expected_tolerance

    changed_output = benchmark.output.clone()
    changed_output[-1, -1, -1].add_(1)
    benchmark.output = changed_output
    benchmark.capture_verification_payload()
    assert (
        benchmark.get_verify_output()["predictions"][-1, -1, -1]
        != verify_output["predictions"][-1, -1, -1]
    )


@pytest.mark.parametrize(
    "benchmark_type",
    [BaselineTrainingBenchmark, OptimizedTrainingBenchmark],
)
def test_standard_training_capture_does_not_replay_model_forward(benchmark_type) -> None:
    source = inspect.getsource(benchmark_type.capture_verification_payload)

    assert "self.model(" not in source
    assert "verify_logits" not in source
    assert "output_slice" not in source
    assert 'inputs={"input_ids": self.input_ids, "targets": self.targets}' in source
    assert "output=self.output" in source


def test_training_speed_graph_publishes_replay_owned_output() -> None:
    source = inspect.getsource(OptimizedTrainingSpeedBenchmark)

    assert "self._graph_output, self._graph_loss = self._train_step(" in source
    assert "self.output = self._graph_output" in source
    assert "self.loss = self._graph_loss" in source
    assert "self.output = None" in source


@pytest.mark.parametrize(
    "benchmark_type",
    [BaselineTrainingBenchmark, OptimizedTrainingBenchmark],
)
def test_standard_capture_reuses_the_actual_training_forward(benchmark_type) -> None:
    benchmark = benchmark_type()
    benchmark._device = torch.device("cpu")
    benchmark.batch_size = 2
    benchmark.seq_len = 3
    benchmark.vocab_size = 5
    benchmark.model = _CountingTokenModel(benchmark.vocab_size)
    benchmark.input_ids = torch.tensor([[0, 1, 2], [2, 3, 4]], dtype=torch.long)
    benchmark.targets = torch.tensor([[1, 2, 3], [3, 4, 0]], dtype=torch.long)
    benchmark._targets_flat = benchmark.targets.view(-1)
    benchmark.optimizer = torch.optim.AdamW(benchmark.model.parameters(), lr=1e-4)
    benchmark.criterion = nn.CrossEntropyLoss()
    benchmark.parameter_count = sum(parameter.numel() for parameter in benchmark.model.parameters())

    benchmark.benchmark_fn()
    measured_predictions = benchmark.output.detach().clone()
    measured_loss = benchmark.loss.detach().clone()
    assert benchmark.model.forward_calls == 1

    benchmark.capture_verification_payload()
    verify_output = benchmark.get_verify_output()

    assert benchmark.model.forward_calls == 1
    assert torch.equal(verify_output["predictions"], measured_predictions)
    assert torch.equal(verify_output["loss"], measured_loss)
def test_eager_speed_capture_reuses_the_actual_training_forward(monkeypatch) -> None:
    benchmark = BaselineTrainingSpeedBenchmark()
    benchmark._device = torch.device("cpu")
    benchmark.cfg = TrainingSpeedConfig(
        hidden_dim=8,
        num_layers=1,
        num_heads=1,
        seq_len=3,
        batch_size=2,
        vocab_size=5,
    )
    benchmark.model = _CountingTokenModel(benchmark.cfg.vocab_size)
    benchmark.input_ids = torch.tensor([[0, 1, 2], [2, 3, 4]], dtype=torch.long)
    benchmark.targets = torch.tensor([[1, 2, 3], [3, 4, 0]], dtype=torch.long)
    benchmark.targets_flat = benchmark.targets.view(-1)
    benchmark.optimizer = torch.optim.SGD(benchmark.model.parameters(), lr=1e-2)
    benchmark.criterion = nn.CrossEntropyLoss()
    benchmark.parameter_count = sum(parameter.numel() for parameter in benchmark.model.parameters())
    monkeypatch.setattr(torch, "autocast", lambda **_kwargs: nullcontext())

    benchmark.benchmark_fn()
    measured_predictions = benchmark.output.detach().clone()
    measured_loss = benchmark.loss.detach().clone()
    assert benchmark.model.forward_calls == 1

    benchmark.capture_verification_payload()
    verify_output = benchmark.get_verify_output()

    assert benchmark.model.forward_calls == 1
    assert torch.equal(verify_output["predictions"], measured_predictions)
    assert torch.equal(verify_output["loss"], measured_loss)
    # These tensors came from the measured forward, not a verification replay.
