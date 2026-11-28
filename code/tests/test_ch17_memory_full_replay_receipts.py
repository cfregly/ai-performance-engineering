"""Full-corpus and replay-destination receipts for Chapter 17 memory."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from ch17.baseline_memory import BaselineMemoryBenchmark
from ch17.memory_common import (
    build_memory_verification_inputs,
    poison_replay_outputs,
    require_complete_replay_outputs,
)
from ch17.optimized_memory import BufferedGeluMlp, OptimizedMemoryBenchmark
from core.benchmark.verification import hash_verification_inputs


REPETITIONS = 4
BATCH_SIZE = 3
INPUT_DIM = 8
HIDDEN_DIM = 12


def _baseline_model() -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(INPUT_DIM, HIDDEN_DIM),
        nn.GELU(),
        nn.Linear(HIDDEN_DIM, HIDDEN_DIM),
        nn.GELU(),
        nn.Linear(HIDDEN_DIM, INPUT_DIM),
    ).eval()


def _baseline_corpus() -> list[torch.Tensor]:
    return [
        torch.randint(
            0,
            256,
            (BATCH_SIZE, INPUT_DIM),
            dtype=torch.uint8,
        )
        for _ in range(REPETITIONS)
    ]


def _optimized_corpus() -> tuple[torch.Tensor, ...]:
    corpus = torch.empty(
        (REPETITIONS, BATCH_SIZE, INPUT_DIM),
        dtype=torch.uint8,
    )
    corpus.random_(0, 256)
    return tuple(corpus.unbind(0))


def _transform(raw_batch: torch.Tensor) -> torch.Tensor:
    transformed = raw_batch.float()
    transformed.mul_(1.0 / 255.0)
    transformed.add_(-0.5)
    transformed.mul_(2.0)
    transformed.tanh_()
    return transformed


def test_ch17_memory_cpu_control_matches_full_corpus_parameters_and_outputs() -> None:
    torch.manual_seed(42)
    baseline_model = _baseline_model()
    baseline_batches = _baseline_corpus()

    torch.manual_seed(42)
    optimized_model = BufferedGeluMlp(INPUT_DIM, HIDDEN_DIM).eval()
    optimized_model.cache_weight_views()
    optimized_batches = _optimized_corpus()

    baseline_inputs = build_memory_verification_inputs(baseline_batches, baseline_model)
    optimized_inputs = build_memory_verification_inputs(optimized_batches, optimized_model)
    assert hash_verification_inputs(baseline_inputs) == hash_verification_inputs(optimized_inputs)
    assert len([name for name in baseline_inputs if name.startswith("raw_batch_")]) == REPETITIONS
    assert len([name for name in baseline_inputs if name.startswith("model_parameter_")]) == 6

    optimized_outputs = torch.empty(REPETITIONS, BATCH_SIZE, INPUT_DIM)
    poison_replay_outputs(optimized_outputs)
    baseline_outputs = []
    with torch.inference_mode():
        for index, (baseline_batch, optimized_batch) in enumerate(
            zip(baseline_batches, optimized_batches, strict=True)
        ):
            baseline_outputs.append(baseline_model(_transform(baseline_batch)))
            optimized_model.forward_into(
                _transform(optimized_batch),
                optimized_outputs[index],
            )

    require_complete_replay_outputs(optimized_outputs, REPETITIONS)
    torch.testing.assert_close(
        torch.stack(baseline_outputs),
        optimized_outputs,
        rtol=1e-4,
        atol=1e-5,
    )


def test_ch17_memory_receipt_rejects_a_changed_later_batch() -> None:
    torch.manual_seed(42)
    baseline_model = _baseline_model()
    baseline_batches = _baseline_corpus()

    torch.manual_seed(42)
    optimized_model = BufferedGeluMlp(INPUT_DIM, HIDDEN_DIM).eval()
    optimized_batches = _optimized_corpus()
    optimized_batches[2][0, 0] ^= 1

    baseline_hashes = hash_verification_inputs(
        build_memory_verification_inputs(baseline_batches, baseline_model)
    )
    optimized_hashes = hash_verification_inputs(
        build_memory_verification_inputs(optimized_batches, optimized_model)
    )

    assert baseline_hashes["raw_batch_000"] == optimized_hashes["raw_batch_000"]
    assert baseline_hashes["raw_batch_002"] != optimized_hashes["raw_batch_002"]
    assert baseline_hashes != optimized_hashes


def test_ch17_memory_poison_rejects_a_missing_later_replay_write() -> None:
    outputs = torch.empty(REPETITIONS, BATCH_SIZE, INPUT_DIM)
    benchmark = OptimizedMemoryBenchmark()
    benchmark._device = torch.device("cpu")
    benchmark.graph_output = outputs
    benchmark.prepare_timed_iteration()
    assert bool(torch.isnan(outputs).all())
    outputs[:-1].zero_()

    with pytest.raises(RuntimeError, match=r"output slots \[3\]"):
        require_complete_replay_outputs(outputs, REPETITIONS)

    outputs[-1].zero_()
    require_complete_replay_outputs(outputs, REPETITIONS)


def test_ch17_baseline_cpu_path_captures_every_measured_output() -> None:
    benchmark = BaselineMemoryBenchmark()
    benchmark._device = torch.device("cpu")
    benchmark.batch_size = BATCH_SIZE
    benchmark.input_dim = INPUT_DIM
    benchmark.hidden_dim = HIDDEN_DIM
    benchmark.repetitions = REPETITIONS
    try:
        benchmark.setup()
        benchmark.benchmark_fn()
        benchmark.prepare_timed_iteration()
        benchmark.benchmark_fn()
        benchmark.capture_verification_payload()

        assert tuple(benchmark.get_verify_output().shape) == (
            REPETITIONS,
            BATCH_SIZE,
            INPUT_DIM,
        )
        inputs = benchmark.get_verify_inputs()
        assert len([name for name in inputs if name.startswith("raw_batch_")]) == REPETITIONS
        assert len([name for name in inputs if name.startswith("model_parameter_")]) == 6
    finally:
        if benchmark.model is not None:
            benchmark.teardown()
