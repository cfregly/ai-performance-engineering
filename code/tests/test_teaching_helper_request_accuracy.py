from __future__ import annotations

import sys

import pytest
import torch

from ch13 import memory_profiling
from ch20 import ai_kernel_generator as generator


def test_cpu_benchmark_preserves_requested_sequence_length_and_repetitions(
    monkeypatch, capsys
) -> None:
    monkeypatch.setattr(generator, "_DEVICE", torch.device("cpu"))
    requested_case = {}
    run_calls = []

    def record_case(**kwargs):
        requested_case.update(kwargs)
        return object(), object(), object(), 1.0, object()

    monkeypatch.setattr(generator, "_attention_case", record_case)
    monkeypatch.setattr(generator, "_flex_attention_callable", object)
    monkeypatch.setattr(
        generator,
        "_run_attention",
        lambda *args: run_calls.append(args),
    )

    generator.benchmark(
        batch=1,
        heads=2,
        seqlen=4097,
        head_dim=16,
        dtype=torch.float32,
        repeat=7,
    )

    assert requested_case["seqlen"] == 4097
    assert len(run_calls) == 3 + 7
    output = capsys.readouterr().out
    assert "Q=4097" in output
    assert "repeats=7" in output


def test_cpu_cli_preserves_explicit_sequence_length_and_repetitions(monkeypatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ai_kernel_generator",
            "--device",
            "cpu",
            "--dtype",
            "fp32",
            "--seqlen",
            "4097",
            "--repeat",
            "7",
        ],
    )
    run_request = {}
    benchmark_request = {}

    def select_cpu(device_name):
        assert device_name == "cpu"

    monkeypatch.setattr(generator, "_DEVICE", torch.device("cpu"))
    monkeypatch.setattr(generator, "_ensure_environment", select_cpu)
    monkeypatch.setattr(generator, "run_once", lambda **kwargs: run_request.update(kwargs) or 0.0)
    monkeypatch.setattr(generator, "benchmark", lambda **kwargs: benchmark_request.update(kwargs))

    generator.main()

    assert run_request["seqlen"] == 4097
    assert benchmark_request["seqlen"] == 4097
    assert benchmark_request["repeat"] == 7


@pytest.mark.parametrize("repeat", [0, -1])
def test_benchmark_rejects_nonpositive_repetition_counts(repeat) -> None:
    with pytest.raises(ValueError, match="repeat must be at least 1"):
        generator.benchmark(
            batch=1,
            heads=1,
            seqlen=8,
            head_dim=8,
            dtype=torch.float32,
            repeat=repeat,
        )


def test_allocator_retry_counter_is_not_labeled_as_allocations() -> None:
    line = memory_profiling.format_allocator_retry_count({"num_alloc_retries": 7})

    assert line == "Number of allocation retries: 7"
    assert "Number of allocations" not in line
