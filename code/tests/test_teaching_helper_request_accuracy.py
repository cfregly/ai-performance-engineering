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


def test_generator_dtype_default_is_device_specific() -> None:
    assert generator._resolve_requested_dtype("cpu", None) is torch.float32
    assert generator._resolve_requested_dtype("cuda", None) is torch.bfloat16


def test_generator_sequence_default_is_practical_on_cpu_without_clamping_requests() -> None:
    assert generator._resolve_requested_seqlen("cpu", None) == 512
    assert generator._resolve_requested_seqlen("cuda", None) == 8192
    assert generator._resolve_requested_seqlen("cpu", 4097) == 4097


def test_cpu_cli_uses_the_practical_default_reference_shape(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["ai_kernel_generator", "--device", "cpu"])
    run_request = {}
    benchmark_request = {}
    monkeypatch.setattr(generator, "_ensure_environment", lambda _device_name: None)
    monkeypatch.setattr(generator, "run_once", lambda **kwargs: run_request.update(kwargs) or 0.0)
    monkeypatch.setattr(generator, "benchmark", lambda **kwargs: benchmark_request.update(kwargs))

    generator.main()

    assert run_request["seqlen"] == 512
    assert benchmark_request["seqlen"] == 512
    assert run_request["dtype"] is torch.float32


@pytest.mark.parametrize("dtype_name", ["fp16", "bf16"])
def test_cpu_cli_rejects_an_explicit_unsupported_dtype(monkeypatch, dtype_name) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["ai_kernel_generator", "--device", "cpu", "--dtype", dtype_name],
    )
    environment_calls = []
    monkeypatch.setattr(
        generator,
        "_ensure_environment",
        lambda device_name: environment_calls.append(device_name),
    )

    with pytest.raises(
        ValueError,
        match=rf"CPU FlexAttention supports only --dtype fp32, received --dtype {dtype_name}",
    ):
        generator.main()

    assert environment_calls == []


def test_flex_attention_reference_error_above_tolerance_is_rejected(monkeypatch) -> None:
    q = torch.zeros((1, 1, 2, 2), dtype=torch.float32)
    monkeypatch.setattr(
        generator,
        "_attention_case",
        lambda **_kwargs: (q, q.clone(), q.clone(), 1.0, None),
    )
    monkeypatch.setattr(generator, "_flex_attention_callable", lambda: object())
    monkeypatch.setattr(
        generator,
        "_run_attention",
        lambda *_args: torch.full_like(q, 0.25),
    )
    monkeypatch.setattr(generator, "_reference_attention", lambda *_args: torch.zeros_like(q))

    with pytest.raises(
        RuntimeError,
        match=r"FlexAttention output exceeds the reference tolerance .*max_abs_error=0.25",
    ):
        generator.run_once(
            batch=1,
            heads=1,
            seqlen=2,
            head_dim=2,
            dtype=torch.float32,
        )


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
