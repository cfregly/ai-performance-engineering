"""CPU controls for the standard KV-cache input and output contracts."""

from __future__ import annotations

import pytest
import torch

from core.benchmark.verification import hash_verification_inputs
from labs.kv_optimization.baseline_kv_standard import BaselineKVStandard
from labs.kv_optimization.optimized_kv_standard import OptimizedKVFP8Compressed


def _small_corpus() -> tuple[torch.Tensor, torch.Tensor]:
    k_steps = torch.tensor(
        [
            [[[-1.0, 0.5]]],
            [[[0.25, 1.5]]],
        ],
        dtype=torch.bfloat16,
    )
    v_steps = k_steps + 2.0
    return k_steps, v_steps


def _written_reference(k_steps: torch.Tensor, v_steps: torch.Tensor) -> torch.Tensor:
    k_cache = k_steps.permute(1, 2, 0, 3)
    v_cache = v_steps.permute(1, 2, 0, 3)
    return torch.stack((k_cache, v_cache), dim=1).unsqueeze(1).float()


def _new_baseline() -> BaselineKVStandard:
    return BaselineKVStandard(
        batch_size=1,
        num_layers=2,
        num_heads=1,
        head_dim=2,
        max_seq_length=3,
        active_layers=1,
        num_decode_steps=2,
    )


def _new_optimized() -> OptimizedKVFP8Compressed:
    if not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("torch.float8_e4m3fn is required")
    return OptimizedKVFP8Compressed(
        batch_size=1,
        num_layers=2,
        num_heads=1,
        head_dim=2,
        max_seq_length=3,
        active_layers=1,
        num_decode_steps=2,
    )


def _configure_capture(
    benchmark: BaselineKVStandard | OptimizedKVFP8Compressed,
    k_steps: torch.Tensor,
    v_steps: torch.Tensor,
) -> None:
    benchmark._generated_k_steps = k_steps
    benchmark._generated_v_steps = v_steps
    benchmark._batch_size_tensor = torch.tensor([benchmark.batch_size], dtype=torch.int64)
    benchmark.seq_lengths = torch.full(
        (benchmark.batch_size,),
        benchmark.num_decode_steps,
        dtype=torch.int64,
    )
    benchmark._seq_lengths_payload = torch.empty_like(benchmark.seq_lengths)
    benchmark.output = _written_reference(k_steps, v_steps)
    benchmark._verify_output_buffer = None
    if isinstance(benchmark, OptimizedKVFP8Compressed):
        benchmark.k_scales = torch.ones(benchmark.num_layers, benchmark.max_seq_length)
        benchmark.v_scales = torch.ones_like(benchmark.k_scales)


def test_capture_binds_the_live_kv_corpus_and_detects_a_later_value_change() -> None:
    k_steps, v_steps = _small_corpus()
    baseline = _new_baseline()
    optimized = _new_optimized()
    _configure_capture(baseline, k_steps.clone(), v_steps.clone())
    _configure_capture(optimized, k_steps.clone(), v_steps.clone())

    baseline.capture_verification_payload()
    optimized.capture_verification_payload()
    baseline_inputs = baseline.get_verify_inputs()
    optimized_inputs = optimized.get_verify_inputs()

    assert list(baseline_inputs) == ["k_steps", "v_steps", "batch_size", "seq_lengths"]
    assert list(optimized_inputs) == list(baseline_inputs)
    assert baseline_inputs["k_steps"] is baseline._generated_k_steps
    assert optimized_inputs["v_steps"] is optimized._generated_v_steps
    assert hash_verification_inputs(baseline_inputs) == hash_verification_inputs(
        optimized_inputs
    )
    assert baseline.get_verify_output().shape == (1, 1, 2, 1, 2, 2)
    assert optimized.get_verify_output().shape == baseline.get_verify_output().shape

    metadata_names = ("batch_size", "seq_lengths")
    baseline_metadata = {name: baseline_inputs[name] for name in metadata_names}
    optimized_metadata = {name: optimized_inputs[name] for name in metadata_names}
    assert hash_verification_inputs(baseline_metadata) == hash_verification_inputs(
        optimized_metadata
    )

    optimized._generated_k_steps[-1, -1, -1, -1] += 1
    changed_hashes = hash_verification_inputs(optimized.get_verify_inputs())
    baseline_hashes = hash_verification_inputs(baseline.get_verify_inputs())
    assert changed_hashes["k_steps"] != baseline_hashes["k_steps"]
    assert changed_hashes["v_steps"] == baseline_hashes["v_steps"]
    assert hash_verification_inputs(optimized_metadata) == hash_verification_inputs(
        baseline_metadata
    )


@pytest.mark.parametrize("optimized", (False, True), ids=("bf16", "quantized"))
def test_normal_capture_rejects_a_missing_live_kv_corpus(optimized: bool) -> None:
    k_steps, v_steps = _small_corpus()
    benchmark = _new_optimized() if optimized else _new_baseline()
    _configure_capture(benchmark, k_steps, v_steps)
    benchmark._output_view = benchmark.output
    benchmark._generated_k_steps = None
    benchmark._generated_v_steps = None

    with pytest.raises(RuntimeError, match="initialize the live K/V corpus"):
        benchmark.capture_verification_payload()


@pytest.mark.parametrize("optimized", (False, True), ids=("bf16", "quantized"))
def test_capture_rejects_warmup_storage_when_the_measured_write_is_lost(
    optimized: bool,
) -> None:
    k_steps, v_steps = _small_corpus()
    benchmark = _new_optimized() if optimized else _new_baseline()
    _configure_capture(benchmark, k_steps, v_steps)
    benchmark._output_view = benchmark.output
    benchmark._synchronize = lambda: None

    benchmark.prepare_timed_iteration()
    if optimized:
        assert torch.count_nonzero(benchmark._output_view) == 0
        assert torch.isnan(benchmark.k_scales[0, : benchmark.num_decode_steps]).all()
        assert torch.isnan(benchmark.v_scales[0, : benchmark.num_decode_steps]).all()
    else:
        assert torch.isnan(benchmark._output_view).all()
    benchmark.output = benchmark._output_view

    with pytest.raises(
        RuntimeError,
        match="Timed KV workload left unwritten cache values",
    ):
        benchmark.capture_verification_payload()
