from __future__ import annotations

import torch

from ch15.disaggregated_inference_single_common import (
    BaselineDisaggregatedInferenceSingleGPUBenchmark,
    DisaggConfig,
    OptimizedDisaggregatedInferenceSingleGPUBenchmark,
    _build_logical_metadata_inputs,
    _flatten_prompt_batches,
    _format_batched_decode_output,
)
from core.benchmark.verification import hash_verification_inputs


def test_flatten_prompt_batches_preserves_request_order() -> None:
    prompts = torch.arange(2 * 3 * 4, dtype=torch.long).reshape(2, 3, 4)

    flattened = _flatten_prompt_batches(prompts)

    assert flattened.shape == (6, 4)
    assert torch.equal(flattened[0], prompts[0, 0])
    assert torch.equal(flattened[1], prompts[0, 1])
    assert torch.equal(flattened[3], prompts[1, 0])


def test_format_batched_decode_output_matches_legacy_batch_size_one_layout() -> None:
    final_tokens = torch.tensor([[11], [22], [33]], dtype=torch.long)

    formatted = _format_batched_decode_output(
        final_tokens,
        requests_per_rank=3,
        batch_size=1,
    )

    assert formatted.shape == (3,)
    assert torch.equal(formatted, torch.tensor([11, 22, 33], dtype=torch.long))


def test_format_batched_decode_output_matches_legacy_multi_batch_layout() -> None:
    final_tokens = torch.tensor([[1], [2], [3], [4]], dtype=torch.long)

    formatted = _format_batched_decode_output(
        final_tokens,
        requests_per_rank=2,
        batch_size=2,
    )

    assert formatted.shape == (4, 1)
    assert torch.equal(formatted, final_tokens)


def test_logical_metadata_inputs_hold_configuration_values() -> None:
    cfg = DisaggConfig(
        vocab_size=97,
        hidden_size=12,
        ffn_size=20,
        num_layers=2,
        num_moe_layers=1,
        num_experts=4,
        top_k=2,
        batch_size=3,
        requests_per_rank=5,
        context_window=7,
        decode_tokens=6,
        dtype=torch.float32,
    )

    inputs = _build_logical_metadata_inputs(cfg)

    expected = {
        "vocab_size": cfg.vocab_size,
        "hidden_size": cfg.hidden_size,
        "ffn_size": cfg.ffn_size,
        "num_layers": cfg.num_layers,
        "num_moe_layers": cfg.num_moe_layers,
        "num_experts": cfg.num_experts,
        "top_k": cfg.top_k,
        "batch_size": cfg.batch_size,
        "requests_per_rank": cfg.requests_per_rank,
        "context_window": cfg.context_window,
        "decode_tokens": cfg.decode_tokens,
    }
    assert list(inputs) == list(expected)
    for name, value in expected.items():
        assert inputs[name].dtype == torch.int64
        assert inputs[name].tolist() == [value]


def test_single_gpu_kv_handoff_binds_every_prompt_in_both_arms() -> None:
    cfg = DisaggConfig(
        vocab_size=97,
        hidden_size=12,
        ffn_size=20,
        num_layers=1,
        num_moe_layers=1,
        num_experts=4,
        top_k=2,
        batch_size=1,
        requests_per_rank=3,
        context_window=4,
        decode_tokens=2,
        dtype=torch.float32,
    )
    prompts = torch.arange(12, dtype=torch.long).reshape(3, 1, 4)
    baseline = BaselineDisaggregatedInferenceSingleGPUBenchmark(label="baseline", cfg=cfg)
    optimized = OptimizedDisaggregatedInferenceSingleGPUBenchmark(label="optimized", cfg=cfg)

    captured = []
    for benchmark in (baseline, optimized):
        benchmark.prompts = prompts.clone()
        benchmark._metadata_inputs = _build_logical_metadata_inputs(benchmark.cfg)
        inputs = benchmark._logical_verification_inputs()
        assert inputs["prompts"] is benchmark.prompts
        assert torch.equal(inputs["prompts"], prompts)
        captured.append(inputs)

    assert hash_verification_inputs(captured[0]) == hash_verification_inputs(captured[1])

    changed_prompts = prompts.clone()
    changed_prompts[-1, -1, -1] += 1
    optimized.prompts.copy_(changed_prompts)
    changed_inputs = optimized._logical_verification_inputs()

    # A first-request sample cannot see this mismatch. The full logical input can.
    assert torch.equal(captured[0]["prompts"][0], changed_inputs["prompts"][0])
    assert (
        hash_verification_inputs(captured[0])["prompts"]
        != hash_verification_inputs(changed_inputs)["prompts"]
    )
