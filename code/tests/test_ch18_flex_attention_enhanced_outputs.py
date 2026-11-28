from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

import ch18.flex_attention_enhanced as flex_demo
from ch18.flex_attention_enhanced import (
    DynamicSlidingWindowAttention,
    LocalGlobalAttention,
    SlidingWindowCausalAttention,
    build_dense_attention_mask,
    check_full_output_against_math_sdpa,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_dense_reference_masks_match_each_defined_attention_pattern() -> None:
    query = torch.empty((1, 4, 5, 2), dtype=torch.float32)
    patterns = (
        (
            SlidingWindowCausalAttention(window_size=2),
            lambda head, query_idx, key_idx: key_idx <= query_idx
            and query_idx - key_idx <= 2,
        ),
        (
            LocalGlobalAttention(local_window=1, global_stride=3),
            lambda head, query_idx, key_idx: key_idx <= query_idx
            and (abs(query_idx - key_idx) <= 1 or key_idx % 3 == 0),
        ),
        (
            DynamicSlidingWindowAttention(num_heads=4, base_window=1),
            lambda head, query_idx, key_idx: key_idx <= query_idx
            and query_idx - key_idx <= (1, 2, 4, 999999)[head],
        ),
    )

    for model, expected in patterns:
        mask = build_dense_attention_mask(model.mask_fn, query)

        assert mask.shape == (1, 4, 5, 5)
        for head in range(4):
            for query_idx in range(5):
                for key_idx in range(5):
                    assert bool(mask[0, head, query_idx, key_idx]) is expected(
                        head,
                        query_idx,
                        key_idx,
                    )


def test_full_output_check_validates_every_element_against_math_sdpa() -> None:
    generator = torch.Generator().manual_seed(1042)
    query = torch.randn((1, 2, 5, 3), generator=generator, dtype=torch.bfloat16)
    key = torch.randn((1, 2, 5, 3), generator=generator, dtype=torch.bfloat16)
    value = torch.randn((1, 2, 5, 3), generator=generator, dtype=torch.bfloat16)
    model = SlidingWindowCausalAttention(window_size=2)
    mask = build_dense_attention_mask(model.mask_fn, query)
    with torch.inference_mode(), sdpa_kernel([SDPBackend.MATH]):
        output = F.scaled_dot_product_attention(
            query.double(),
            key.double(),
            value.double(),
            attn_mask=mask,
        ).to(query.dtype)

    receipt = check_full_output_against_math_sdpa(
        "test sliding window",
        output,
        query,
        key,
        value,
        mask_fn=model.mask_fn,
    )

    assert receipt["checked_elements"] == output.numel()
    epsilon = float(torch.finfo(torch.bfloat16).eps)
    assert receipt["relative_l2"] <= epsilon
    assert receipt["normalized_max_abs"] <= epsilon
    assert receipt["relative_l2_limit"] == epsilon
    assert receipt["normalized_max_abs_limit"] == epsilon
    with torch.inference_mode(), sdpa_kernel([SDPBackend.MATH]):
        unmasked_output = F.scaled_dot_product_attention(
            query.double(),
            key.double(),
            value.double(),
        ).to(query.dtype)
    unmasked_receipt = check_full_output_against_math_sdpa(
        "test unmasked attention",
        unmasked_output,
        query,
        key,
        value,
    )
    assert unmasked_receipt["allowed_fraction"] == 1.0

    corrupted = output.clone()
    corrupted.flatten()[-1] += 1.0
    with pytest.raises(AssertionError, match="attention accuracy failed"):
        check_full_output_against_math_sdpa(
            "corrupted sliding window",
            corrupted,
            query,
            key,
            value,
            mask_fn=model.mask_fn,
        )


@pytest.mark.parametrize(
    "model",
    (
        SlidingWindowCausalAttention(window_size=2),
        LocalGlobalAttention(local_window=1, global_stride=3),
        DynamicSlidingWindowAttention(num_heads=4, base_window=1),
    ),
)
def test_custom_attention_forward_rebuilds_its_block_mask(
    model: torch.nn.Module,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[int, int, int, int, torch.device]] = []
    sentinel = object()

    def fake_create_block_mask(
        mask_fn,
        batch_size: int,
        num_heads: int,
        query_len: int,
        key_len: int,
        *,
        device: torch.device,
    ) -> object:
        assert mask_fn is model.mask_fn
        calls.append((batch_size, num_heads, query_len, key_len, device))
        return sentinel

    def fake_flex_attention(query, key, value, *, block_mask):
        assert block_mask is sentinel
        return query

    monkeypatch.setattr(flex_demo, "create_block_mask", fake_create_block_mask)
    monkeypatch.setattr(flex_demo, "flex_attention", fake_flex_attention)
    query = torch.zeros((1, 4, 5, 2), dtype=torch.float32)

    model(query, query, query)
    model(query, query, query)

    expected_call = (1, 4, 5, 5, query.device)
    assert calls == [expected_call, expected_call]


def test_benchmark_retains_timed_output_and_reports_distinct_work() -> None:
    source = (REPO_ROOT / "ch18" / "flex_attention_enhanced.py").read_text(
        encoding="utf-8"
    )
    timing_section = source.split("def benchmark_attention", maxsplit=1)[1].split(
        "def build_dense_attention_mask",
        maxsplit=1,
    )[0]

    assert "timed_output = model(Q, K, V)" in timing_section
    assert "return avg_time_ms, used_compiled, timed_output" in timing_section
    assert "start.record(current_stream)" in timing_section
    assert "end.record(current_stream)" in timing_section
    assert "end.synchronize()" in timing_section
    assert source.count("check_full_output_against_math_sdpa(") == 5
    assert "Q.double()" in source
    assert "K.double()" in source
    assert "V.double()" in source
    assert "sdpa_kernel([SDPBackend.MATH])" in source
    assert "assert_low_precision_attention_accuracy(actual, reference)" in source
    assert "torch.take(" not in source
    assert "(h < first_group_end) & (distance <= self.base_window)" in source
    assert "(h >= third_group_end)" in source
    assert "CUDA device {device_index}: {device_name}" in source
    assert (
        "Each row reports CUDA-event latency for its complete timed attention call."
        in source
    )
    assert source.count('"build a block mask, then apply') == 4
    assert (
        "Custom-mask calls rebuild their BlockMask before FlexAttention inside that span."
        in source
    )
    assert "| timed work: {work}" in source
    assert "Speedup vs baseline" not in source
    assert "NVLink-C2C" not in source
