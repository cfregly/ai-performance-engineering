"""Shared live-input and full-output helpers for the decode-graph pair."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import torch

DECODE_BUCKETS = (7, 9, 12, 18, 24, 28)
TOKEN_JITTER_BOUNDS = (-8.0, 8.0)


def pick_decode_bucket(size: int, buckets: Sequence[int] = DECODE_BUCKETS) -> int:
    """Return the smallest physical bucket that can hold ``size`` requests."""
    for bucket in buckets:
        if size <= bucket:
            return int(bucket)
    return int(buckets[-1])


def build_decode_input_bank(
    *,
    buckets: Iterable[int],
    hidden: int,
    device: str | torch.device,
    dtype: torch.dtype,
    seed: int,
) -> dict[int, torch.Tensor]:
    """Build the matched per-bucket token and KV inputs without changing global RNG state."""
    resolved_device = torch.device(device)
    generator = torch.Generator(device=resolved_device).manual_seed(int(seed))
    input_bank = {}
    for bucket in buckets:
        tokens_kv = torch.randn(
            (2, int(bucket), hidden),
            device=resolved_device,
            dtype=dtype,
            generator=generator,
        )
        # Start from a standard normal distribution and clip only its extreme
        # tails. This gives the verifier an explicit finite domain for a
        # meaningful live-input resample.
        tokens_kv[0].clamp_(-7.5, 7.5)
        input_bank[int(bucket)] = tokens_kv
    return input_bank


def active_decode_output_numel(trace: Iterable[int], hidden: int) -> int:
    """Return the number of logits produced for semantic, non-padding requests."""
    return sum(int(batch_size) for batch_size in trace) * int(hidden)


def copy_active_decode_logits(
    logits_by_step: Sequence[torch.Tensor | None],
    seq_lens_by_step: Sequence[torch.Tensor],
    output: torch.Tensor,
) -> torch.Tensor:
    """Pack every active logit while excluding only physical rows with zero sequence length."""
    if len(logits_by_step) != len(seq_lens_by_step):
        raise RuntimeError("decode logits and sequence-length layouts have different step counts")

    offset = 0
    for step_idx, (logits, seq_lens) in enumerate(
        zip(logits_by_step, seq_lens_by_step, strict=True)
    ):
        if logits is None:
            raise RuntimeError(f"decode step {step_idx} has no retained timed logits")
        if logits.ndim != 2:
            raise RuntimeError(f"decode step {step_idx} logits must be rank 2")
        if seq_lens.ndim != 1 or seq_lens.shape[0] != logits.shape[0]:
            raise RuntimeError(
                f"decode step {step_idx} sequence-length layout does not match its physical logits"
            )
        active_logits = logits[seq_lens.ne(0)]
        next_offset = offset + active_logits.numel()
        if next_offset > output.numel():
            raise RuntimeError("active decode logits exceed the verification output buffer")
        output[offset:next_offset].copy_(active_logits.reshape(-1))
        offset = next_offset

    if offset != output.numel():
        raise RuntimeError(
            f"active decode logits filled {offset} elements, expected {output.numel()}"
        )
    return output


def copy_active_seq_lens(
    seq_lens_by_step: Sequence[torch.Tensor],
    output: torch.Tensor,
) -> torch.Tensor:
    """Pack the sequence lengths that identify the semantic request rows."""
    offset = 0
    for seq_lens in seq_lens_by_step:
        active_seq_lens = seq_lens[seq_lens.ne(0)]
        next_offset = offset + active_seq_lens.numel()
        if next_offset > output.numel():
            raise RuntimeError("active sequence lengths exceed the verification input buffer")
        output[offset:next_offset].copy_(active_seq_lens)
        offset = next_offset
    if offset != output.numel():
        raise RuntimeError(
            f"active sequence lengths filled {offset} elements, expected {output.numel()}"
        )
    return output


def decode_verification_inputs(
    *,
    trace: torch.Tensor,
    input_bank: Mapping[int, torch.Tensor],
    active_seq_lens: torch.Tensor,
    vllm_kernel: object,
) -> dict[str, torch.Tensor]:
    """Return every live tensor input shared by both decode implementations."""
    inputs = {
        "trace": trace,
        "active_seq_lens": active_seq_lens,
    }
    for bucket, tokens_kv in sorted(input_bank.items()):
        # VLLM reads its real KV data from key_cache/value_cache. The separate
        # ``kv`` argument is a compatibility placeholder and must not be
        # declared as an output-driving input.
        inputs[f"tokens_bucket_{bucket:02d}"] = tokens_kv[0]

    for name in (
        "key_cache",
        "value_cache",
        "block_tables",
        "query_start_loc",
    ):
        value = getattr(vllm_kernel, name, None)
        if not isinstance(value, torch.Tensor):
            raise RuntimeError(f"vLLM decode kernel is missing tensor input {name!r}")
        inputs[name] = value
    return inputs
