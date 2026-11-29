#!/usr/bin/env python3
"""Chapter 20 FlexAttention demo for CUDA and eager CPU execution."""
from __future__ import annotations

import argparse
import math
import os
import time

import torch

from core.benchmark.utils import scalar_tensor_to_float
from core.utils.compile_utils import FLEX_ATTENTION_IEEE_PRECISION
from core.verification.kernel_correctness.manual_verifier import get_dtype_tolerances

try:
    from torch._dynamo import config as dynamo_config
except ImportError:  # pragma: no cover - older torch versions
    dynamo_config = None
from torch.nn.attention.flex_attention import (
    create_block_mask,
    flex_attention,
)

_COMPILED_FLEX = None
_DEVICE: torch.device = torch.device("cuda")
_REFERENCE_POSITION_CACHE: dict[tuple[int, int, torch.device], tuple[torch.Tensor, torch.Tensor]] = {}
_REFERENCE_CAUSAL_MASK_CACHE: dict[tuple[int, int, torch.device], torch.Tensor] = {}


def _using_cuda() -> bool:
    return _DEVICE.type == "cuda"


def _ensure_environment(device_name: str) -> None:
    global _DEVICE  # pylint: disable=global-statement
    if device_name == "cpu":
        _DEVICE = torch.device("cpu")
        return
    if device_name != "cuda":
        raise ValueError(f"Unsupported attention device {device_name!r}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device not detected. Cannot run with --device cuda.")

    try:
        import triton  # noqa: F401  # pylint: disable=unused-import
    except ImportError as exc:
        raise RuntimeError("Triton is required for the compiled CUDA FlexAttention path") from exc

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    _ = torch.empty(1, device=device)  # Initialize the CUDA context.
    major, minor = torch.cuda.get_device_capability(device)
    if major < 10:
        print(f"Warning: expected Blackwell SM10x/SM12x GPU, detected SM{major}{minor}.")
    _DEVICE = device


def _relative_position_score(score, _batch, _head, q_idx, kv_idx):
    # Scale relative position by approximately 1 / ln(2)
    return score + (q_idx - kv_idx) * 1.44269504


def _causal_mask(_batch, _head, q_idx, kv_idx):
    return q_idx >= kv_idx


def _reference_position_views(
    q_len: int,
    kv_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    key = (int(q_len), int(kv_len), device)
    cached = _REFERENCE_POSITION_CACHE.get(key)
    if cached is None:
        q_pos = torch.arange(q_len, device=device).view(1, 1, q_len, 1)
        kv_pos = torch.arange(kv_len, device=device).view(1, 1, 1, kv_len)
        cached = (q_pos, kv_pos)
        _REFERENCE_POSITION_CACHE[key] = cached
    return cached


def _reference_causal_mask(q_len: int, kv_len: int, device: torch.device) -> torch.Tensor:
    key = (int(q_len), int(kv_len), device)
    mask = _REFERENCE_CAUSAL_MASK_CACHE.get(key)
    if mask is None:
        q_pos, kv_pos = _reference_position_views(q_len, kv_len, device)
        mask = kv_pos > q_pos
        _REFERENCE_CAUSAL_MASK_CACHE[key] = mask
    return mask


def _reference_attention(q, k, v, scale, causal):
    q_len = q.shape[2]
    kv_len = k.shape[2]
    # Accumulate the independent FP32 reference in FP64 and round the final output once.
    if q.dtype == torch.float32:
        q_reference = q.to(torch.float64)
        k_reference = k.to(torch.float64)
        v_reference = v.to(torch.float64)
    else:
        q_reference = q
        k_reference = k
        v_reference = v
    logits = torch.einsum("bhqd,bhkd->bhqk", q_reference, k_reference)
    if q.dtype != torch.float32:
        logits = logits.float()
    logits.mul_(scale)
    q_pos, kv_pos = _reference_position_views(q_len, kv_len, q.device)
    logits.add_(q_pos, alpha=1.44269504)
    logits.add_(kv_pos, alpha=-1.44269504)
    if causal:
        mask = _reference_causal_mask(q_len, kv_len, q.device)
        logits.masked_fill_(mask, float("-inf"))
    probs = torch.softmax(logits, dim=-1)
    if q.dtype != torch.float32:
        probs = probs.to(q.dtype)
    reference = torch.einsum("bhqk,bhkd->bhqd", probs, v_reference)
    return reference.to(q.dtype)


def _flex_attention_callable():
    global _COMPILED_FLEX  # pylint: disable=global-statement
    if not _using_cuda():
        return flex_attention
    if _COMPILED_FLEX is None:
        if dynamo_config is not None and hasattr(dynamo_config, "error_on_graph_break"):
            dynamo_config.error_on_graph_break = True  # type: ignore[attr-defined]
        elif dynamo_config is not None and hasattr(dynamo_config, "raise_on_graph_break"):
            dynamo_config.raise_on_graph_break = True  # type: ignore[attr-defined]
        _COMPILED_FLEX = torch.compile(flex_attention, fullgraph=True, dynamic=True)
    return _COMPILED_FLEX


def _attention_case(*, batch, heads, seqlen, head_dim, dtype, causal=True):
    q = torch.randn(batch, heads, seqlen, head_dim, device=_DEVICE, dtype=dtype)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    scale = 1.0 / math.sqrt(head_dim)
    block_mask = None
    if causal:
        block_mask = create_block_mask(
            _causal_mask, batch, heads, seqlen, seqlen, device=_DEVICE  # type: ignore[arg-type]
        )
    return q, k, v, scale, block_mask


def _run_attention(attention, q, k, v, scale, block_mask):
    kernel_options = (
        {"BACKEND": "TRITON", "FLOAT32_PRECISION": FLEX_ATTENTION_IEEE_PRECISION}
        if q.device.type == "cuda" and q.dtype == torch.float32
        else None
    )
    return attention(
        q,
        k,
        v,
        score_mod=_relative_position_score,
        block_mask=block_mask,
        scale=scale,
        kernel_options=kernel_options,
    )


def run_once(*, batch, heads, seqlen, head_dim, dtype, causal=True):
    q, k, v, scale, block_mask = _attention_case(
        batch=batch,
        heads=heads,
        seqlen=seqlen,
        head_dim=head_dim,
        dtype=dtype,
        causal=causal,
    )
    attention = _flex_attention_callable()
    output = _run_attention(attention, q, k, v, scale, block_mask)
    out_ref = _reference_attention(q, k, v, scale, causal)
    if output.shape != q.shape or output.device != q.device or output.dtype != q.dtype:
        raise RuntimeError("FlexAttention output does not match the requested shape, device, and dtype")
    max_error = scalar_tensor_to_float((output - out_ref).abs().max())
    if not math.isfinite(max_error):
        raise RuntimeError("FlexAttention verification produced a non-finite error")
    rtol, atol = get_dtype_tolerances(dtype)
    try:
        torch.testing.assert_close(output, out_ref, rtol=rtol, atol=atol)
    except AssertionError as exc:
        raise RuntimeError(
            "FlexAttention output exceeds the reference tolerance "
            f"(max_abs_error={max_error:.6g}, rtol={rtol:.6g}, atol={atol:.6g})"
        ) from exc
    return max_error


def benchmark(*, batch, heads, seqlen, head_dim, dtype, repeat=10):
    if repeat < 1:
        raise ValueError("repeat must be at least 1")
    q, k, v, scale, block_mask = _attention_case(
        batch=batch,
        heads=heads,
        seqlen=seqlen,
        head_dim=head_dim,
        dtype=dtype,
    )
    attention = _flex_attention_callable()
    for _ in range(3):
        _run_attention(attention, q, k, v, scale, block_mask)
    count = repeat
    if _using_cuda():
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        current_stream = torch.cuda.current_stream(_DEVICE)
        start.record(current_stream)
        for _ in range(count):
            _run_attention(attention, q, k, v, scale, block_mask)
        end.record(current_stream)
        end.synchronize()
        avg_ms = start.elapsed_time(end) / count
    else:
        start_time = time.perf_counter()
        for _ in range(count):
            _run_attention(attention, q, k, v, scale, block_mask)
        avg_ms = (time.perf_counter() - start_time) * 1000.0 / count
    mode = "compiled CUDA" if _using_cuda() else "eager CPU"
    print(
        f"FlexAttention ({mode}): "
        f"{avg_ms:.1f} ms (device={_DEVICE}, B={batch}, H={heads}, Q={seqlen}, "
        f"D={head_dim}, dtype={dtype}, repeats={repeat})"
    )


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def _parse_args():
    parser = argparse.ArgumentParser(
        description="FlexAttention verification and timing on CUDA or CPU"
    )
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument(
        "--seqlen",
        type=_positive_int,
        default=None,
        help="Sequence length (default: 512 on CPU, 8192 on CUDA)",
    )
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument(
        "--repeat",
        type=_positive_int,
        default=10,
        help="Number of measured benchmark repetitions (default: 10)",
    )
    parser.add_argument(
        "--dtype",
        choices=["fp16", "bf16", "fp32"],
        default=None,
        help="Tensor dtype (default: fp32 on CPU, bf16 on CUDA)",
    )
    parser.add_argument(
        "--device",
        choices=["cuda", "cpu"],
        default=os.environ.get("AI_KERNEL_DEVICE", "cuda"),
        help="Execution device (default: cuda)",
    )
    return parser.parse_args()


def _resolve_dtype(name: str):
    return {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "fp32": torch.float32,
    }[name]


def _resolve_requested_dtype(device_name: str, dtype_name: str | None):
    resolved_name = dtype_name or ("fp32" if device_name == "cpu" else "bf16")
    if device_name == "cpu" and resolved_name != "fp32":
        raise ValueError(
            f"CPU FlexAttention supports only --dtype fp32, received --dtype {resolved_name}"
        )
    return _resolve_dtype(resolved_name)


def _resolve_requested_seqlen(device_name: str, seqlen: int | None) -> int:
    if seqlen is not None:
        return seqlen
    return 512 if device_name == "cpu" else 8192


def main() -> None:
    args = _parse_args()
    dtype = _resolve_requested_dtype(args.device, args.dtype)
    seqlen = _resolve_requested_seqlen(args.device, args.seqlen)
    _ensure_environment(args.device)
    max_err = run_once(
        batch=args.batch,
        heads=args.heads,
        seqlen=seqlen,
        head_dim=args.head_dim,
        dtype=dtype,
    )
    print(f"max |FlexAttention - reference| = {max_err:.3e}")
    benchmark(
        batch=args.batch,
        heads=args.heads,
        seqlen=seqlen,
        head_dim=args.head_dim,
        dtype=dtype,
        repeat=args.repeat,
    )


if __name__ == "__main__":
    main()
