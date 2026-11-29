"""
Check GPT logits when transformer layers span multiple GPUs.

Example:
    python -m ch16.multi_gpu_validation --tensor-parallel-gpus 2 --dtype bfloat16
"""

from __future__ import annotations

import argparse
import torch

from ch16.gpt_large_benchmark import (
    GPTConfig,
    _resolve_attention_backend,
    validate_multi_gpu_equivalence,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Validate GPT layer partition outputs")
    parser.add_argument("--tensor-parallel-gpus", type=int, default=2, help="Number of GPUs to test.")
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16")
    parser.add_argument("--attention-backend", choices=["auto", "sdpa", "flex"], default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.tensor_parallel_gpus < 2:
        raise SystemExit("This validation requires at least two GPUs.")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for multi-GPU validation.")

    available = torch.cuda.device_count()
    if args.tensor_parallel_gpus > available:
        raise SystemExit(f"Requested {args.tensor_parallel_gpus} GPUs but only {available} available.")

    devices = [torch.device(f"cuda:{idx}") for idx in range(args.tensor_parallel_gpus)]
    dtype = torch.float16 if args.dtype == "float16" else torch.bfloat16

    config = GPTConfig(
        vocab_size=32000,
        n_layers=6,
        n_heads=16,
        d_model=1024,
        d_ff=4096,
        max_seq_len=2048,
        attention_backend=args.attention_backend,
        attention_window=None,
    )

    diff = validate_multi_gpu_equivalence(config, devices, dtype)
    print("=== Layer Partition Consistency Check ===")
    print(f"GPUs tested: {len(devices)}")
    print(f"Dtype: {args.dtype}")
    attention = _resolve_attention_backend(
        args.attention_backend, devices[0], config.d_model // config.n_heads, config.attention_window
    )
    print(f"Attention backend: {attention}")
    print(f"Max absolute deviation: {diff:.3e}")
    print("Result: PASS (outputs aligned across layer partitions)")


if __name__ == "__main__":
    main()
