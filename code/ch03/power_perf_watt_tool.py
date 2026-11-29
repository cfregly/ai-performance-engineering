#!/usr/bin/env python3
"""Estimate GEMM performance per watt using NVML power sampling."""

from __future__ import annotations

import argparse
import math
import time
from contextlib import nullcontext

import torch

from core.utils.cooperative_subprocess import unwind_on_process_termination
from core.utils.power_sampling import PowerSampler


def _parse_dtype(name: str) -> torch.dtype:
    mapping = {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "fp32": torch.float32,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported dtype '{name}'. Choose from {sorted(mapping)}.")
    return mapping[name]


def run(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for perf-per-watt estimation.")
    if min(args.m, args.n, args.k, args.iterations) <= 0 or args.warmup < 0:
        raise ValueError("GEMM dimensions and iterations must be positive, and warmup must be nonnegative")

    device = torch.device(f"cuda:{args.device}")
    torch.cuda.set_device(device)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    dtype = _parse_dtype(args.dtype)
    a = torch.randn(args.m, args.k, device=device, dtype=dtype)
    b = torch.randn(args.k, args.n, device=device, dtype=dtype)

    with (
        unwind_on_process_termination(),
        PowerSampler([args.device], interval=args.sample_interval, index_kind="logical") as sampler,
    ):
        cap = args.power_limit_watts
        cap_context = nullcontext() if cap is None else sampler.control_power_limit(args.device)
        with cap_context as set_power_limit:
            if set_power_limit is not None:
                set_power_limit(cap)
            for _ in range(args.warmup):
                _ = torch.matmul(a, b)
            torch.cuda.synchronize(device)

            sampler.start()
            start = time.perf_counter()
            for _ in range(args.iterations):
                output = torch.matmul(a, b)
            torch.cuda.synchronize(device)
            elapsed_s = time.perf_counter() - start
            power = sampler.stop()

    if not bool(torch.isfinite(output).all()):
        raise RuntimeError("Measured GEMM produced nonfinite output")
    flops_per_iter = 2.0 * args.m * args.n * args.k
    total_flops = flops_per_iter * args.iterations
    avg_power = float(power["avg_watts"])
    if not math.isfinite(avg_power) or avg_power <= 0 or elapsed_s <= 0:
        raise RuntimeError("Power measurement is missing or invalid")
    tflops = (total_flops / elapsed_s) / 1e12
    perf_per_watt = (total_flops / elapsed_s) / avg_power

    print("Perf-per-watt report")
    print(f"  Device: cuda:{args.device}")
    print(f"  GEMM: {args.m}x{args.k} @ {args.k}x{args.n} ({args.dtype})")
    print(f"  Iterations: {args.iterations} (warmup {args.warmup})")
    print(f"  Time: {elapsed_s:.4f} s")
    print(f"  Throughput: {tflops:.2f} TFLOP/s")
    print(f"  Power: avg {avg_power:.1f} W, max {float(power['max_watts']):.1f} W")
    print(f"  Perf/Watt: {perf_per_watt / 1e12:.3f} TFLOP/J")


def main() -> None:
    parser = argparse.ArgumentParser(description="Estimate GEMM perf-per-watt via NVML sampling.")
    parser.add_argument("--m", type=int, default=4096, help="GEMM M dimension.")
    parser.add_argument("--n", type=int, default=4096, help="GEMM N dimension.")
    parser.add_argument("--k", type=int, default=4096, help="GEMM K dimension.")
    parser.add_argument("--dtype", type=str, default="fp16", help="Data type: fp16, bf16, fp32.")
    parser.add_argument("--iterations", type=int, default=50, help="Timed iterations.")
    parser.add_argument("--warmup", type=int, default=10, help="Warmup iterations.")
    parser.add_argument("--device", type=int, default=0, help="CUDA device index.")
    parser.add_argument(
        "--sample-interval",
        type=float,
        default=0.1,
        help="Power sampling interval in seconds.",
    )
    parser.add_argument(
        "--power-limit-watts",
        type=float,
        default=None,
        help="Optional power limit to apply during the run.",
    )
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
