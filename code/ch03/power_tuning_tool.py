#!/usr/bin/env python3
"""Sweep power caps and report perf-per-watt for a GEMM workload."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Iterable

import torch

from core.harness.benchmark_harness import lock_gpu_clocks, ramp_gpu_clocks
from core.utils.cooperative_subprocess import unwind_on_process_termination
from core.utils.power_sampling import (
    PowerSampler,
    energy_measurement_receipt_lines,
    load_energy_counter_calibration,
    measure_powered_work,
)


def _parse_dtype(name: str) -> torch.dtype:
    mapping = {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "fp32": torch.float32,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported dtype '{name}'. Choose from {sorted(mapping)}.")
    return mapping[name]


def _parse_power_limits(csv: str) -> Iterable[float]:
    limits = []
    for part in csv.split(","):
        part = part.strip()
        if not part:
            continue
        limits.append(float(part))
    if not limits:
        raise ValueError("--power-limits must include at least one value")
    return limits


def _run_gemm(
    *,
    device: torch.device,
    a: torch.Tensor,
    b: torch.Tensor,
    iterations: int,
    warmup: int,
    sampler: PowerSampler,
) -> tuple[float, dict, torch.Tensor]:
    for _ in range(warmup):
        _ = torch.matmul(a, b)
    torch.cuda.synchronize(device)

    total_flops = 2.0 * a.shape[0] * b.shape[1] * a.shape[1] * iterations

    def measured_gemm() -> torch.Tensor:
        for _ in range(iterations):
            output = torch.matmul(a, b)
        torch.cuda.synchronize(device)
        return output

    output, elapsed_s, power = measure_powered_work(
        sampler,
        measured_gemm,
        work_units=total_flops,
        work_unit="flop",
    )
    return elapsed_s, power, output


def _print_cap_receipt(receipt: dict) -> None:
    print(f"    Configured power limit: {float(receipt['configured_limit_watts']):.1f} W")
    enforced = receipt.get("enforced_limit_watts")
    if enforced is None:
        reason = receipt.get("enforced_limit_reason") or "unavailable"
        print(f"    Enforced power limit: unavailable ({reason})")
    else:
        print(f"    Enforced power limit: {float(enforced):.1f} W")
    for boundary in ("start", "stop"):
        for limit_kind in ("configured", "enforced"):
            value_key = f"measurement_{boundary}_{limit_kind}_limit_watts"
            reason_key = f"measurement_{boundary}_{limit_kind}_limit_reason"
            label = f"Measured {boundary} {limit_kind} power limit"
            value = receipt.get(value_key)
            if value is None:
                reason = receipt.get(reason_key) or "unavailable"
                print(f"    {label}: unavailable ({reason})")
            else:
                print(f"    {label}: {float(value):.1f} W")


def _cap_observation_reason(receipt: dict, power: dict) -> str | None:
    configured = receipt.get("configured_limit_watts")
    if configured is None or receipt.get("configured_matches_requested") is not True:
        return "the configured NVML limit did not match the request"
    enforced = receipt.get("enforced_limit_watts")
    if enforced is None:
        return "the enforced NVML limit was unavailable"
    if float(enforced) != float(configured):
        return (
            f"the enforced NVML limit {float(enforced):.1f} W did not match "
            f"the configured {float(configured):.1f} W"
        )
    requested = float(receipt["requested_limit_watts"])
    for boundary in ("start", "stop"):
        for limit_kind in ("configured", "enforced"):
            value_key = f"measurement_{boundary}_{limit_kind}_limit_watts"
            reason_key = f"measurement_{boundary}_{limit_kind}_limit_reason"
            value = receipt.get(value_key)
            if value is None:
                reason = receipt.get(reason_key) or "unavailable"
                return (
                    f"measurement {boundary} {limit_kind} limit was unavailable: "
                    f"{reason}"
                )
            if not math.isclose(
                float(value),
                requested,
                rel_tol=0.0,
                abs_tol=1e-9,
            ):
                return (
                    f"measurement {boundary} {limit_kind} limit "
                    f"{float(value):.1f} W did not match requested {requested:.1f} W"
                )
    if power.get("power_cap_observation_supported") is not True:
        return "NVML clock event observation was unavailable or incomplete"
    if power.get("software_power_cap_event_observed") is not True:
        return "NVML did not report the software power-cap clock event"
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Sweep power caps and report perf-per-watt.")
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
        "--power-limits",
        type=str,
        required=True,
        help="Comma-separated power limits in watts (e.g., 300,350,400).",
    )
    parser.add_argument("--sm-clock-mhz", type=int, default=None, help="Optional SM clock lock.")
    parser.add_argument("--mem-clock-mhz", type=int, default=None, help="Optional memory clock lock.")
    parser.add_argument(
        "--energy-counter-calibration",
        type=Path,
        help=(
            "JSON receipt with the selected UUID, raw observed counter samples and "
            "accepted boundary-time fraction. Energy is withheld when omitted."
        ),
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("SKIPPED: CUDA required for power tuning sweeps.")
        return 3
    if min(args.m, args.n, args.k, args.iterations) <= 0 or args.warmup < 0:
        raise ValueError("GEMM dimensions and iterations must be positive, and warmup must be nonnegative")

    device = torch.device(f"cuda:{args.device}")
    torch.cuda.set_device(device)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    dtype = _parse_dtype(args.dtype)
    limits = list(_parse_power_limits(args.power_limits))
    a = torch.randn(args.m, args.k, device=device, dtype=dtype)
    b = torch.randn(args.k, args.n, device=device, dtype=dtype)
    reference_output = None
    calibration = (
        load_energy_counter_calibration(args.energy_counter_calibration)
        if args.energy_counter_calibration is not None
        else None
    )

    print("Power tuning sweep")
    print(f"  Device: cuda:{args.device}")
    print(f"  GEMM: {args.m}x{args.k} @ {args.k}x{args.n} ({args.dtype})")
    print(f"  Limits: {', '.join(f'{l:.1f}W' for l in limits)}")

    with (
        unwind_on_process_termination(),
        PowerSampler(
            [args.device],
            interval=args.sample_interval,
            index_kind="logical",
            energy_counter_calibration=calibration,
        ) as sampler,
        lock_gpu_clocks(device=args.device, sm_clock_mhz=args.sm_clock_mhz, mem_clock_mhz=args.mem_clock_mhz),
        sampler.control_power_limit(args.device) as set_power_limit,
    ):
        ramp_gpu_clocks(device=args.device)
        for limit in limits:
            cap_receipt = set_power_limit(limit)
            elapsed_s, power, output = _run_gemm(
                device=device,
                a=a,
                b=b,
                iterations=args.iterations,
                warmup=args.warmup,
                sampler=sampler,
            )
            if not bool(torch.isfinite(output).all()):
                raise RuntimeError(f"Measured GEMM produced nonfinite output at {limit:.1f} W")
            if reference_output is None:
                reference_output = output
            elif not torch.equal(output, reference_output):
                raise RuntimeError(f"Measured GEMM output changed at {limit:.1f} W")
            flops_per_iter = 2.0 * args.m * args.n * args.k
            total_flops = flops_per_iter * args.iterations
            tflops = (total_flops / elapsed_s) / 1e12

            print("-")
            print(f"  Requested power limit: {limit:.1f} W")
            _print_cap_receipt(cap_receipt)
            print(f"    Time: {elapsed_s:.4f} s")
            print(f"    Throughput: {tflops:.2f} TFLOP/s")
            for line in energy_measurement_receipt_lines(power):
                print(f"    {line}")
            if not bool(power.get("measurement_valid")):
                print(f"    Energy efficiency: unavailable ({power['measurement_reason']})")
                continue

            energy_joules = float(power["energy_joules"])
            avg_power = float(power["avg_watts"])
            if (
                not math.isfinite(avg_power)
                or avg_power <= 0
                or not math.isfinite(energy_joules)
                or energy_joules <= 0
                or elapsed_s <= 0
            ):
                raise RuntimeError(f"Power measurement at {limit:.1f} W is missing or invalid")
            perf_per_joule = total_flops / energy_joules
            print(f"    Energy: {energy_joules:.3f} J ({power['energy_source']})")
            print(f"    Attributed average power: {avg_power:.1f} W")
            cap_reason = _cap_observation_reason(cap_receipt, power)
            if cap_reason is not None:
                print(f"    Power-cap comparison: unavailable ({cap_reason})")
                continue
            print("    Power-cap observation: NVML reported the software power-cap clock event")
            print(f"    Perf/Watt: {perf_per_joule / 1e12:.3f} TFLOP/J")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
