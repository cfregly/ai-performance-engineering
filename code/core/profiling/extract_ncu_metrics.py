#!/usr/bin/env python3
"""
Lightweight helper to regenerate Nsight Compute CSV metrics for chapter examples.

Usage examples:
  python -m core.profiling.extract_ncu_metrics --example ch06_add_parallel \
      --metrics gpu__time_duration.avg,gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed

  python -m core.profiling.extract_ncu_metrics --example ch06_add_parallel \
      --metrics default --output artifacts/runs/analysis/metrics/ch06_add_parallel.csv

The default metrics cover duration, throughput and occupancy. Benchmark factories
run through the harness wrapper. Only kernels in its measured NVTX range count.
The CSV requires a finite value for each requested counter on each launch.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import List

REPO_ROOT = Path(__file__).resolve().parents[2]

from core.profiling.metrics_extractor import _ncu_csv_table
from core.scripts.harness.profile_harness import (
    REPO_ROOT as HARNESS_ROOT,
    base_env,
    nsight_target,
    EXAMPLE_BY_NAME,
)

DEFAULT_METRICS = [
    "gpu__time_duration.avg",
    "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
]


def ensure_dirs(output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract Nsight Compute metrics to CSV.")
    parser.add_argument(
        "--example",
        required=True,
        help="Example name registered in example_registry (e.g. ch06_add_parallel).",
    )
    parser.add_argument(
        "--metrics",
        default=",".join(DEFAULT_METRICS),
        help="Comma separated list of metric identifiers, or 'default'.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional CSV output path. Defaults to artifacts/runs/analysis/metrics/<example>_<timestamp>.csv",
    )
    parser.add_argument(
        "--replay-mode",
        default="kernel",
        choices=["kernel", "application"],
        help="Nsight Compute replay mode (default: kernel).",
    )
    return parser.parse_args()


def _kernel_metrics(raw_output: str, metrics: List[str]):
    """Require the requested counters on each launch before replacing an existing CSV."""
    try:
        header, rows = _ncu_csv_table(
            raw_output,
            required_headers=("ID", "Kernel Name", "Metric Name", "Metric Value"),
            reject_overlong_rows=True,
        )
    except ValueError as exc:
        raise SystemExit(f"Malformed kernel metrics: {exc}") from exc
    if not rows:
        raise SystemExit("Nsight Compute recorded no kernel metrics. Check the launch and NVTX range.")

    launches = {}
    for row in rows:
        name = row["Metric Name"]
        if not row["ID"].isdigit() or not row["Kernel Name"].strip() or not name.strip():
            raise SystemExit("Malformed kernel metrics. Expected a launch ID, kernel and counter name.")
        launch = (row.get("Process ID"), row["ID"], row["Kernel Name"])
        seen = launches.setdefault(launch, set())
        if name in metrics:
            try:
                value = float(row["Metric Value"].replace(",", ""))
            except ValueError:
                value = math.nan
            if not math.isfinite(value) or name in seen:
                raise SystemExit(f"Invalid or duplicate {name} for kernel ID {row['ID']}")
            seen.add(name)
    for (_, kernel_id, _), seen in launches.items():
        missing = set(metrics) - seen
        if missing:
            raise SystemExit(f"Missing metrics for kernel ID {kernel_id}: {', '.join(sorted(missing))}")
    return header, rows


def main() -> None:
    args = parse_args()

    example = EXAMPLE_BY_NAME.get(args.example)
    if example is None:
        raise SystemExit(
            f"Unknown example '{args.example}'. "
            "Run `python -m core.scripts.harness.profile_harness --list` for options."
        )

    metrics: List[str]
    if args.metrics.strip().lower() == "default":
        metrics = DEFAULT_METRICS
    else:
        metrics = [m.strip() for m in args.metrics.split(",") if m.strip()]
        if not metrics:
            raise SystemExit("Metric list may not be empty.")

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    if args.output:
        output_path = args.output.resolve()
    else:
        output_dir = REPO_ROOT / "artifacts" / "runs" / "analysis" / "metrics"
        output_path = output_dir / f"{example.name}_{timestamp}.csv"
    ensure_dirs(output_path)

    env = base_env(example)
    ncu_path = shutil.which("ncu", path=env["PATH"])
    if ncu_path is None:
        raise SystemExit("Nsight Compute (ncu) was not found on the profiler PATH.")
    base_command = [
        ncu_path,
        "--page",
        "details",
        "--print-metric-name",
        "name",
        "--metrics",
        ",".join(metrics),
        "--replay-mode",
        args.replay_mode,
        "--csv",
    ]

    with nsight_target(example, "ncu", replay_mode=args.replay_mode) as target:
        command = base_command + target
        print(f"[extract-ncu] Running: {' '.join(command)}")
        completed = subprocess.run(  # noqa: S603
            command,
            cwd=str(example.resolved_workdir(HARNESS_ROOT)),
            env=env,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    raw_output = completed.stdout
    stderr_path = output_path.with_suffix(".stderr.log")
    stderr_path.write_text(completed.stderr)
    if completed.returncode != 0:
        print(f"[extract-ncu] Nsight Compute exited with {completed.returncode}. See {stderr_path}", file=sys.stderr)
        raise SystemExit(completed.returncode)

    # Nsight status messages can follow the CSV on stdout.
    table = "\n".join(line for line in raw_output.splitlines() if not line.startswith("=="))
    header, rows = _kernel_metrics(table, metrics)
    with output_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)

    print(f"[extract-ncu] Metrics written to {output_path}")

    # Optional summary for Chapter 16 RadixAttention example
    if args.example == "ch16_radix_attention":
        summary = {}
        naive_match = re.search(r"Naive approach took:\s*([0-9.]+) seconds", raw_output)
        cached_match = re.search(r"RadixAttention approach took:\s*([0-9.]+) seconds", raw_output)
        speedup_match = re.search(r"Speedup:\s*([0-9.]+)x", raw_output)
        reuse_matches = re.findall(r"Cached prefix length for prompt of (\d+) tokens:\s*(\d+)", raw_output)

        if naive_match:
            summary["naive_seconds"] = float(naive_match.group(1))
        if cached_match:
            summary["cached_seconds"] = float(cached_match.group(1))
        if speedup_match:
            summary["speedup"] = float(speedup_match.group(1))
        if reuse_matches:
            summary["cached_prefix_lengths"] = {
                int(total): int(reused) for total, reused in reuse_matches
            }

        if summary:
            base = output_path.parent / output_path.stem
            json_path = base.with_suffix(".summary.json")
            md_path = base.with_suffix(".summary.md")
            json_path.write_text(json.dumps(summary, indent=2))

            lines = ["# RadixAttention Profiling Summary\n"]
            if "speedup" in summary:
                lines.append(f"* Speedup: {summary['speedup']:.2f}x")
            if "naive_seconds" in summary and "cached_seconds" in summary:
                lines.append(
                    f"* Naive vs Cached wall time: {summary['naive_seconds']:.3f}s → {summary['cached_seconds']:.3f}s"
                )
            if "cached_prefix_lengths" in summary:
                reuse_lines = ", ".join(
                    f"{total}→{reused}" for total, reused in summary["cached_prefix_lengths"].items()
                )
                lines.append(f"* Cached prefix lengths: {reuse_lines}")
            md_path.write_text("\n".join(lines) + "\n")
            print(f"[extract-ncu] Summary written to {json_path} and {md_path}")


if __name__ == "__main__":
    main()
