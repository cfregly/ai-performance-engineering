"""Unit tests for deep-dive nsys/ncu evaluation, CLI profile explain, and MCP profile_explain."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from cli.aisp import app as cli_app
from core.profile_insights import (
    classify_ncu_bottleneck,
    classify_nsys_bottleneck,
    evaluate_benchmark_profile_metrics,
    explain_profile_artifact,
)
from mcp import mcp_server


def test_classify_ncu_bottleneck_regimes() -> None:
    mem = classify_ncu_bottleneck(
        {
            "sm_throughput_percent": 28.0,
            "dram_throughput_percent": 82.0,
            "l2_throughput_percent": 40.0,
            "occupancy": 64.0,
        }
    )
    assert mem["regime"] == "memory_bandwidth_bound"
    assert any("HBM" in rec or "FP4" in rec for rec in mem["recommendations"])

    comp = classify_ncu_bottleneck(
        {
            "sm_throughput_percent": 84.0,
            "dram_throughput_percent": 31.0,
            "occupancy": 55.0,
        }
    )
    assert comp["regime"] == "compute_or_tensor_core_bound"

    spill = classify_ncu_bottleneck(
        {
            "sm_throughput_percent": 40.0,
            "dram_throughput_percent": 45.0,
            "local_mem_spill_bytes": 128.0,
        }
    )
    assert spill["regime"] == "register_spill_bound"

    low_occ = classify_ncu_bottleneck(
        {
            "sm_throughput_percent": 22.0,
            "dram_throughput_percent": 20.0,
            "occupancy": 18.0,
        }
    )
    assert low_occ["regime"] == "occupancy_or_register_bound"


def test_classify_nsys_bottleneck_launch_storm_and_hotspot() -> None:
    storm = classify_nsys_bottleneck(
        {
            "tiny_add": {"name": "tiny_add", "total_time_ns": 320_000.0, "instances": 80},
            "tiny_norm": {"name": "tiny_norm", "total_time_ns": 180_000.0, "instances": 40},
        },
        {"cudaLaunchKernel": {"total_time_ns": 250_000.0, "num_calls": 120}},
    )
    assert storm["regime"] == "launch_latency_bound"
    assert storm["total_kernel_launches"] == 120
    assert any("CUDA Graph" in r or "fuse" in r.lower() for r in storm["recommendations"])

    hotspot = classify_nsys_bottleneck(
        {
            "flashinfer_gemm": {"total_time_ns": 4_000_000.0, "instances": 10},
            "epilogue": {"total_time_ns": 500_000.0, "instances": 10},
        },
        {"cudaLaunchKernel": {"total_time_ns": 50_000.0, "num_calls": 20}},
    )
    assert hotspot["regime"] == "dominant_kernel_hotspot"
    assert hotspot["top_kernels"][0]["name"] == "flashinfer_gemm"
    assert hotspot["top_kernels"][0]["share_pct"] > 80.0


def test_evaluate_benchmark_profile_metrics_pass_and_warn() -> None:
    good = evaluate_benchmark_profile_metrics(
        {
            "nsys": {"total_gpu_time_ms": 10.0},
            "ncu": {
                "kernel_time_ms": 0.80,
                "sm_throughput_percent": 24.0,
                "dram_throughput_percent": 80.0,
                "occupancy": 60.0,
            },
        },
        {
            "nsys": {"total_gpu_time_ms": 2.5},
            "ncu": {
                "kernel_time_ms": 0.20,
                "sm_throughput_percent": 76.0,
                "dram_throughput_percent": 42.0,
                "occupancy": 68.0,
            },
        },
        baseline_time_ms=1.0,
        optimized_time_ms=0.25,
        speedup=4.0,
    )
    assert good["status"] == "PASS"
    assert good["deltas"]["nsys_gpu_time_delta_pct"] == -75.0
    assert good["deltas"]["sm_throughput_delta_pp"] == 52.0
    assert "memory_bandwidth_bound -> compute_or_tensor_core_bound" in good["summary"]

    warn = evaluate_benchmark_profile_metrics(
        {"nsys": {"total_gpu_time_ms": 1.0}},
        {"nsys": {"total_gpu_time_ms": 2.0}},
        baseline_time_ms=1.0,
        optimized_time_ms=0.5,
        speedup=2.0,
    )
    assert warn["status"] == "WARN"
    assert len(warn["warnings"]) == 1


def test_explain_profile_artifact_on_ncu_csv_and_results_json(tmp_path: Path) -> None:
    csv_path = tmp_path / "sample.ncu-raw.csv"
    csv_path.write_text(
        '"ID","Kernel Name","Block Size","Grid Size","gpu__time_duration.avg","gpu__time_duration.sum",'
        '"sm__throughput.avg.pct_of_peak_sustained_elapsed","gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",'
        '"lts__throughput.avg.pct_of_peak_sustained_elapsed","sm__warps_active.avg.pct_of_peak_sustained_active"\n'
        '"","","","","us","us","%","%","%","%"\n'
        '"0","mhc4_mix_kernel","(256,1,1)","(512,1,1)","18.5","185.0","28.0","81.5","44.0","62.0"\n',
        encoding="utf-8",
    )
    explained = explain_profile_artifact(csv_path)
    assert explained["success"] is True
    assert explained["mode"] == "ncu_single"
    assert explained["ncu_diagnosis"]["regime"] == "memory_bandwidth_bound"
    assert "Profiler Deep-Dive" in explained["markdown_summary"]

    results_json = tmp_path / "benchmark_test_results.json"
    results_json.write_text(
        json.dumps(
            {
                "results": [
                    {
                        "chapter": "labs_decode_optimization",
                        "benchmarks": [
                            {
                                "example": "mhc4",
                                "baseline_time_ms": 0.67,
                                "baseline_profiler_metrics": {
                                    "nsys": {"total_gpu_time_ms": 0.65},
                                    "ncu": {"sm_throughput_percent": 15.0, "dram_throughput_percent": 18.0},
                                },
                                "optimizations": [
                                    {
                                        "file": "optimized_mhc4.py",
                                        "time_ms": 0.08,
                                        "speedup": 8.25,
                                        "optimized_profiler_metrics": {
                                            "nsys": {"total_gpu_time_ms": 0.08},
                                            "ncu": {"sm_throughput_percent": 42.0, "dram_throughput_percent": 74.0},
                                        },
                                    }
                                ],
                            }
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    json_res = explain_profile_artifact(results_json)
    assert json_res["success"] is True
    assert json_res["mode"] == "benchmark_results_json"
    assert json_res["profiled_benchmarks"] == 1
    assert json_res["benchmarks"][0]["evaluation"]["status"] == "PASS"

    # CLI explain round-trip (JSON & Markdown)
    runner = CliRunner()
    cli_md = runner.invoke(cli_app, ["profile", "explain", str(csv_path), "--format", "md"])
    assert cli_md.exit_code == 0, cli_md.output
    assert "memory_bandwidth_bound" in cli_md.output

    cli_json = runner.invoke(cli_app, ["profile", "explain", str(results_json), "--format", "json"])
    assert cli_json.exit_code == 0, cli_json.output
    parsed_cli = json.loads(cli_json.output)
    assert parsed_cli["profiled_benchmarks"] == 1

    # MCP profile_explain round-trip
    server = mcp_server.MCPServer()
    mcp_res = server.call_tool("profile_explain", {"path": str(csv_path)})
    envelope = json.loads(mcp_res.content[0]["text"])
    assert envelope["result"]["success"] is True
    assert envelope["result"]["ncu_diagnosis"]["regime"] == "memory_bandwidth_bound"
