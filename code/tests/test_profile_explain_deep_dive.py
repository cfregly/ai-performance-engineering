"""Unit tests for deep-dive nsys/ncu evaluation, CLI profile explain, and MCP profile_explain."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from cli.aisp import app as cli_app
from core.profile_insights import (
    classify_ncu_bottleneck,
    classify_nsys_bottleneck,
    evaluate_benchmark_profile_metrics,
    explain_profile_artifact,
)
from mcp import mcp_server


def _explain_with_cli_and_mcp(path: Path, **options: bool) -> dict:
    flags = [f"--{key.replace('_', '-')}" for key, enabled in options.items() if enabled]
    cli = CliRunner().invoke(cli_app, ["profile", "explain", str(path), "--format", "json", *flags])
    assert cli.exit_code == 0, cli.output
    result = json.loads(cli.output)
    response = mcp_server.MCPServer().call_tool("profile_explain", {"path": str(path), **options})
    mcp_result = json.loads(response.content[0]["text"])["result"]
    assert result["success"] is mcp_result["success"] is True
    for key in ("result_scope", "ncu_diagnosis", "per_kernel_diagnosis", "next_steps"):
        assert mcp_result[key] == result[key]
    assert mcp_result.get("warnings") == result.get("warnings")
    return result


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


@pytest.mark.parametrize(
    "partial",
    [
        {"sm_throughput_pct": 15.0, "occupancy_pct": 10.0},
        {"sm_throughput_pct": 80.0},
        {"dram_throughput_pct": 80.0},
        {"l2_throughput_pct": 90.0},
        {"sm_throughput_pct": 0.0, "dram_throughput_pct": 0.0},
    ],
)
def test_partial_ncu_metrics_cannot_establish_a_bottleneck(partial: dict) -> None:
    diagnosis = classify_ncu_bottleneck(partial)
    assert diagnosis["regime"] == "insufficient_metrics"
    assert diagnosis["evidence"]
    assert all(diagnosis["metrics"][key] == value for key, value in partial.items())


@pytest.mark.parametrize(
    ("counters", "expected"),
    [
        ({}, "insufficient_metrics"),
        ({"dram_throughput_pct": 95.0}, "insufficient_metrics"),
        ({"sm_throughput_pct": 75.0}, "insufficient_metrics"),
        ({"sm_throughput_pct": 40.0, "dram_throughput_pct": 95.0}, "memory_bandwidth_bound"),
        ({"sm_throughput_pct": 60.0, "dram_throughput_pct": 40.0}, "compute_or_tensor_core_bound"),
    ],
)
def test_tensor_core_utilization_requires_sm_and_dram_for_diagnosis(counters: dict, expected: str) -> None:
    result = classify_ncu_bottleneck({"tensor_core_utilization": 65.0, **counters})
    assert result["metrics"]["tensor_core_pct"] == 65.0
    assert result["regime"] == expected


def test_explain_ch09_metrics_keeps_missing_counters_distinct_from_zero(tmp_path: Path) -> None:
    path = tmp_path / "ch09.csv"
    path.write_text(
        "ID,Kernel Name,sm__throughput.avg.pct_of_peak_sustained_elapsed,"
        "sm__warps_active.avg.pct_of_peak_sustained_active,dram__bytes_read.sum.per_second,"
        "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed,"
        "lts__throughput.avg.pct_of_peak_sustained_elapsed,gpu__time_duration.avg\n"
        ",,%,%,byte/s,%,%,us\n"
        "0,partial,0,15,1024,,,\n"
        "1,measured,0,50,0,0,0,0\n",
        encoding="utf-8",
    )
    result = _explain_with_cli_and_mcp(path)
    partial, measured = result["per_kernel_diagnosis"]
    assert partial["regime"] == "insufficient_metrics"
    assert partial["avg_time_ms"] is None and partial["total_time_ms"] is None
    assert partial["metrics"]["dram_throughput_pct"] is None
    assert partial["metrics"]["l2_throughput_pct"] is None
    assert measured["regime"] == "latency_or_underutilized"
    assert measured["avg_time_ms"] == measured["metrics"]["kernel_time_ms"] == 0.0
    assert measured["total_time_ms"] is None
    assert measured["metrics"]["dram_throughput_pct"] == 0.0
    assert measured["metrics"]["l2_throughput_pct"] == 0.0


def test_explain_ncu_range_keeps_duration_and_advice_at_range_scope(tmp_path: Path) -> None:
    baseline = tmp_path / "baseline"
    optimized = tmp_path / "optimized"
    baseline.mkdir()
    optimized.mkdir()
    report = baseline / "baseline_app_range_ncu.csv"
    report.write_text(
        "ID,Kernel Name,Id:Domain:Start/Stop_Range:PL_Type:PL_Value:CLR_Type:Color:Msg_Type:Msg,"
        "gpu__time_duration.avg,sm__throughput.avg.pct_of_peak_sustained_elapsed,"
        "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed\n"
        ",,,ns,%,%\n"
        "0,range,0:<default domain>:compute_kernel:profile:none:none:none:none:none:none,123480704,10,85\n",
        encoding="utf-8",
    )
    result = _explain_with_cli_and_mcp(report)
    assert result["result_scope"] == "range"
    assert result["range_summary"]["nvtx_range"] == "compute_kernel:profile"
    assert result["coverage_policy"] == "range_row_only_unverified"
    assert result["per_kernel_diagnosis"] == []
    assert result["ncu_diagnosis"]["regime"] == "range_only"
    assert result["ncu_diagnosis"]["metrics"]["kernel_time_ms"] is None
    assert result["ncu_diagnosis"]["metrics"]["range_time_ms"] == pytest.approx(123.480704)
    assert "compute_kernel:profile" in result["markdown_summary"]
    assert len(result["next_steps"]) == 1
    assert "kernel-scoped report" in result["next_steps"][0]
    assert not result.get("warnings")
    requested = _explain_with_cli_and_mcp(report, include_source=True, include_disassembly=True)
    warning, = requested["warnings"]
    assert "source" in warning and "SASS" in warning and "range" in warning
    assert warning in requested["markdown_summary"]
    assert "ncu_sources" not in requested and "ncu_disassembly" not in requested

    (optimized / "optimized_app_range_ncu.csv").write_text(
        report.read_text(encoding="utf-8").replace("123480704", "246961408"), encoding="utf-8"
    )
    pair = explain_profile_artifact(tmp_path)
    assert pair["ncu_diagnosis"]["regime"] == "range_only"
    assert pair["ncu_diagnosis"]["metrics"]["range_time_ms"] == pytest.approx(246.961408)
    assert pair["profile_evaluation"]["deltas"]["ncu_kernel_time_delta_pct"] is None
    assert pair["next_steps"] == result["next_steps"]
    pair_details = explain_profile_artifact(tmp_path, include_disassembly=True)
    pair_warning, = pair_details["warnings"]
    assert "SASS" in pair_warning and "source" not in pair_warning
    compared = CliRunner().invoke(cli_app, ["profile", "compare-ncu", str(tmp_path), "--include-ncu-details"])
    assert compared.exit_code == 0, compared.output
    comparison = json.loads(compared.output)
    assert comparison["warnings"] == [warning]
    assert warning in comparison["markdown_summary"]


def _assert_ncu_rejection(path: Path, command: str, expected_error: str) -> None:
    cli = CliRunner().invoke(cli_app, ["profile", command, str(path)])
    assert cli.exit_code == 1, cli.output
    tool, key = ("profile_explain", "path") if command == "explain" else ("compare_ncu", "profiles_dir")
    response = mcp_server.MCPServer().call_tool(tool, {key: str(path)})
    assert response.is_error
    for result in (json.loads(cli.output), json.loads(response.content[0]["text"])["result"]):
        assert expected_error in result["error"]
        assert result["success"] is False
        assert "profile_evaluation" not in result and "deltas" not in result
        assert "range_comparison" not in result and "kernel_comparison" not in result


@pytest.mark.parametrize("command", ["explain", "compare-ncu"])
def test_profile_tools_reject_mixed_ncu_scope_pairs(tmp_path: Path, command: str) -> None:
    header = (
        "ID,Kernel Name,Id:Domain:Start/Stop_Range:PL_Type:PL_Value:CLR_Type:Color:Msg_Type:Msg,"
        "Metric Name,Metric Unit,Metric Value\n"
    )
    (tmp_path / "baseline_ncu.csv").write_text(
        header + "0,range,0:<default domain>:compute_kernel:profile:none:none:none:none:none:none,"
        "gpu__time_duration.avg,ns,1000\n",
        encoding="utf-8",
    )
    (tmp_path / "optimized_ncu.csv").write_text(
        header + "0,matmul,,gpu__time_duration.avg,ns,700\n", encoding="utf-8"
    )
    _assert_ncu_rejection(tmp_path, command, "result scopes differ")


def test_profile_explain_rejects_a_header_without_kernel_rows(tmp_path: Path) -> None:
    path = tmp_path / "empty.csv"
    path.write_text("ID,Kernel Name,gpu__time_duration.avg\n", encoding="utf-8")
    _assert_ncu_rejection(path, "explain", "No kernel rows found")


def test_benchmark_range_times_do_not_generate_kernel_regressions() -> None:
    evaluation = evaluate_benchmark_profile_metrics(
        {"ncu": {"range_time_ms": 1.0}},
        {"ncu": {"range_time_ms": 2.0, "local_mem_spill_bytes": 128.0}},
    )
    assert evaluation["optimized_diagnosis"]["metrics"]["range_time_ms"] == 2.0
    assert evaluation["deltas"]["ncu_kernel_time_delta_pct"] is None
    assert not evaluation["warnings"]


def test_mixed_scope_metrics_cannot_form_performance_deltas() -> None:
    evaluation = evaluate_benchmark_profile_metrics(
        {"ncu": {"kernel_time_ms": 1.0, "sm_throughput_pct": 30.0, "occupancy": 55.0}},
        {"ncu": {"result_scope": "range", "gpu__time_duration.avg": 0.0, "sm_throughput_pct": 5.0, "occupancy": 0.0}},
    )
    assert evaluation["optimized_diagnosis"]["metrics"]["range_time_ms"] == 0.0
    assert evaluation["optimized_diagnosis"]["metrics"]["kernel_time_ms"] is None
    assert evaluation["deltas"]["sm_throughput_delta_pp"] is None
    assert evaluation["deltas"]["occupancy_delta_pp"] is None
    assert not evaluation["warnings"]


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

    result = _explain_with_cli_and_mcp(csv_path)
    assert result["ncu_diagnosis"]["regime"] == "memory_bandwidth_bound"
    kernel, = result["per_kernel_diagnosis"]
    assert kernel["kernel"] == "mhc4_mix_kernel"
    assert kernel["avg_time_ms"] == pytest.approx(0.0185)
    assert kernel["total_time_ms"] == pytest.approx(0.185)
    assert kernel["launches"] is None
    assert "mhc4_mix_kernel" in cli_md.output
    assert "0.0185 ms" in cli_md.output and "0.185 ms" in cli_md.output
