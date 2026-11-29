from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

from typer.testing import CliRunner

from core.analysis import performance_analyzer
from core.analysis.performance_analyzer import load_benchmark_data
from core.analysis.regressions import compare_suite_summaries, render_regression_summary
from core.analysis.reporting import generate_report
from core.api import handlers
from core.benchmark import bench_commands
from core.benchmark.expectations import COMPARISON_VERIFICATION_VERSION
from core.benchmark.suites.tier1 import (
    Tier1SuiteDefinition,
    Tier1Target,
    build_tier1_suite_summary,
)
from core.profile_artifacts import benchmark_export_rows, export_benchmarks_markdown
from mcp import mcp_server
from tests.comparison_fixtures import comparison_receipts


def _write_result(
    path: Path,
    *,
    run_id: str | None,
    timestamp: str,
    benchmark: dict,
    header_cohort: bool = False,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_id": run_id,
        "timestamp": timestamp,
        "results": [{"chapter": "ch01", "benchmarks": [benchmark]}],
    }
    if header_cohort:
        payload.update(hardware_key="cpu", validity_profile="strict")
    path.write_text(json.dumps(payload), encoding="utf-8")


def _verified_success() -> dict:
    return {
        "example": "gemm",
        "status": "succeeded",
        "hardware_key": "cpu",
        "validity_profile": "strict",
        "baseline_time_ms": 10.0,
        "best_speedup": 2.0,
        "optimizations": [
            {
                "status": "succeeded",
                "time_ms": 5.0,
                "speedup": 2.0,
                **comparison_receipts(),
            }
        ],
    }


def test_tier1_failure_attribution_reaches_comparison_and_markdown(tmp_path: Path) -> None:
    result = tmp_path / "result.json"
    failed = {
        "example": "gemm",
        "status": "failed_error",
        "hardware_key": "cpu",
        "validity_profile": "strict",
        "hardware_attribution_scope": "selected_baseline",
        "hardware_attribution_error": "The optimized arm emitted no device receipt",
        "error": "Intentional optimized setup failure",
    }
    _write_result(
        result,
        run_id="current",
        timestamp="2026-11-28T12:00:00Z",
        benchmark=failed,
    )
    suite = Tier1SuiteDefinition(
        name="tier1",
        version=1,
        description="Failure attribution fixture",
        history_root="artifacts/history/tier1",
        default_profile="minimal",
        default_output_format="json",
        targets=[
            Tier1Target(
                key="gemm",
                target="ch01:gemm",
                category="latency",
                rationale="Exercise scoped failure reporting",
            )
        ],
    )

    current = build_tier1_suite_summary(result, suite, run_id="current")
    target = current["targets"][0]
    assert target["error"] == failed["error"]
    assert target["hardware_attribution_scope"] == "selected_baseline"
    assert target["hardware_attribution_error"] == failed["hardware_attribution_error"]

    baseline = {
        "run_id": "prior",
        "targets": [
            {
                "target": "ch01:gemm",
                "status": "succeeded",
                "hardware_key": "cpu",
                "validity_profile": "strict",
            }
        ],
    }
    comparison = compare_suite_summaries(current, baseline)
    (regression,) = comparison["regressions"]
    assert regression["error"] == failed["error"]
    assert regression["hardware_attribution_scope"] == "selected_baseline"
    assert regression["hardware_attribution_error"] == failed["hardware_attribution_error"]

    markdown = render_regression_summary(current, baseline, comparison)
    assert "| Attribution scope | Failure | Attribution error |" in markdown
    assert "selected_baseline" in markdown
    assert failed["error"] in markdown
    assert failed["hardware_attribution_error"] in markdown
    assert (
        "| `ch01:gemm` | status | succeeded | failed_error |  | selected_baseline | "
        "Intentional optimized setup failure | The optimized arm emitted no device receipt |"
    ) in markdown


def test_versionless_header_rows_do_not_retire_current_evidence_but_scoped_failure_does(
    tmp_path: Path,
) -> None:
    artifacts = tmp_path / "artifacts"
    _write_result(
        artifacts / "01-prior" / "benchmark_test_results.json",
        run_id="prior-current-contract",
        timestamp="2026-11-28T10:00:00Z",
        benchmark=_verified_success(),
    )

    versionless = comparison_receipts()
    versionless.pop("comparison_verification_version")
    _write_result(
        artifacts / "02-versionless-success" / "benchmark_test_results.json",
        run_id="versionless-success",
        timestamp="2026-11-28T11:00:00Z",
        header_cohort=True,
        benchmark={
            "example": "gemm",
            "status": "succeeded",
            "baseline_time_ms": 9.0,
            "best_speedup": 3.0,
            "optimizations": [
                {
                    "status": "succeeded",
                    "time_ms": 3.0,
                    "speedup": 3.0,
                    **versionless,
                }
            ],
        },
    )
    _write_result(
        artifacts / "03-versionless-failure" / "benchmark_test_results.json",
        run_id="versionless-failure",
        timestamp="2026-11-28T12:00:00Z",
        header_cohort=True,
        benchmark={
            "example": "gemm",
            "status": "failed_error",
            "error": "Legacy failure with only a run-header cohort",
        },
    )

    historical = load_benchmark_data(bench_roots=[tmp_path])
    (current,) = historical["current_outcomes"]
    assert current["run_id"] == "prior-current-contract"
    assert historical["superseded_benchmarks"] == []
    assert current["newer_unattributed_attempt"]["status"] == "failed_error"
    assert current["newer_unattributed_attempt"]["run_id"] == "versionless-failure"
    assert {Path(row["source_file"]).parent.name for row in historical["unattributed_history"]} == {
        "02-versionless-success",
        "03-versionless-failure",
    }
    for row in historical["unattributed_history"]:
        assert row["evidence_scope"] == "unattributed_history"
        assert "hardware_key" not in row
        assert row["source_file"].endswith("benchmark_test_results.json")
    by_source = {
        Path(row["source_file"]).parent.name: row
        for row in historical["unattributed_history"]
    }
    assert by_source["02-versionless-success"]["reported_status"] == "succeeded"
    assert by_source["03-versionless-failure"]["reported_status"] == "failed_error"

    _write_result(
        artifacts / "04-scoped-failure" / "benchmark_test_results.json",
        run_id="scoped-current-failure",
        timestamp="2026-11-28T13:00:00Z",
        benchmark={
            "example": "gemm",
            "status": "failed_error",
            "hardware_key": "cpu",
            "validity_profile": "strict",
            "hardware_attribution_scope": "measured_baseline",
            "baseline_time_ms": 8.0,
            "error": "Current optimized arm failed after baseline timing",
        },
    )

    with_current_failure = load_benchmark_data(bench_roots=[tmp_path])
    (current_failure,) = with_current_failure["current_outcomes"]
    assert current_failure["run_id"] == "scoped-current-failure"
    assert current_failure["status"] == "failed_error"
    assert current_failure["hardware_attribution_scope"] == "measured_baseline"
    assert current_failure["error"] == "Current optimized arm failed after baseline timing"
    (superseded,) = with_current_failure["superseded_benchmarks"]
    assert superseded["run_id"] == "prior-current-contract"
    assert superseded["newer_diagnostic"]["run_id"] == "scoped-current-failure"
    assert superseded["newer_diagnostic"]["hardware_attribution_scope"] == "measured_baseline"


def test_earlier_comparison_version_has_an_accurate_history_reason(tmp_path: Path) -> None:
    benchmark = _verified_success()
    benchmark["optimizations"][0]["comparison_verification_version"] = (
        COMPARISON_VERIFICATION_VERSION - 1
    )
    result = tmp_path / "benchmark_test_results.json"
    _write_result(
        result,
        run_id="older-contract",
        timestamp="2026-11-27T00:00:00Z",
        benchmark=benchmark,
    )

    data = load_benchmark_data(data_file=result)

    (historical,) = data["unattributed_history"]
    assert historical["status"] == "unqualified"
    assert historical["reported_status"] == "succeeded"
    assert historical["history_reason"] == (
        "Historical comparison uses earlier verification contract version "
        f"{COMPARISON_VERIFICATION_VERSION - 1}"
    )
    assert historical["error"] == "No verified optimization with measured timings and speedup"


def _torchrun_receipt() -> dict:
    return {
        "hardware_key": "2x_b200",
        "world_size": 2,
        "devices_by_rank": {
            "0": {
                "device_type": "cuda",
                "ordinal": 0,
                "model": "NVIDIA B200",
                "uuid": "GPU-00000000-0000-0000-0000-000000000001",
            },
            "1": {
                "device_type": "cuda",
                "ordinal": 1,
                "model": "NVIDIA B200",
                "uuid": "GPU-00000000-0000-0000-0000-000000000002",
            },
        },
    }


def test_newer_unattributed_attempt_is_visible_without_retiring_the_cohort(
    tmp_path: Path,
    monkeypatch,
) -> None:
    artifacts = tmp_path / "artifacts"
    receipt = _torchrun_receipt()
    older = artifacts / "older" / "benchmark_test_results.json"
    newer = artifacts / "newer" / "benchmark_test_results.json"
    _write_result(
        older,
        run_id="older-qualified",
        timestamp="2026-11-28T10:00:00Z",
        benchmark={
            "example": "distributed",
            "status": "succeeded",
            "hardware_key": "2x_b200",
            "validity_profile": "strict",
            "torchrun_hardware": receipt,
            "baseline_time_ms": 10.0,
            "best_speedup": 2.0,
            "optimizations": [
                {
                    "status": "succeeded",
                    "time_ms": 5.0,
                    "speedup": 2.0,
                    "torchrun_hardware": receipt,
                    **comparison_receipts(),
                }
            ],
        },
    )
    _write_result(
        newer,
        run_id="newer-failed",
        timestamp="2026-11-28T11:00:00Z",
        benchmark={
            "example": "distributed",
            "status": "failed_error",
            "hardware_key": None,
            "validity_profile": "strict",
            "torchrun_attempt": {
                "requested_local_world_size": 2,
                "requested_nodes": "1",
                "coordinator_device": "cuda:0",
            },
            "hardware_attribution_error": "No measured torchrun rank device receipts were retained",
            "error": "NCCL initialization failed before rank receipts",
        },
    )

    data = load_benchmark_data(bench_roots=[tmp_path])

    (qualified,) = data["benchmarks"]
    assert qualified["run_id"] == "older-qualified"
    assert qualified["hardware_key"] == "2x_b200"
    assert data["superseded_benchmarks"] == []
    attempt = qualified["newer_unattributed_attempt"]
    assert attempt == {
        "status": "failed_error",
        "hardware_label": "hardware unknown",
        "run_id": "newer-failed",
        "source_file": str(newer),
        "source_timestamp": "2026-11-28T11:00:00Z",
        "error": "NCCL initialization failed before rank receipts",
        "hardware_attribution_error": "No measured torchrun rank device receipts were retained",
        "history_reason": (
            "Failure has inconsistent or incomplete target-specific hardware attribution: "
            "No measured torchrun rank device receipts were retained"
        ),
        "requested_local_world_size": 2,
        "requested_nodes": "1",
        "requested_world_size": 2,
        "retirement_policy": "matching_recorded_workload",
    }
    assert "hardware_key" not in attempt
    assert benchmark_export_rows(data) == [("current", qualified)]

    markdown = export_benchmarks_markdown(data)
    assert "failed_error unattributed attempt" in markdown
    assert "hardware unknown" in markdown
    assert "requested size 2" in markdown
    assert "NCCL initialization failed before rank receipts" in markdown

    html_path = generate_report(data, tmp_path / "report.html", format="html")
    html = html_path.read_text(encoding="utf-8")
    assert "Newer unattributed attempt failed_error from newer-failed" in html
    assert "Newer attempt hardware: unknown" in html
    assert "Newer attempt error: NCCL initialization failed before rank receipts" in html
    assert "Attribution error: No measured torchrun rank device receipts were retained" in html
    assert "Requested world size: 2" in html

    monkeypatch.setattr(
        handlers,
        "get_engine",
        lambda: SimpleNamespace(benchmark=SimpleNamespace(data=lambda: data)),
    )
    api_payload = handlers.benchmark_data({"page_size": 10})
    assert api_payload["benchmarks"][0]["newer_unattributed_attempt"] == attempt

    monkeypatch.setattr(bench_commands, "load_benchmark_results", lambda _data_file: data)
    cli_result = CliRunner().invoke(
        bench_commands.app,
        ["triage", "--data-file", str(older), "--json"],
    )
    assert cli_result.exit_code == 0, cli_result.output
    cli_payload = json.loads(cli_result.stdout)
    assert cli_payload["newer_unattributed_attempts"][0]["newer_unattributed_attempt"] == attempt
    cli_text = CliRunner().invoke(
        bench_commands.app,
        ["triage", "--data-file", str(older)],
    )
    assert cli_text.exit_code == 0, cli_text.output
    assert "CURRENT HARDWARE-UNKNOWN ATTEMPTS (1 found)" in cli_text.stdout
    assert "Current attempt: failed_error (newer-failed)" in cli_text.stdout
    assert "Requested world size: 2" in cli_text.stdout
    assert "Error: NCCL initialization failed before rank receipts" in cli_text.stdout
    assert (
        "Attribution error: No measured torchrun rank device receipts were retained"
        in cli_text.stdout
    )

    monkeypatch.setattr(performance_analyzer, "load_benchmark_data", lambda _path: data)
    mcp_payload = mcp_server.tool_benchmark_triage({"data_file": str(older)})
    assert mcp_payload["newer_unattributed_attempts"][0]["newer_unattributed_attempt"] == attempt

    mcp_csv = tmp_path / "mcp-export.csv"
    mcp_server.tool_benchmark_export(
        {"data_file": str(older), "format": "csv", "output": str(mcp_csv)}
    )
    with mcp_csv.open(newline="", encoding="utf-8") as stream:
        (mcp_row,) = csv.DictReader(stream)
    assert json.loads(mcp_row["newer_unattributed_attempt"]) == attempt
