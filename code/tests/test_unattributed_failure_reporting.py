from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from core.analysis import performance_analyzer
from core.analysis.performance_analyzer import load_benchmark_data
from core.benchmark import bench_commands
from mcp import mcp_server
from tests.comparison_fixtures import comparison_receipts


def _write_result(
    path: Path,
    *,
    run_id: str,
    timestamp: str,
    benchmarks: list[dict],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "run_id": run_id,
                "timestamp": timestamp,
                "results": [{"chapter": "ch01", "benchmarks": benchmarks}],
            }
        ),
        encoding="utf-8",
    )


def _qualified_result(hardware_key: str) -> dict:
    return {
        "example": "gemm",
        "status": "succeeded",
        "hardware_key": hardware_key,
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


def _unattributed_failure() -> dict:
    return {
        "example": "gemm",
        "status": "failed_error",
        "hardware_key": None,
        "validity_profile": "strict",
        "error": "Worker exited before publishing rank receipts",
        "hardware_attribution_error": "No measured rank device receipts were retained",
        "torchrun_attempt": {
            "requested_local_world_size": 2,
            "requested_nodes": "1",
        },
    }


def _torchrun_receipt(*, reverse: bool = False) -> dict:
    uuids = [
        "GPU-00000000-0000-0000-0000-000000000001",
        "GPU-00000000-0000-0000-0000-000000000002",
    ]
    if reverse:
        uuids.reverse()
    return {
        "hardware_key": "2x_b200",
        "world_size": 2,
        "devices_by_rank": {
            str(rank): {
                "device_type": "cuda",
                "ordinal": rank,
                "model": "NVIDIA B200",
                "uuid": uuid,
            }
            for rank, uuid in enumerate(uuids)
        },
    }


def test_one_unattributed_failure_is_counted_and_detailed_without_a_cohort(
    tmp_path: Path,
) -> None:
    path = tmp_path / "benchmark_test_results.json"
    _write_result(
        path,
        run_id="failed-only",
        timestamp="2026-11-28T13:00:00Z",
        benchmarks=[_unattributed_failure()],
    )

    data = load_benchmark_data(data_file=path)

    assert data["benchmarks"] == []
    assert data["current_outcomes"] == []
    assert data["summary"]["unattributed_failure_count"] == 1
    assert data["summary"]["unattributed_status_counts"] == {"failed_error": 1}
    (failure,) = data["unattributed_failures"]
    assert failure["benchmark"] == "ch01:gemm"
    assert failure["status"] == "failed_error"
    assert failure["hardware_label"] == "hardware unknown"
    assert failure["error"] == "Worker exited before publishing rank receipts"
    assert failure["requested_world_size"] == 2

    cli_json = CliRunner().invoke(
        bench_commands.app,
        ["triage", "--data-file", str(path), "--json"],
    )
    assert cli_json.exit_code == 0, cli_json.output
    cli_payload = json.loads(cli_json.stdout)
    assert cli_payload["summary"]["failed"] == 0
    assert cli_payload["summary"]["unattributed_failure_count"] == 1
    assert cli_payload["unattributed_failures"] == [failure]
    assert len(cli_payload["newer_unattributed_attempts"]) == 1
    assert cli_payload["newer_unattributed_attempts"][0]["hardware_label"] == (
        "hardware unknown"
    )

    cli_text = CliRunner().invoke(
        bench_commands.app,
        ["triage", "--data-file", str(path)],
    )
    assert cli_text.exit_code == 0, cli_text.output
    assert "0 attributed failed, 1 hardware-unknown failed" in cli_text.stdout
    assert "Worker exited before publishing rank receipts" in cli_text.stdout

    mcp_payload = mcp_server.tool_benchmark_triage({"data_file": str(path)})
    assert mcp_payload["summary"]["failed"] == 0
    assert mcp_payload["summary"]["unattributed_failure_count"] == 1
    assert mcp_payload["unattributed_failures"] == [failure]
    assert len(mcp_payload["newer_unattributed_attempts"]) == 1
    assert "1 hardware-unknown failed benchmark attempt" in mcp_payload[
        "next_steps_summary"
    ]


def test_one_newer_failure_is_not_duplicated_across_two_qualified_cohorts(
    tmp_path: Path,
    monkeypatch,
) -> None:
    artifacts = tmp_path / "artifacts"
    b200 = artifacts / "b200" / "benchmark_test_results.json"
    h100 = artifacts / "h100" / "benchmark_test_results.json"
    failed = artifacts / "failed" / "benchmark_test_results.json"
    _write_result(
        b200,
        run_id="b200-qualified",
        timestamp="2026-11-28T10:00:00Z",
        benchmarks=[_qualified_result("b200")],
    )
    _write_result(
        h100,
        run_id="h100-qualified",
        timestamp="2026-11-28T11:00:00Z",
        benchmarks=[_qualified_result("h100")],
    )
    _write_result(
        failed,
        run_id="newer-failed",
        timestamp="2026-11-28T12:00:00Z",
        benchmarks=[_unattributed_failure()],
    )

    data = load_benchmark_data(bench_roots=[tmp_path])

    assert {row["hardware_key"] for row in data["benchmarks"]} == {"b200", "h100"}
    assert data["summary"]["qualified"] == 2
    assert data["summary"]["unattributed_failure_count"] == 1
    assert len(data["unattributed_attempts"]) == 1
    assert len(data["unattributed_failures"]) == 1
    for row in data["benchmarks"]:
        assert row["newer_unattributed_attempt"]["hardware_label"] == "hardware unknown"
        assert row["newer_unattributed_attempt"]["run_id"] == "newer-failed"

    monkeypatch.setattr(bench_commands, "load_benchmark_results", lambda _path: data)
    cli = CliRunner().invoke(
        bench_commands.app,
        ["triage", "--data-file", str(b200), "--json"],
    )
    assert cli.exit_code == 0, cli.output
    cli_payload = json.loads(cli.stdout)
    assert cli_payload["summary"]["qualified"] == 2
    assert cli_payload["summary"]["unattributed_failure_count"] == 1
    assert len(cli_payload["newer_unattributed_attempts"]) == 1

    monkeypatch.setattr(performance_analyzer, "load_benchmark_data", lambda _path: data)
    mcp_payload = mcp_server.tool_benchmark_triage({"data_file": str(b200)})
    assert mcp_payload["summary"]["passed"] == 2
    assert mcp_payload["summary"]["unattributed_failure_count"] == 1
    assert len(mcp_payload["newer_unattributed_attempts"]) == 1
    assert mcp_payload["newer_unattributed_attempts"][0]["hardware_label"] == (
        "hardware unknown"
    )


def test_history_reasons_match_status_and_ignore_statusless_inventory(
    tmp_path: Path,
) -> None:
    path = tmp_path / "benchmark_test_results.json"
    _write_result(
        path,
        run_id="mixed-history",
        timestamp="2026-11-28T13:00:00Z",
        benchmarks=[
            {
                "example": "failed",
                "status": "failed_error",
                "hardware_key": None,
                "validity_profile": "strict",
                "error": "Launch failed",
            },
            {
                "example": "skipped",
                "status": "skipped_unsupported_hardware",
                "hardware_key": None,
                "validity_profile": "strict",
            },
            {
                "example": "inventory_only",
                "hardware_key": None,
                "validity_profile": "strict",
                "best_speedup": 99.0,
                "optimizations": [],
            },
            {
                "example": "mismatched",
                "status": "failed_error",
                "hardware_key": "2x_b200",
                "validity_profile": "strict",
                "torchrun_hardware": _torchrun_receipt(),
                "optimizations": [
                    {
                        "status": "failed_error",
                        "torchrun_hardware": _torchrun_receipt(reverse=True),
                    }
                ],
            },
        ],
    )

    data = load_benchmark_data(data_file=path)
    reasons = {row["name"]: row["history_reason"] for row in data["unattributed_history"]}

    assert reasons["failed"] == "Failure has no target-specific hardware attribution evidence"
    assert reasons["skipped"] == (
        "Skipped result has no target-specific hardware attribution evidence"
    )
    assert reasons["inventory_only"] == (
        "Statusless inventory row has no measured comparison or target-specific hardware "
        "attribution evidence"
    )
    assert reasons["mismatched"] == (
        "Failure has inconsistent or incomplete target-specific hardware attribution: "
        "An optimization placed torchrun ranks on different measured devices"
    )
    assert {attempt["benchmark"] for attempt in data["unattributed_attempts"]} == {
        "ch01:failed",
        "ch01:mismatched",
        "ch01:skipped",
    }
    assert "ch01:inventory_only" not in {
        attempt["benchmark"] for attempt in data["unattributed_attempts"]
    }
    assert data["summary"]["unattributed_status_counts"] == {
        "failed_error": 2,
        "skipped_unsupported_hardware": 1,
    }
