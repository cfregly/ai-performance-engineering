from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from typer.testing import CliRunner

import core.engine as engine_module
from core.analysis import performance_analyzer
from core.analysis.performance_analyzer import load_benchmark_data
from core.api import handlers
from core.benchmark import bench_commands
from core.benchmark.expectations import COMPARISON_VERIFICATION_VERSION
from core.perf_core import PerfCore
from mcp import mcp_server
from tests.comparison_fixtures import comparison_receipts


def _write_result(
    path: Path,
    *,
    run_id: str,
    timestamp: str,
    benchmarks: list[dict],
    visible_cuda_models: list[str | None] | None = None,
    run_status: dict | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "run_id": run_id,
                "timestamp": timestamp,
                **(run_status or {}),
                **(
                    {"hardware_inventory": {
                        "visible_cuda_device_count": len(visible_cuda_models),
                        "visible_cuda_models": visible_cuda_models,
                    }}
                    if visible_cuda_models is not None else {}
                ),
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


def _unattributed_failure(*, local_world_size: int = 2, nodes: str = "1") -> dict:
    return {
        "example": "gemm",
        "status": "failed_error",
        "hardware_key": None,
        "validity_profile": "strict",
        "error": "Worker exited before publishing rank receipts",
        "hardware_attribution_error": "No measured rank device receipts were retained",
        "torchrun_attempt": {
            "requested_local_world_size": local_world_size,
            "requested_nodes": nodes,
        },
    }


def _torchrun_receipt(*, reverse: bool = False, model: str = "b200") -> dict:
    uuids = [
        "GPU-00000000-0000-0000-0000-000000000001",
        "GPU-00000000-0000-0000-0000-000000000002",
    ]
    if reverse:
        uuids.reverse()
    return {
        "hardware_key": f"2x_{model}",
        "world_size": 2,
        "devices_by_rank": {
            str(rank): {
                "device_type": "cuda",
                "ordinal": rank,
                "model": f"NVIDIA {model.upper()}",
                "uuid": uuid,
            }
            for rank, uuid in enumerate(uuids)
        },
    }


def _qualified_torchrun_result(model: str = "b200") -> dict:
    receipt = _torchrun_receipt(model=model)
    result = _qualified_result(f"2x_{model}")
    result["torchrun_attempt"] = {
        "requested_local_world_size": 2,
        "requested_nodes": "1",
    }
    result["torchrun_hardware"] = receipt
    result["optimizations"][0]["torchrun_hardware"] = receipt
    return result


def test_one_unattributed_failure_is_counted_and_detailed_without_a_cohort(
    tmp_path: Path,
    monkeypatch,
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
    assert data["summary"]["unattributed_attempt_count"] == 1
    assert data["summary"]["unattributed_superseded_attempt_count"] == 0
    assert data["summary"]["unattributed_status_counts"] == {"failed_error": 1}
    assert data["newer_unattributed_attempts"] == []
    (failure,) = data["unattributed_failures"]
    assert failure["benchmark"] == "ch01:gemm"
    assert failure["status"] == "failed_error"
    assert failure["hardware_label"] == "hardware unknown"
    assert data["unattributed_attempt_history"][0]["recency"] == "current"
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
    assert cli_payload["newer_unattributed_attempts"] == []
    assert cli_payload["hardware_unknown_attempts"][0]["hardware_label"] == (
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
    assert len(mcp_payload["hardware_unknown_attempts"]) == 1
    assert mcp_payload["newer_unattributed_attempts"] == []
    assert "1 hardware-unknown failed benchmark attempt" in mcp_payload[
        "next_steps_summary"
    ]

    monkeypatch.setattr(
        handlers,
        "get_engine",
        lambda: SimpleNamespace(benchmark=SimpleNamespace(data=lambda: data)),
    )
    api_data = handlers.benchmark_data({"page_size": 10})
    api_overview = handlers.benchmark_overview({})
    mcp_overview = mcp_server.tool_benchmark_overview({})
    expected_count = mcp_payload["summary"]["unattributed_failure_count"]
    assert api_data["summary"]["unattributed_failure_count"] == expected_count
    assert api_overview["summary"]["unattributed_failure_count"] == expected_count == 1
    assert mcp_overview["summary"]["unattributed_failure_count"] == expected_count
    assert api_overview["summary"]["unattributed_status_counts"] == {
        "failed_error": 1
    }
    assert api_overview["status_counts"]["failed"] == 0
    assert api_overview["status_counts"]["hardware_unknown_failed"] == 1
    assert mcp_overview["status_counts"]["hardware_unknown_failed"] == 1
    assert mcp_overview["unattributed_failures"] == [failure]
    _assert_unattributed_report_parity(cli_payload, mcp_payload, api_overview, mcp_overview)

    from core.report_export import generate_html_report

    html = generate_html_report(data, {}, {}, {}, {}, {})
    assert (
        "<div class='stat'>0</div><div class='label'>Incomplete Runs</div>"
        in html
    )
    assert (
        "<div class='stat'>1</div><div class='label'>Hardware-Unknown Failures</div>"
        in html
    )


def _assert_unattributed_report_parity(first: dict, *other_payloads: dict) -> None:
    for field in (
        "unattributed_attempts", "hardware_unknown_attempts", "newer_unattributed_attempts",
        "unattributed_attempt_history", "unattributed_history", "unattributed_failures",
    ):
        for payload in other_payloads:
            assert payload[field] == first[field], field
    for field in (
        "unattributed_history_count", "unattributed_attempt_count",
        "unattributed_superseded_attempt_count", "unattributed_failure_count", "unattributed_status_counts",
    ):
        for payload in other_payloads:
            assert payload["summary"][field] == first["summary"][field], field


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
    unknown_failure = _unattributed_failure()
    unknown_failure.pop("torchrun_attempt")
    _write_result(
        failed,
        run_id="newer-failed",
        timestamp="2026-11-28T12:00:00Z",
        benchmarks=[unknown_failure],
    )

    data = load_benchmark_data(bench_roots=[tmp_path])

    assert {row["hardware_key"] for row in data["benchmarks"]} == {"b200", "h100"}
    assert data["summary"]["qualified"] == 2
    assert data["summary"]["unattributed_failure_count"] == 1
    assert len(data["unattributed_attempts"]) == 1
    assert len(data["newer_unattributed_attempts"]) == 1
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
    assert len(mcp_payload["hardware_unknown_attempts"]) == 1
    assert len(mcp_payload["newer_unattributed_attempts"]) == 1
    assert mcp_payload["newer_unattributed_attempts"][0]["hardware_label"] == (
        "hardware unknown"
    )
    _assert_unattributed_report_parity(cli_payload, mcp_payload)


def test_newer_unknown_and_attributed_attempts_leave_different_world_size_current(tmp_path: Path) -> None:
    for hour, (run_id, row) in enumerate((
        ("four-ranks-failed", _unattributed_failure(local_world_size=4)),
        ("two-ranks-failed", _unattributed_failure()),
        ("two-ranks-measured", _qualified_torchrun_result()),
    ), start=10):
        _write_result(
            tmp_path / "artifacts" / run_id / "benchmark_test_results.json",
            run_id=run_id, timestamp=f"2026-11-28T{hour}:00:00Z", benchmarks=[row],
        )

    data = load_benchmark_data(bench_roots=[tmp_path])
    (current,) = data["unattributed_failures"]
    assert current["run_id"] == "four-ranks-failed"
    assert current["requested_world_size"] == 4
    assert data["newer_unattributed_attempts"] == []
    history = {row["run_id"]: row for row in data["unattributed_attempt_history"]}
    assert history["four-ranks-failed"]["recency"] == "current"
    assert history["two-ranks-failed"]["superseded_by"]["run_id"] == "two-ranks-measured"


def test_inventory_limits_unknown_attempt_supersession_and_attachment_across_surfaces(
    tmp_path: Path, monkeypatch,
) -> None:
    for hour, (run_id, row, models) in enumerate((
        ("earlier-h100", _qualified_torchrun_result("h100"), None),
        ("h100-failed", _unattributed_failure(), ["NVIDIA H100"] * 2),
        ("b200-failed", _unattributed_failure(), ["NVIDIA B200"] * 2),
        ("later-b200", _qualified_torchrun_result(), None),
    ), start=10):
        _write_result(
            tmp_path / "artifacts" / run_id / "benchmark_test_results.json",
            run_id=run_id, timestamp=f"2026-11-28T{hour}:00:00Z", benchmarks=[row],
            visible_cuda_models=models,
        )
    data = load_benchmark_data(bench_roots=[tmp_path])
    (current,) = data["unattributed_failures"]
    assert current["run_id"] == "h100-failed"
    assert current["hardware_inventory"]["visible_cuda_models"] == ["NVIDIA H100"] * 2
    assert current["hardware_label"] == "hardware unknown"
    (newer,) = data["newer_unattributed_attempts"]
    assert newer == current
    by_cohort = {row["hardware_key"]: row for row in data["benchmarks"]}
    assert by_cohort["2x_h100"]["newer_unattributed_attempt"]["run_id"] == "h100-failed"
    assert "newer_unattributed_attempt" not in by_cohort["2x_b200"]
    history = {row["run_id"]: row for row in data["unattributed_attempt_history"]}
    assert history["b200-failed"]["superseded_by"]["run_id"] == "later-b200"

    monkeypatch.setattr(performance_analyzer, "get_bench_roots", lambda **_kwargs: [tmp_path])
    monkeypatch.setattr(engine_module, "_get_handler", lambda: PerfCore(bench_root=tmp_path))
    cli = CliRunner().invoke(bench_commands.app, ["triage", "--json"])
    assert cli.exit_code == 0, cli.output
    _assert_unattributed_report_parity(
        json.loads(cli.stdout),
        mcp_server.tool_benchmark_triage({}),
        handlers.benchmark_overview({}),
        mcp_server.tool_benchmark_overview({}),
    )

    _write_result(
        tmp_path / "artifacts/later-h100/benchmark_test_results.json",
        run_id="later-h100", timestamp="2026-11-28T14:00:00Z",
        benchmarks=[_qualified_torchrun_result("h100")],
    )
    resolved = load_benchmark_data(bench_roots=[tmp_path])
    assert resolved["unattributed_failures"] == []
    history = {row["run_id"]: row for row in resolved["unattributed_attempt_history"]}
    assert history["h100-failed"]["superseded_by"]["run_id"] == "later-h100"


def test_attempt_recency_uses_zoned_completion_and_reports_incomplete_runs(tmp_path: Path, monkeypatch) -> None:
    timeout = {"seconds": 60, "interrupted": None, "not_run": [{"chapter": "ch02", "examples": ["next"]}]}
    _write_result(
        tmp_path / "artifacts/first/benchmark_test_results.json",
        run_id="first", timestamp="2026-11-28T19:00:00+00:00",
        benchmarks=[{
            **_unattributed_failure(),
            "attempt_timestamp": "2026-11-28T12:00:00-05:00",
        }],
        run_status={"status": "timed_out", "suite_timeout": timeout},
    )
    _write_result(
        tmp_path / "artifacts/second/benchmark_test_results.json",
        run_id="second", timestamp="2026-11-28T18:00:00+00:00",
        benchmarks=[_qualified_torchrun_result()],
    )
    data = load_benchmark_data(bench_roots=[tmp_path])
    assert data["unattributed_failures"] == []
    (attempt,) = data["unattributed_attempt_history"]
    assert attempt["source_timestamp"] == "2026-11-28T12:00:00-05:00"
    assert attempt["superseded_by"]["source_timestamp"] == "2026-11-28T18:00:00+00:00"
    (run,) = data["incomplete_runs"]
    assert run["status"] == "timed_out"
    assert run["suite_timeout"] == timeout

    monkeypatch.setattr(performance_analyzer, "get_bench_roots", lambda **_kwargs: [tmp_path])
    monkeypatch.setattr(engine_module, "_get_handler", lambda: PerfCore(bench_root=tmp_path))
    cli = CliRunner().invoke(bench_commands.app, ["triage", "--json"])
    assert cli.exit_code == 0, cli.output
    for surface in (
        json.loads(cli.stdout), handlers.benchmark_data({"page_size": 10}),
        handlers.benchmark_overview({}), mcp_server.tool_benchmark_triage({}),
    ):
        assert surface["incomplete_runs"] == [run]
    cli_text = CliRunner().invoke(bench_commands.app, ["triage"])
    assert "Incomplete run first (timed out)" in cli_text.output

    from core.report_export import generate_html_report

    html = generate_html_report(data, {}, {}, {}, {}, {})
    assert (
        "<div class='stat'>1</div><div class='label'>Incomplete Runs</div>"
        in html
    )
    assert (
        "<div class='stat'>0</div><div class='label'>Hardware-Unknown Failures</div>"
        in html
    )


def test_compare_separates_timed_out_targets_from_removed_benchmarks(tmp_path: Path) -> None:
    baseline_path = tmp_path / "baseline.json"
    candidate_path = tmp_path / "candidate.json"
    completed = _qualified_result("b200")
    completed["example"] = "completed"
    pending = _qualified_result("b200")
    pending["example"] = "pending"
    interrupted = _qualified_result("b200")
    interrupted["example"] = "interrupted"
    _write_result(
        baseline_path,
        run_id="baseline-full",
        timestamp="2026-11-28T18:00:00+00:00",
        benchmarks=[completed, pending, interrupted],
    )
    timeout = {
        "seconds": 60,
        "interrupted": {"chapter": "ch01", "example": "interrupted"},
        "not_run": [{"chapter": "ch01", "examples": []}],
    }
    _write_result(
        candidate_path,
        run_id="candidate-timeout",
        timestamp="2026-11-28T19:00:00+00:00",
        benchmarks=[
            completed,
            {
                "example": "interrupted",
                "status": "failed_suite_timeout",
                "hardware_key": None,
                "validity_profile": "strict",
                "error": "Suite deadline reached",
                "optimizations": [],
            },
        ],
        run_status={"status": "timed_out", "suite_timeout": timeout},
    )

    comparison = handlers.benchmark_compare(
        {"baseline": str(baseline_path), "candidate": str(candidate_path), "top": 10}
    )

    assert comparison["baseline"]["incomplete_runs"] == []
    assert comparison["candidate"]["incomplete_runs"] == [
        {
            "run_id": "candidate-timeout",
            "source_file": str(candidate_path),
            "source_timestamp": "2026-11-28T19:00:00+00:00",
            "status": "timed_out",
            "suite_timeout": timeout,
            "recency": "current",
            "target_scopes": ["ch01:interrupted", "ch01:*"],
            "remaining_targets": ["ch01:interrupted", "ch01:*"],
            "superseded_targets": [],
            "retirement_policy": "manual_review_missing_cohort",
        }
    ]
    assert comparison["removed_benchmarks"] == []
    assert comparison["overlap"]["removed"] == 0
    assert comparison["overlap"]["candidate_incomplete"] == 2
    assert comparison["overlap"]["baseline_incomplete"] == 0
    assert comparison["incomplete_benchmarks"]["baseline"] == []
    missing = {
        row["key"]: row for row in comparison["incomplete_benchmarks"]["candidate"]
    }
    assert missing["ch01:pending"]["incomplete_status"] == "not_run"
    assert missing["ch01:interrupted"]["incomplete_status"] == "interrupted"
    for row in missing.values():
        assert row["incomplete_side"] == "candidate"
        assert row["incomplete_run_status"] == "timed_out"
        assert row["incomplete_run_id"] == "candidate-timeout"

    reversed_comparison = handlers.benchmark_compare(
        {"baseline": str(candidate_path), "candidate": str(baseline_path), "top": 10}
    )
    assert reversed_comparison["baseline"]["incomplete_runs"] == comparison["candidate"][
        "incomplete_runs"
    ]
    assert reversed_comparison["added_benchmarks"] == []
    assert reversed_comparison["overlap"]["added"] == 0
    assert reversed_comparison["overlap"]["baseline_incomplete"] == 2
    missing_from_baseline = {
        row["key"]: row
        for row in reversed_comparison["incomplete_benchmarks"]["baseline"]
    }
    assert missing_from_baseline["ch01:pending"]["incomplete_status"] == "not_run"
    assert missing_from_baseline["ch01:interrupted"]["incomplete_status"] == "interrupted"
    assert all(row["incomplete_side"] == "baseline" for row in missing_from_baseline.values())


def test_only_current_same_workload_failure_reaches_headlines_and_mcp(
    tmp_path: Path,
    monkeypatch,
) -> None:
    artifacts = tmp_path / "artifacts"
    first_failure = artifacts / "01-failure" / "benchmark_test_results.json"
    different_workload = artifacts / "02-single" / "benchmark_test_results.json"
    matching_workload = artifacts / "03-torchrun" / "benchmark_test_results.json"
    later_failure = artifacts / "04-failure" / "benchmark_test_results.json"
    _write_result(
        first_failure,
        run_id="first-hardware-unknown-failure",
        timestamp="2026-11-28T10:00:00Z",
        benchmarks=[_unattributed_failure()],
    )
    _write_result(
        different_workload,
        run_id="newer-single-device-success",
        timestamp="2026-11-28T11:00:00Z",
        benchmarks=[_qualified_result("b200")],
    )

    different_data = load_benchmark_data(bench_roots=[tmp_path])

    assert different_data["summary"]["unattributed_failure_count"] == 1
    assert different_data["unattributed_attempt_history"][0]["recency"] == "current"
    (single_device_result,) = different_data["benchmarks"]
    assert "newer_unattributed_attempt" not in single_device_result

    _write_result(
        matching_workload,
        run_id="newer-matching-torchrun-success",
        timestamp="2026-11-28T12:00:00Z",
        benchmarks=[_qualified_torchrun_result()],
    )
    superseded_data = load_benchmark_data(bench_roots=[tmp_path])

    assert superseded_data["unattributed_attempts"] == []
    assert superseded_data["unattributed_failures"] == []
    assert superseded_data["summary"]["unattributed_failure_count"] == 0
    assert superseded_data["summary"]["unattributed_attempt_count"] == 0
    assert superseded_data["summary"]["unattributed_superseded_attempt_count"] == 1
    (superseded_attempt,) = superseded_data["unattributed_attempt_history"]
    assert superseded_attempt["recency"] == "superseded"
    assert superseded_attempt["superseded_reason"] == "newer_attributed_outcome"
    assert superseded_attempt["superseded_by"]["run_id"] == (
        "newer-matching-torchrun-success"
    )
    assert superseded_attempt["superseded_by"]["measured_world_size"] == 2
    assert {row["run_id"] for row in superseded_data["unattributed_history"]} == {
        "first-hardware-unknown-failure"
    }

    core = PerfCore(bench_root=tmp_path)
    monkeypatch.setattr(engine_module, "_get_handler", lambda: core)
    superseded_mcp = mcp_server.tool_benchmark_triage({})
    assert superseded_mcp["data_scope"] == "aggregate"
    assert superseded_mcp["summary"]["unattributed_failure_count"] == 0
    assert superseded_mcp["hardware_unknown_attempts"] == []
    assert superseded_mcp["newer_unattributed_attempts"] == []
    assert superseded_mcp["unattributed_attempt_history"][0]["recency"] == "superseded"
    assert superseded_mcp["unattributed_history"][0]["run_id"] == (
        "first-hardware-unknown-failure"
    )
    assert not any(
        issue["type"] == "unattributed_failures"
        for issue in superseded_mcp["top_issues"]
    )
    superseded_api_data = handlers.benchmark_data({"page_size": 10})
    superseded_overview = handlers.benchmark_overview({})
    superseded_mcp_overview = mcp_server.tool_benchmark_overview({})
    assert superseded_api_data["summary"]["unattributed_failure_count"] == 0
    assert superseded_overview["summary"]["unattributed_failure_count"] == 0
    assert superseded_mcp_overview["summary"]["unattributed_failure_count"] == 0
    assert superseded_overview["status_counts"]["hardware_unknown_failed"] == 0
    assert superseded_overview["unattributed_failures"] == []
    assert superseded_mcp_overview["unattributed_attempt_history"][0]["recency"] == (
        "superseded"
    )

    _write_result(
        later_failure,
        run_id="latest-hardware-unknown-failure",
        timestamp="2026-11-28T13:00:00Z",
        benchmarks=[_unattributed_failure()],
    )
    current_data = load_benchmark_data(bench_roots=[tmp_path])

    assert current_data["summary"]["unattributed_failure_count"] == 1
    assert current_data["summary"]["unattributed_attempt_count"] == 1
    assert current_data["summary"]["unattributed_superseded_attempt_count"] == 1
    (current_attempt,) = current_data["unattributed_attempts"]
    assert current_attempt["run_id"] == "latest-hardware-unknown-failure"
    attempt_history = {
        attempt["run_id"]: attempt for attempt in current_data["unattributed_attempt_history"]
    }
    assert attempt_history["first-hardware-unknown-failure"]["recency"] == "superseded"
    assert attempt_history["first-hardware-unknown-failure"]["superseded_reason"] == (
        "newer_hardware_unknown_attempt"
    )
    assert attempt_history["latest-hardware-unknown-failure"]["recency"] == "current"
    by_hardware = {row["hardware_key"]: row for row in current_data["benchmarks"]}
    assert "newer_unattributed_attempt" not in by_hardware["b200"]
    assert by_hardware["2x_b200"]["newer_unattributed_attempt"]["run_id"] == (
        "latest-hardware-unknown-failure"
    )

    current_mcp = mcp_server.tool_benchmark_triage({})
    assert current_mcp["data_scope"] == "aggregate"
    assert current_mcp["summary"]["unattributed_failure_count"] == 1
    assert len(current_mcp["hardware_unknown_attempts"]) == 1
    assert len(current_mcp["newer_unattributed_attempts"]) == 1
    assert len(current_mcp["unattributed_attempt_history"]) == 2
    assert len(current_mcp["unattributed_history"]) == 2
    (issue,) = [
        issue for issue in current_mcp["top_issues"]
        if issue["type"] == "unattributed_failures"
    ]
    assert issue["count"] == 1


def test_history_reasons_match_status_and_ignore_statusless_inventory(
    tmp_path: Path,
    monkeypatch,
) -> None:
    path = tmp_path / "benchmark_test_results.json"
    retired_receipts = comparison_receipts()
    retired_receipts["comparison_verification_version"] = (
        COMPARISON_VERIFICATION_VERSION - 1
    )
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
                "example": "static_hold",
                "status": "comparison_unavailable",
                "hardware_key": None,
                "validity_profile": "strict",
                "error": "This registered pair is held before execution",
            },
            {
                "example": "retired_contract",
                "status": "succeeded",
                "hardware_key": "b200",
                "validity_profile": "strict",
                "baseline_time_ms": 10.0,
                "best_speedup": 2.0,
                "optimizations": [
                    {
                        "status": "succeeded",
                        "time_ms": 5.0,
                        "speedup": 2.0,
                        **retired_receipts,
                    }
                ],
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
    assert reasons["retired_contract"] == (
        "Historical comparison uses earlier verification contract version "
        f"{COMPARISON_VERIFICATION_VERSION - 1}"
    )
    assert reasons["static_hold"] == (
        "Unqualified result has no target-specific hardware attribution evidence"
    )
    retired_history = next(
        row for row in data["unattributed_history"] if row["name"] == "retired_contract"
    )
    assert retired_history["recorded_hardware_key"] == "b200"
    assert "hardware_key" not in retired_history
    assert {attempt["benchmark"] for attempt in data["unattributed_attempts"]} == {
        "ch01:failed",
        "ch01:mismatched",
    }
    assert {
        "ch01:inventory_only",
        "ch01:retired_contract",
        "ch01:skipped",
        "ch01:static_hold",
    }.isdisjoint({attempt["benchmark"] for attempt in data["unattributed_attempts"]})
    assert data["summary"]["unattributed_status_counts"] == {
        "failed_error": 2,
    }

    monkeypatch.setattr(performance_analyzer, "load_benchmark_data", lambda _path: data)
    mcp_payload = mcp_server.tool_benchmark_triage({"data_file": str(path)})
    assert mcp_payload["summary"]["unattributed_failure_count"] == 2
    assert len(mcp_payload["hardware_unknown_attempts"]) == 2
    assert mcp_payload["newer_unattributed_attempts"] == []
    assert len(mcp_payload["unattributed_attempt_history"]) == 2
    history_by_name = {
        row["benchmark"]: row for row in mcp_payload["unattributed_history"]
    }
    assert history_by_name["ch01:retired_contract"]["recorded_hardware_key"] == "b200"
    assert history_by_name["ch01:static_hold"]["status"] == "comparison_unavailable"
