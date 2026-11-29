"""Lab identity and incomplete-run reporting regressions."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from core.analysis.performance_analyzer import load_benchmark_data
from core.analysis.reporting.generator import generate_report
from core.api import handlers
from core.benchmark import bench_commands
from core.harness import run_benchmarks as run_benchmarks_module
from core.harness.suite_deadline import SuiteDeadlineExceeded
from tests.comparison_fixtures import comparison_receipts


def _write_pair(chapter_dir: Path, example: str) -> None:
    chapter_dir.mkdir(parents=True, exist_ok=True)
    source = "def get_benchmark():\n    raise RuntimeError('GPU execution is not used by this test')\n"
    (chapter_dir / f"baseline_{example}.py").write_text(source, encoding="utf-8")
    (chapter_dir / f"optimized_{example}.py").write_text(source, encoding="utf-8")


def _prepare_cpu_control(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(bench_commands, "BENCHMARK_AVAILABLE", True)
    monkeypatch.setattr(bench_commands, "TEST_FUNCTIONS_AVAILABLE", True)
    monkeypatch.setattr(bench_commands, "dump_environment_and_capabilities", lambda: None)
    monkeypatch.setattr(bench_commands, "get_gpu_state", lambda **_kwargs: {})
    monkeypatch.setattr(run_benchmarks_module.torch.cuda, "is_available", lambda: False)


def _qualified_result(name: str, speedup: float = 2.0) -> dict:
    return {
        "example": name,
        "status": "succeeded",
        "hardware_key": "b200",
        "validity_profile": "strict",
        "baseline_time_ms": 10.0,
        "best_speedup": speedup,
        "optimizations": [
            {
                "status": "succeeded",
                "time_ms": 10.0 / speedup,
                "speedup": speedup,
                **comparison_receipts(),
            }
        ],
    }


def _write_run(
    path: Path,
    *,
    run_id: str,
    timestamp: str,
    chapter: str,
    benchmarks: list[dict],
    run_state: dict | None = None,
    chapter_state: dict | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "run_id": run_id,
                "timestamp": timestamp,
                **(run_state or {}),
                "results": [
                    {
                        "chapter": chapter,
                        "benchmarks": benchmarks,
                        **(chapter_state or {}),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )


def test_lab_timeout_writes_canonical_result_and_receipt_names(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bench_root = tmp_path / "bench"
    _write_pair(bench_root / "labs" / "demo", "slow")
    _prepare_cpu_control(monkeypatch)

    def stop_in_lab(*, deadline_checkpoint, **_kwargs):
        deadline_checkpoint.planned_examples = ["done", "slow", "pending"]
        deadline_checkpoint.results.append({"example": "done", "status": "succeeded"})
        deadline_checkpoint.active_result = {
            "example": "slow",
            "type": "python",
            "python_attempt": {"requested_device_count": 2},
        }
        raise SuiteDeadlineExceeded(60)

    monkeypatch.setattr(bench_commands, "test_chapter", stop_in_lab)
    result = bench_commands._execute_benchmarks(
        targets=["labs/demo:slow"],
        bench_root=bench_root,
        output_format="json",
        profile_type="none",
        suite_timeout=0,
        validity_profile="portable",
        artifacts_dir=str(tmp_path / "artifacts"),
        run_id="lab-timeout",
        exit_on_failure=False,
    )

    payload = json.loads(Path(result["output_json"]).read_text(encoding="utf-8"))
    assert payload["results"][0]["chapter"] == "labs_demo"
    assert payload["suite_timeout"]["interrupted"] == {
        "chapter": "labs_demo",
        "example": "slow",
    }
    assert payload["suite_timeout"]["not_run"] == [
        {"chapter": "labs_demo", "examples": ["pending"]}
    ]
    assert payload["results"][0]["benchmarks"][1]["python_attempt"] == {
        "requested_device_count": 2
    }


def test_lab_timeout_before_discovery_records_chapter_scope(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bench_root = tmp_path / "bench"
    _write_pair(bench_root / "labs" / "demo", "slow")
    _prepare_cpu_control(monkeypatch)
    monkeypatch.setattr(
        bench_commands,
        "test_chapter",
        lambda **_kwargs: (_ for _ in ()).throw(SuiteDeadlineExceeded(60)),
    )

    result = bench_commands._execute_benchmarks(
        targets=["labs/demo"],
        bench_root=bench_root,
        output_format="json",
        profile_type="none",
        suite_timeout=0,
        validity_profile="portable",
        artifacts_dir=str(tmp_path / "artifacts"),
        run_id="lab-before-discovery",
        exit_on_failure=False,
    )

    payload = json.loads(Path(result["output_json"]).read_text(encoding="utf-8"))
    assert payload["suite_timeout"]["interrupted"] == {
        "chapter": "labs_demo",
        "example": None,
        "scope": "chapter",
    }
    assert payload["suite_timeout"]["not_run"] == [
        {"chapter": "labs_demo", "examples": None, "scope": "chapter"}
    ]


def test_lab_preflight_failure_uses_canonical_result_name() -> None:
    result = bench_commands._isolated_benchmark_failure_result(
        chapter_id="labs/demo",
        only_examples=["blocked"],
        status="failed_preflight",
        error="Synthetic preflight failure",
    )

    assert result["chapter"] == "labs_demo"
    assert result["benchmarks"][0]["example"] == "blocked"


def test_historic_lab_slash_failure_and_incomplete_run_are_retired(
    tmp_path: Path,
) -> None:
    failed = {
        "example": "gemm",
        "status": "failed_suite_timeout",
        "hardware_key": None,
        "validity_profile": "strict",
        "error": "Suite deadline reached",
        "optimizations": [],
    }
    timeout = {
        "seconds": 60,
        "interrupted": {"chapter": "labs/demo", "example": "gemm"},
        "not_run": [],
    }
    _write_run(
        tmp_path / "artifacts" / "old" / "benchmark_test_results.json",
        run_id="old-timeout",
        timestamp="2026-11-28T10:00:00Z",
        chapter="labs/demo",
        benchmarks=[failed, _qualified_result("partial", 1.5)],
        run_state={"status": "timed_out", "suite_timeout": timeout},
    )
    _write_run(
        tmp_path / "artifacts" / "new" / "benchmark_test_results.json",
        run_id="new-success",
        timestamp="2026-11-28T11:00:00Z",
        chapter="labs_demo",
        benchmarks=[_qualified_result("gemm"), _qualified_result("partial", 2.0)],
    )

    data = load_benchmark_data(bench_roots=[tmp_path])

    assert data["unattributed_failures"] == []
    current = {(row["chapter"], row["name"]): row for row in data["current_outcomes"]}
    assert set(current) == {("labs_demo", "gemm"), ("labs_demo", "partial")}
    assert current[("labs_demo", "partial")]["run_id"] == "new-success"
    assert current[("labs_demo", "partial")]["speedup"] == 2.0
    assert data["incomplete_runs"] == []
    (historic_run,) = data["incomplete_run_history"]
    assert historic_run["run_id"] == "old-timeout"
    assert historic_run["recency"] == "superseded"
    assert historic_run["superseded_by"]["run_id"] == "new-success"


def test_python_attempt_size_prevents_smaller_success_from_retiring_failure(
    tmp_path: Path,
) -> None:
    failed = {
        "example": "gemm",
        "status": "failed_error",
        "hardware_key": None,
        "validity_profile": "strict",
        "error": "Workers stopped before device attribution",
        "python_attempt": {"requested_device_count": 2},
        "optimizations": [],
    }
    one_gpu = _qualified_result("gemm")
    one_gpu["python_attempt"] = {"requested_device_count": 1}
    _write_run(
        tmp_path / "artifacts" / "two-gpu-failure" / "benchmark_test_results.json",
        run_id="two-gpu-failure",
        timestamp="2026-11-28T10:00:00Z",
        chapter="labs_demo",
        benchmarks=[failed],
    )
    _write_run(
        tmp_path / "artifacts" / "one-gpu-success" / "benchmark_test_results.json",
        run_id="one-gpu-success",
        timestamp="2026-11-28T11:00:00Z",
        chapter="labs_demo",
        benchmarks=[one_gpu],
    )

    different_size = load_benchmark_data(bench_roots=[tmp_path])

    (current_failure,) = different_size["unattributed_failures"]
    assert current_failure["run_id"] == "two-gpu-failure"
    assert current_failure["requested_world_size"] == 2

    two_gpu = _qualified_result("gemm")
    two_gpu["hardware_key"] = "2x_b200"
    two_gpu["python_attempt"] = {"requested_device_count": 2}
    _write_run(
        tmp_path / "artifacts" / "two-gpu-success" / "benchmark_test_results.json",
        run_id="two-gpu-success",
        timestamp="2026-11-28T12:00:00Z",
        chapter="labs_demo",
        benchmarks=[two_gpu],
    )

    matching_size = load_benchmark_data(bench_roots=[tmp_path])

    assert matching_size["unattributed_failures"] == []
    history = {
        row["run_id"]: row for row in matching_size["unattributed_attempt_history"]
    }
    assert history["two-gpu-failure"]["superseded_by"]["run_id"] == "two-gpu-success"


def test_compare_normalizes_historic_lab_receipt_and_cli_lists_all_target_states(
    tmp_path: Path,
) -> None:
    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    _write_run(
        baseline,
        run_id="baseline",
        timestamp="2026-11-28T10:00:00Z",
        chapter="labs_demo",
        benchmarks=[
            _qualified_result("shared"),
            _qualified_result("pending"),
            _qualified_result("removed"),
        ],
    )
    timeout = {
        "seconds": 60,
        "interrupted": None,
        "not_run": [{"chapter": "labs/demo", "examples": ["pending"]}],
    }
    _write_run(
        candidate,
        run_id="candidate",
        timestamp="2026-11-28T11:00:00Z",
        chapter="labs_demo",
        benchmarks=[_qualified_result("shared"), _qualified_result("added")],
        run_state={"status": "timed_out", "suite_timeout": timeout},
    )

    comparison = handlers.compare_benchmark_files(baseline, candidate, top=10)

    assert [row["key"] for row in comparison["incomplete_benchmarks"]["candidate"]] == [
        "labs_demo:pending"
    ]
    assert [row["key"] for row in comparison["added_benchmarks"]] == ["labs_demo:added"]
    assert [row["key"] for row in comparison["removed_benchmarks"]] == ["labs_demo:removed"]

    cli = CliRunner().invoke(
        bench_commands.app,
        ["compare-runs", "--baseline", str(baseline), "--candidate", str(candidate)],
    )
    assert cli.exit_code == 0, cli.output
    assert "Incomplete targets" in cli.stdout
    assert "candidate labs_demo:pending" in cli.stdout
    assert "Added targets" in cli.stdout
    assert "labs_demo:added" in cli.stdout
    assert "Removed targets" in cli.stdout
    assert "labs_demo:removed" in cli.stdout


def test_compare_treats_explicit_chapter_scope_as_incomplete(
    tmp_path: Path,
) -> None:
    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    _write_run(
        baseline,
        run_id="baseline",
        timestamp="2026-11-28T10:00:00Z",
        chapter="labs_demo",
        benchmarks=[_qualified_result("first"), _qualified_result("second")],
    )
    timeout = {
        "seconds": 60,
        "interrupted": {"chapter": "labs_demo", "example": None, "scope": "chapter"},
        "not_run": [{"chapter": "labs_demo", "examples": None, "scope": "chapter"}],
    }
    _write_run(
        candidate,
        run_id="candidate",
        timestamp="2026-11-28T11:00:00Z",
        chapter="labs_demo",
        benchmarks=[],
        run_state={"status": "timed_out", "suite_timeout": timeout},
    )

    comparison = handlers.compare_benchmark_files(baseline, candidate, top=10)

    assert comparison["removed_benchmarks"] == []
    assert comparison["overlap"]["candidate_incomplete"] == 2
    assert {
        row["key"] for row in comparison["incomplete_benchmarks"]["candidate"]
    } == {"labs_demo:first", "labs_demo:second"}


def test_chapter_scope_recency_requires_a_later_chapter_completion(
    tmp_path: Path,
) -> None:
    timeout = {
        "seconds": 60,
        "interrupted": {"chapter": "labs_demo", "example": None, "scope": "chapter"},
        "not_run": [{"chapter": "labs_demo", "examples": None, "scope": "chapter"}],
    }
    _write_run(
        tmp_path / "artifacts" / "timeout" / "benchmark_test_results.json",
        run_id="chapter-timeout",
        timestamp="2026-11-28T10:00:00Z",
        chapter="labs_demo",
        benchmarks=[],
        run_state={"status": "timed_out", "suite_timeout": timeout},
        chapter_state={"status": "interrupted", "execution_scope": {"scope": "chapter"}},
    )
    _write_run(
        tmp_path / "artifacts" / "partial" / "benchmark_test_results.json",
        run_id="partial-target",
        timestamp="2026-11-28T11:00:00Z",
        chapter="labs_demo",
        benchmarks=[_qualified_result("first")],
        chapter_state={
            "status": "completed",
            "execution_scope": {"scope": "examples", "examples": ["first"]},
        },
    )

    partial = load_benchmark_data(bench_roots=[tmp_path])

    assert [run["run_id"] for run in partial["incomplete_runs"]] == ["chapter-timeout"]
    assert partial["incomplete_run_history"][0]["recency"] == "current"
    assert partial["incomplete_run_history"][0]["remaining_targets"] == ["labs_demo:*"]

    _write_run(
        tmp_path / "artifacts" / "complete" / "benchmark_test_results.json",
        run_id="chapter-complete",
        timestamp="2026-11-28T12:00:00Z",
        chapter="labs_demo",
        benchmarks=[_qualified_result("first"), _qualified_result("second")],
        chapter_state={"status": "completed", "execution_scope": {"scope": "chapter"}},
    )

    complete = load_benchmark_data(bench_roots=[tmp_path])

    assert complete["incomplete_runs"] == []
    history = {run["run_id"]: run for run in complete["incomplete_run_history"]}
    assert history["chapter-timeout"]["superseded_by"]["run_id"] == "chapter-complete"


def test_report_shows_current_incomplete_and_hardware_unknown_failures(
    tmp_path: Path,
) -> None:
    source = tmp_path / "benchmark_test_results.json"
    timeout = {
        "seconds": 60,
        "interrupted": {"chapter": "labs_demo", "example": "gemm"},
        "not_run": [],
    }
    failure = {
        "example": "gemm",
        "status": "failed_suite_timeout",
        "hardware_key": None,
        "validity_profile": "strict",
        "error": "Worker stopped before device attribution",
        "optimizations": [],
    }
    _write_run(
        source,
        run_id="current-timeout",
        timestamp="2026-11-28T10:00:00Z",
        chapter="labs_demo",
        benchmarks=[failure],
        run_state={"status": "timed_out", "suite_timeout": timeout},
    )
    data = load_benchmark_data(data_file=source)

    report = generate_report(data, tmp_path / "report.html", format="html")
    html = report.read_text(encoding="utf-8")

    assert "Incomplete Runs" in html
    assert "current-timeout" in html
    assert "Current Hardware-Unknown Failures" in html
    assert "labs_demo:gemm" in html
    assert "Worker stopped before device attribution" in html
    assert "Unattributed History (All Rows)" in html
