"""Lab identity and incomplete-run reporting regressions."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from core.analysis.performance_analyzer import benchmark_triage_fields, load_benchmark_data
from core.analysis.reporting import generator as report_generator
from core.analysis.reporting.generator import generate_report
from core.api import handlers
from core.benchmark import bench_commands
from core.harness import run_benchmarks as run_benchmarks_module
from core.harness.benchmark_harness import BenchmarkConfig
from core.harness.suite_deadline import SuiteDeadlineExceeded
from tests.comparison_fixtures import comparison_receipts


B200_INVENTORY = {
    "visible_cuda_device_count": 1,
    "visible_cuda_models": ["NVIDIA B200"],
}
H100_INVENTORY = {
    "visible_cuda_device_count": 1,
    "visible_cuda_models": ["NVIDIA H100"],
}
TWO_B200_INVENTORY = {
    "visible_cuda_device_count": 2,
    "visible_cuda_models": ["NVIDIA B200", "NVIDIA B200"],
}
FULL_EXECUTION_FILTERS = {"only_cuda": False, "only_python": False}


def _write_pair(chapter_dir: Path, example: str) -> None:
    chapter_dir.mkdir(parents=True, exist_ok=True)
    source = "def get_benchmark():\n    raise RuntimeError('GPU execution is not used by this test')\n"
    (chapter_dir / f"baseline_{example}.py").write_text(source, encoding="utf-8")
    (chapter_dir / f"optimized_{example}.py").write_text(source, encoding="utf-8")


def _write_held_pair(chapter_dir: Path, example: str, reason: str) -> None:
    chapter_dir.mkdir(parents=True, exist_ok=True)
    source = (
        "class HeldBenchmark:\n"
        "    allow_cpu = True\n"
        f"    comparison_unavailable_reason = {reason!r}\n\n"
        "def get_benchmark():\n"
        "    return HeldBenchmark()\n"
    )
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
    assert payload["execution_filters"] == FULL_EXECUTION_FILTERS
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
    assert "attempt_state" not in payload["results"][0]["benchmarks"][1]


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


@pytest.mark.parametrize("aborted", [False, True], ids=["deadline", "abort-after-deadline"])
def test_suite_receipt_keeps_clock_cleanup_diagnostics(tmp_path, monkeypatch, aborted) -> None:
    from core.utils.exception_notes import add_exception_note

    bench_root = tmp_path / "bench"
    artifact_root = tmp_path / "artifacts"
    _write_pair(bench_root / "labs" / "demo", "slow")
    _prepare_cpu_control(monkeypatch)
    detail = "GPU clock state cleanup failed. Application clocks did not return to the entry setting."

    def interrupt(**_kwargs):
        try:
            raise SuiteDeadlineExceeded(60)
        except SuiteDeadlineExceeded as deadline:
            add_exception_note(deadline, detail)
            if aborted:
                raise KeyboardInterrupt("explicit abort") from deadline
            raise

    monkeypatch.setattr(bench_commands, "test_chapter", interrupt)
    arguments = dict(
        targets=["labs/demo:slow"],
        bench_root=bench_root,
        output_format="json",
        profile_type="none",
        suite_timeout=0,
        validity_profile="portable",
        artifacts_dir=str(artifact_root),
        run_id="lab-cleanup-note",
        exit_on_failure=False,
    )
    if aborted:
        with pytest.raises(KeyboardInterrupt, match="explicit abort"):
            bench_commands._execute_benchmarks(**arguments)
        receipt_key = "suite_interruption"
    else:
        bench_commands._execute_benchmarks(**arguments)
        receipt_key = "suite_timeout"

    (receipt_path,) = artifact_root.rglob("benchmark_test_results.json")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))[receipt_key]
    assert receipt["cleanup_diagnostics"] == [detail]


def test_lab_selector_timeout_before_discovery_stays_entry_specific_in_report(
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
        targets=["labs/demo:slow"],
        bench_root=bench_root,
        output_format="json",
        profile_type="none",
        suite_timeout=0,
        validity_profile="portable",
        artifacts_dir=str(tmp_path / "artifacts"),
        run_id="lab-selector-before-discovery",
        exit_on_failure=False,
    )

    payload = json.loads(Path(result["output_json"]).read_text(encoding="utf-8"))
    assert payload["suite_timeout"]["interrupted"] == {
        "chapter": "labs_demo",
        "example": None,
    }
    assert payload["suite_timeout"]["not_run"] == [
        {"chapter": "labs_demo", "examples": ["slow"]}
    ]

    data = load_benchmark_data(data_file=Path(result["output_json"]))
    report = generate_report(data, tmp_path / "selector-report.html", format="html")
    html = report.read_text(encoding="utf-8")
    assert "labs_demo:slow" in html
    assert "labs_demo:*" not in html


def test_lab_preflight_failure_uses_canonical_result_name() -> None:
    result = bench_commands._isolated_benchmark_failure_result(
        chapter_id="labs/demo",
        only_examples=["blocked"],
        status="failed_preflight",
        error="Synthetic preflight failure",
    )

    assert result["chapter"] == "labs_demo"
    assert result["benchmarks"][0]["example"] == "blocked"
    assert result["benchmarks"][0]["attempt_state"] == "not_launched"


def test_unit_exception_before_launch_records_no_launch_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bench_root = tmp_path / "bench"
    _write_pair(bench_root / "labs" / "demo", "broken")
    _prepare_cpu_control(monkeypatch)
    monkeypatch.setattr(
        bench_commands,
        "test_chapter",
        lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("Synthetic unit failure")),
    )

    result = bench_commands._execute_benchmarks(
        targets=["labs/demo:broken"],
        bench_root=bench_root,
        output_format="json",
        profile_type="none",
        suite_timeout=0,
        validity_profile="portable",
        artifacts_dir=str(tmp_path / "artifacts"),
        run_id="unit-exception-before-launch",
        exit_on_failure=False,
    )

    payload = json.loads(Path(result["output_json"]).read_text(encoding="utf-8"))
    (row,) = payload["results"][0]["benchmarks"]
    assert row["attempt_state"] == "not_launched"
    assert "python_attempt" not in row


@pytest.mark.parametrize("legacy_receipt", [False, True], ids=["explicit-state", "historic-preflight"])
def test_known_no_launch_failure_retires_after_sized_matching_success(
    tmp_path: Path,
    legacy_receipt: bool,
) -> None:
    isolated = bench_commands._isolated_benchmark_failure_result(
        chapter_id="labs/demo",
        only_examples=["gemm"],
        status="failed_preflight",
        error="Synthetic preflight failure",
    )
    run_state = {
        "validity_profile": "strict",
        "hardware_inventory": B200_INVENTORY,
        "execution_filters": FULL_EXECUTION_FILTERS,
    }
    benchmarks = isolated["benchmarks"]
    if legacy_receipt:
        benchmarks = [
            {key: value for key, value in bench.items() if key != "attempt_state"}
            for bench in benchmarks
        ]
    _write_run(
        tmp_path / "artifacts" / "preflight" / "benchmark_test_results.json",
        run_id="preflight",
        timestamp="2026-11-28T10:00:00Z",
        chapter="labs_demo",
        benchmarks=benchmarks,
        run_state=run_state,
        chapter_state={"status": isolated["status"]},
    )
    success = _qualified_result("gemm")
    success["python_attempt"] = {"requested_device_count": 1}
    _write_run(
        tmp_path / "artifacts" / "success" / "benchmark_test_results.json",
        run_id="success",
        timestamp="2026-11-28T11:00:00Z",
        chapter="labs_demo",
        benchmarks=[success],
        run_state=run_state,
    )

    data = load_benchmark_data(bench_roots=[tmp_path])

    assert data["unattributed_failures"] == []
    history = {row["run_id"]: row for row in data["unattributed_attempt_history"]}
    assert history["preflight"]["attempt_state"] == "not_launched"
    assert history["preflight"]["retirement_policy"] == "matching_attributed_outcome"
    assert history["preflight"]["superseded_by"]["run_id"] == "success"


def test_legacy_unsized_failure_keeps_unknown_workload_policy(
    tmp_path: Path,
) -> None:
    failure = {
        "example": "gemm",
        "status": "failed_error",
        "hardware_key": None,
        "validity_profile": "strict",
        "error": "Historical failure without launch state",
        "optimizations": [],
    }
    run_state = {
        "validity_profile": "strict",
        "hardware_inventory": B200_INVENTORY,
        "execution_filters": FULL_EXECUTION_FILTERS,
    }
    _write_run(
        tmp_path / "artifacts" / "legacy" / "benchmark_test_results.json",
        run_id="legacy",
        timestamp="2026-11-28T10:00:00Z",
        chapter="labs_demo",
        benchmarks=[failure],
        run_state=run_state,
    )
    success = _qualified_result("gemm")
    success["python_attempt"] = {"requested_device_count": 1}
    _write_run(
        tmp_path / "artifacts" / "success" / "benchmark_test_results.json",
        run_id="success",
        timestamp="2026-11-28T11:00:00Z",
        chapter="labs_demo",
        benchmarks=[success],
        run_state=run_state,
    )

    data = load_benchmark_data(bench_roots=[tmp_path])

    (current,) = data["unattributed_failures"]
    assert current["run_id"] == "legacy"
    assert current["retirement_policy"] == "requires_recorded_workload"


def test_hardware_unknown_policies_render_and_reach_json_surfaces(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scope = {
        "validity_profile": "strict",
        "hardware_inventory": B200_INVENTORY,
        "execution_filters": FULL_EXECUTION_FILTERS,
    }
    legacy_path = tmp_path / "artifacts" / "legacy" / "benchmark_test_results.json"
    sized_path = tmp_path / "artifacts" / "sized" / "benchmark_test_results.json"
    _write_run(
        legacy_path,
        run_id="legacy-unsized",
        timestamp="2026-11-29T10:00:00Z",
        chapter="labs_demo",
        benchmarks=[
            {
                "example": "legacy",
                "status": "failed_error",
                "hardware_key": None,
                "error": "Historical failure without requested workload",
                "optimizations": [],
            }
        ],
        run_state=scope,
    )
    _write_run(
        sized_path,
        run_id="sized-failure",
        timestamp="2026-11-29T11:00:00Z",
        chapter="labs_demo",
        benchmarks=[
            {
                "example": "sized",
                "status": "failed_error",
                "hardware_key": None,
                "error": "Two workers stopped before hardware attribution",
                "python_attempt": {"requested_device_count": 2},
                "optimizations": [],
            }
        ],
        run_state=scope,
    )

    data = load_benchmark_data(bench_roots=[tmp_path])
    failures = {row["benchmark"]: row for row in data["unattributed_failures"]}
    assert failures["labs_demo:legacy"]["retirement_policy"] == (
        "requires_recorded_workload"
    )
    assert failures["labs_demo:sized"]["retirement_policy"] == (
        "matching_recorded_workload"
    )

    html_path = generate_report(data, tmp_path / "hardware-unknown-policy.html", format="html")
    html = html_path.read_text(encoding="utf-8")
    assert "Retirement Policy" in html
    assert "Manual review, requested workload unavailable" in html
    assert "Matching attributed outcome with the same recorded workload" in html

    pdf_lines = report_generator._hardware_unknown_failure_pdf_lines(
        data["unattributed_failures"]
    )
    assert any("Manual review, requested workload unavailable" in line for line in pdf_lines)
    assert any(
        "Matching attributed outcome with the same recorded workload" in line
        for line in pdf_lines
    )
    try:
        from pypdf import PdfReader
    except ImportError:
        PdfReader = None
    if report_generator.REPORTLAB_AVAILABLE and PdfReader is not None:
        pdf_path = generate_report(data, tmp_path / "hardware-unknown-policy.pdf", format="pdf")
        pdf_text = " ".join(
            "\n".join(page.extract_text() or "" for page in PdfReader(pdf_path).pages).split()
        )
        assert "Current Hardware-Unknown Failures" in pdf_text
        assert "Retirement Policy" in pdf_text
        assert "Manual review, requested workload unavailable" in pdf_text
        assert "Matching attributed outcome with the same recorded workload" in pdf_text

    class BenchmarkService:
        @staticmethod
        def data() -> dict:
            return data

    class Engine:
        benchmark = BenchmarkService()

    monkeypatch.setattr(handlers, "get_engine", lambda: Engine())
    overview = handlers.benchmark_overview({})
    api_policies = {
        row["benchmark"]: row["hardware_unknown_attempt"]["retirement_policy"]
        for row in overview["hardware_unknown_attempts"]
    }
    assert api_policies == {
        "labs_demo:legacy": "requires_recorded_workload",
        "labs_demo:sized": "matching_recorded_workload",
    }

    cli = CliRunner().invoke(
        bench_commands.app,
        ["triage", "--data-file", str(sized_path), "--json"],
    )
    assert cli.exit_code == 0, cli.output
    cli_payload = json.loads(cli.stdout)
    (cli_attempt,) = cli_payload["hardware_unknown_attempts"]
    assert cli_attempt["hardware_unknown_attempt"]["retirement_policy"] == (
        "matching_recorded_workload"
    )


def test_preflight_retry_has_the_same_details_in_reports_and_triage(tmp_path: Path) -> None:
    scope = {
        "validity_profile": "strict",
        "hardware_inventory": B200_INVENTORY,
        "execution_filters": FULL_EXECUTION_FILTERS,
    }
    earlier = {**_qualified_result("gemm"), "python_attempt": {"requested_device_count": 1}}
    failure = {"example": "gemm", "status": "failed_error", "attempt_state": "not_launched"}
    for run_id, hour, row in (("pass", 10, earlier), ("preflight", 11, failure)):
        _write_run(
            tmp_path / "artifacts" / run_id / "benchmark_test_results.json",
            run_id=run_id,
            timestamp=f"2026-11-28T{hour}:00:00Z",
            chapter="labs_demo",
            benchmarks=[row],
            run_state=scope,
        )

    data = load_benchmark_data(bench_roots=[tmp_path])

    (qualified,) = data["benchmarks"]
    attached = qualified["newer_unattributed_attempt"]
    assert attached["retirement_policy"] == "matching_attributed_outcome"
    assert attached["execution_filters"] == FULL_EXECUTION_FILTERS
    triage = benchmark_triage_fields(data)["newer_unattributed_attempts"][0]
    assert triage["newer_unattributed_attempt"] == attached


def test_known_execution_filters_still_apply_without_hardware_inventory(tmp_path: Path) -> None:
    filtered = {"only_cuda": False, "only_python": True}
    failure = {
        "example": "gemm",
        "status": "failed_error",
        "attempt_state": "not_launched",
        "error": "Preflight stopped before hardware inventory",
    }
    success = {**_qualified_result("gemm"), "python_attempt": {"requested_device_count": 1}}
    for run_id, hour, row, filters in (
        ("full-failure", 10, failure, FULL_EXECUTION_FILTERS),
        ("filtered-failure", 11, failure, filtered),
        ("filtered-success", 12, success, filtered),
    ):
        _write_run(
            tmp_path / "artifacts" / run_id / "benchmark_test_results.json",
            run_id=run_id,
            timestamp=f"2026-11-28T{hour}:00:00Z",
            chapter="labs_demo",
            benchmarks=[row],
            run_state={"validity_profile": "strict", "execution_filters": filters},
        )

    data = load_benchmark_data(bench_roots=[tmp_path])

    (current,) = data["unattributed_failures"]
    assert current["run_id"] == "full-failure"
    by_run = {row["run_id"]: row for row in data["unattributed_attempt_history"]}
    assert by_run["filtered-failure"]["superseded_by"]["run_id"] == "filtered-success"


def test_no_launch_retirement_keeps_other_profile_and_inventory_current(
    tmp_path: Path,
) -> None:
    for target, profile, inventory in (
        ("profile_mismatch", "strict", B200_INVENTORY),
        ("inventory_mismatch", "strict", H100_INVENTORY),
        ("inventory_count_mismatch", "strict", TWO_B200_INVENTORY),
    ):
        failure = {
            "example": target,
            "status": "failed_preflight",
            "hardware_key": None,
            "validity_profile": profile,
            "attempt_state": "not_launched",
            "error": "No benchmark process was launched",
            "optimizations": [],
        }
        _write_run(
            tmp_path / "artifacts" / f"{target}-failure" / "benchmark_test_results.json",
            run_id=f"{target}-failure",
            timestamp="2026-11-28T10:00:00Z",
            chapter="labs_demo",
            benchmarks=[failure],
            run_state={
                "validity_profile": profile,
                "hardware_inventory": inventory,
                "execution_filters": FULL_EXECUTION_FILTERS,
            },
        )
        success = _qualified_result(target)
        success["python_attempt"] = {"requested_device_count": 1}
        _write_run(
            tmp_path / "artifacts" / f"{target}-success" / "benchmark_test_results.json",
            run_id=f"{target}-success",
            timestamp="2026-11-28T11:00:00Z",
            chapter="labs_demo",
            benchmarks=[success],
            run_state={
                "validity_profile": "portable" if target == "profile_mismatch" else "strict",
                "hardware_inventory": B200_INVENTORY,
                "execution_filters": FULL_EXECUTION_FILTERS,
            },
        )

    data = load_benchmark_data(bench_roots=[tmp_path])

    assert {row["name"] for row in data["unattributed_failures"]} == {
        "profile_mismatch",
        "inventory_mismatch",
        "inventory_count_mismatch",
    }


def test_historic_lab_slash_failure_and_incomplete_run_are_retired(
    tmp_path: Path,
) -> None:
    failed = {
        "example": "gemm",
        "status": "failed_suite_timeout",
        "hardware_key": None,
        "validity_profile": "strict",
        "error": "Suite deadline reached",
        "attempt_state": "not_launched",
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
        run_state={
            "status": "timed_out",
            "suite_timeout": timeout,
            "validity_profile": "strict",
            "hardware_inventory": B200_INVENTORY,
            "execution_filters": FULL_EXECUTION_FILTERS,
        },
    )
    gemm_success = _qualified_result("gemm")
    gemm_success["python_attempt"] = {"requested_device_count": 1}
    _write_run(
        tmp_path / "artifacts" / "new" / "benchmark_test_results.json",
        run_id="new-success",
        timestamp="2026-11-28T11:00:00Z",
        chapter="labs_demo",
        benchmarks=[gemm_success, _qualified_result("partial", 2.0)],
        run_state={
            "validity_profile": "strict",
            "hardware_inventory": B200_INVENTORY,
            "execution_filters": FULL_EXECUTION_FILTERS,
        },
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
        run_state={
            "status": "timed_out",
            "suite_timeout": timeout,
            "validity_profile": "strict",
            "hardware_inventory": B200_INVENTORY,
            "execution_filters": FULL_EXECUTION_FILTERS,
        },
    )

    comparison = handlers.compare_benchmark_files(baseline, candidate, top=10)

    assert [row["key"] for row in comparison["incomplete_benchmarks"]["candidate"]] == [
        "labs_demo:pending"
    ]
    (pending_state,) = comparison["incomplete_benchmarks"]["candidate"]
    assert pending_state["retirement_policy"] == "matching_recorded_cohort_outcome"
    assert pending_state["incomplete_validity_profile"] == "strict"
    assert pending_state["incomplete_hardware_inventory"] == B200_INVENTORY
    assert pending_state["incomplete_execution_filters"] == FULL_EXECUTION_FILTERS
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
        run_state={
            "status": "timed_out",
            "suite_timeout": timeout,
            "validity_profile": "strict",
            "hardware_inventory": B200_INVENTORY,
            "execution_filters": FULL_EXECUTION_FILTERS,
        },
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
        run_state={
            "validity_profile": "strict",
            "hardware_inventory": B200_INVENTORY,
            "execution_filters": FULL_EXECUTION_FILTERS,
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
        run_state={
            "validity_profile": "strict",
            "hardware_inventory": B200_INVENTORY,
            "execution_filters": FULL_EXECUTION_FILTERS,
        },
    )

    complete = load_benchmark_data(bench_roots=[tmp_path])

    assert complete["incomplete_runs"] == []
    history = {run["run_id"]: run for run in complete["incomplete_run_history"]}
    assert history["chapter-timeout"]["superseded_by"]["run_id"] == "chapter-complete"


def test_incomplete_target_requires_matching_profile_inventory_and_filters(
    tmp_path: Path,
) -> None:
    timeout = {
        "seconds": 60,
        "interrupted": None,
        "not_run": [{"chapter": "labs/demo", "examples": ["pending"]}],
    }
    _write_run(
        tmp_path / "artifacts" / "timeout" / "benchmark_test_results.json",
        run_id="target-timeout",
        timestamp="2026-11-28T10:00:00Z",
        chapter="labs_demo",
        benchmarks=[],
        run_state={
            "status": "timed_out",
            "suite_timeout": timeout,
            "validity_profile": "strict",
            "hardware_inventory": B200_INVENTORY,
            "execution_filters": FULL_EXECUTION_FILTERS,
        },
    )

    later_runs = (
        (
            "portable",
            "2026-11-28T11:00:00Z",
            "portable",
            B200_INVENTORY,
            FULL_EXECUTION_FILTERS,
        ),
        (
            "other-hardware",
            "2026-11-28T12:00:00Z",
            "strict",
            H100_INVENTORY,
            FULL_EXECUTION_FILTERS,
        ),
        (
            "python-only",
            "2026-11-28T13:00:00Z",
            "strict",
            B200_INVENTORY,
            {"only_cuda": False, "only_python": True},
        ),
    )
    for run_id, timestamp, profile, inventory, filters in later_runs:
        outcome = _qualified_result("pending")
        outcome["validity_profile"] = profile
        outcome["hardware_key"] = "h100" if inventory == H100_INVENTORY else "b200"
        _write_run(
            tmp_path / "artifacts" / run_id / "benchmark_test_results.json",
            run_id=run_id,
            timestamp=timestamp,
            chapter="labs_demo",
            benchmarks=[outcome],
            run_state={
                "validity_profile": profile,
                "hardware_inventory": inventory,
                "execution_filters": filters,
            },
        )

    unmatched = load_benchmark_data(bench_roots=[tmp_path])

    assert [run["run_id"] for run in unmatched["incomplete_runs"]] == ["target-timeout"]
    assert unmatched["incomplete_run_history"][0]["remaining_targets"] == [
        "labs_demo:pending"
    ]

    _write_run(
        tmp_path / "artifacts" / "matching" / "benchmark_test_results.json",
        run_id="matching",
        timestamp="2026-11-28T14:00:00Z",
        chapter="labs_demo",
        benchmarks=[_qualified_result("pending")],
        run_state={
            "validity_profile": "strict",
            "hardware_inventory": B200_INVENTORY,
            "execution_filters": FULL_EXECUTION_FILTERS,
        },
    )

    matched = load_benchmark_data(bench_roots=[tmp_path])

    assert matched["incomplete_runs"] == []
    history = {run["run_id"]: run for run in matched["incomplete_run_history"]}
    assert history["target-timeout"]["superseded_by"]["run_id"] == "matching"


def test_full_chapter_incomplete_is_not_cleared_by_python_or_cuda_only_run(
    tmp_path: Path,
) -> None:
    timeout = {
        "seconds": 60,
        "interrupted": {"chapter": "ch04", "example": None, "scope": "chapter"},
        "not_run": [{"chapter": "ch04", "examples": None, "scope": "chapter"}],
    }
    _write_run(
        tmp_path / "artifacts" / "timeout" / "benchmark_test_results.json",
        run_id="chapter-timeout",
        timestamp="2026-11-28T10:00:00Z",
        chapter="ch04",
        benchmarks=[],
        run_state={
            "status": "timed_out",
            "suite_timeout": timeout,
            "validity_profile": "strict",
            "hardware_inventory": B200_INVENTORY,
            "execution_filters": FULL_EXECUTION_FILTERS,
        },
        chapter_state={"status": "interrupted", "execution_scope": {"scope": "chapter"}},
    )
    for run_id, timestamp, filters in (
        (
            "python-only",
            "2026-11-28T11:00:00Z",
            {"only_cuda": False, "only_python": True},
        ),
        (
            "cuda-only",
            "2026-11-28T12:00:00Z",
            {"only_cuda": True, "only_python": False},
        ),
    ):
        _write_run(
            tmp_path / "artifacts" / run_id / "benchmark_test_results.json",
            run_id=run_id,
            timestamp=timestamp,
            chapter="ch04",
            benchmarks=[_qualified_result(f"{run_id}-result")],
            run_state={
                "validity_profile": "strict",
                "hardware_inventory": B200_INVENTORY,
                "execution_filters": filters,
            },
            chapter_state={"status": "completed", "execution_scope": {"scope": "chapter"}},
        )

    filtered = load_benchmark_data(bench_roots=[tmp_path])

    assert [run["run_id"] for run in filtered["incomplete_runs"]] == ["chapter-timeout"]

    _write_run(
        tmp_path / "artifacts" / "full" / "benchmark_test_results.json",
        run_id="full",
        timestamp="2026-11-28T13:00:00Z",
        chapter="ch04",
        benchmarks=[_qualified_result("full-result")],
        run_state={
            "validity_profile": "strict",
            "hardware_inventory": B200_INVENTORY,
            "execution_filters": FULL_EXECUTION_FILTERS,
        },
        chapter_state={"status": "completed", "execution_scope": {"scope": "chapter"}},
    )

    completed = load_benchmark_data(bench_roots=[tmp_path])

    assert completed["incomplete_runs"] == []
    history = {run["run_id"]: run for run in completed["incomplete_run_history"]}
    assert history["chapter-timeout"]["superseded_by"]["run_id"] == "full"


def test_unknown_historic_scope_stays_current_and_reported_as_unknown(
    tmp_path: Path,
) -> None:
    unknown = {
        "seconds": 60,
        "interrupted": {"chapter": "labs/demo", "example": None},
        "not_run": [],
    }
    _write_run(
        tmp_path / "artifacts" / "unknown" / "benchmark_test_results.json",
        run_id="unknown-scope",
        timestamp="2026-11-28T10:00:00Z",
        chapter="labs_demo",
        benchmarks=[],
        run_state={"status": "timed_out", "suite_timeout": unknown},
    )
    _write_run(
        tmp_path / "artifacts" / "complete" / "benchmark_test_results.json",
        run_id="later-complete",
        timestamp="2026-11-28T11:00:00Z",
        chapter="labs_demo",
        benchmarks=[_qualified_result("example")],
        chapter_state={"status": "completed", "execution_scope": {"scope": "chapter"}},
    )

    data = load_benchmark_data(bench_roots=[tmp_path])

    assert [run["run_id"] for run in data["incomplete_runs"]] == ["unknown-scope"]
    (history,) = data["incomplete_run_history"]
    assert history["recency"] == "current"
    assert history["target_scopes"] == []
    assert history["remaining_targets"] == []

    report = generate_report(data, tmp_path / "unknown-report.html", format="html")
    html = report.read_text(encoding="utf-8")
    assert "unknown-scope" in html
    assert "scope unavailable" in html
    assert "labs_demo:*" not in html


def test_real_selected_target_interruption_before_launch_retires_after_sized_success(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bench_root = tmp_path / "bench"
    _write_pair(bench_root / "labs" / "demo", "selected")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(bench_commands, "BENCHMARK_AVAILABLE", True)
    monkeypatch.setattr(bench_commands, "TEST_FUNCTIONS_AVAILABLE", True)
    monkeypatch.setattr(bench_commands, "dump_environment_and_capabilities", lambda: None)
    monkeypatch.setattr(bench_commands, "get_gpu_state", lambda **_kwargs: {})
    monkeypatch.setattr(run_benchmarks_module, "dump_environment_and_capabilities", lambda: None)
    monkeypatch.setattr(run_benchmarks_module, "get_gpu_state", lambda **_kwargs: {})
    monkeypatch.setattr(run_benchmarks_module, "reset_cuda_state", lambda **_kwargs: None)
    monkeypatch.setattr(run_benchmarks_module, "reset_gpu_state", lambda: None)
    monkeypatch.setattr(run_benchmarks_module, "clean_build_directories", lambda _path: None)
    monkeypatch.setattr(run_benchmarks_module, "_reap_benchmark_process_leftovers", lambda *_args, **_kwargs: None)

    actual_torch = run_benchmarks_module.torch

    class CudaGate:
        def __getattr__(self, name):
            return getattr(actual_torch.cuda, name)

        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def device_count() -> int:
            return 1

    class TorchGate:
        cuda = CudaGate()

        def __getattr__(self, name):
            return getattr(actual_torch, name)

    monkeypatch.setattr(run_benchmarks_module, "torch", TorchGate())
    checkpoint = None

    def run_real_chapter(**kwargs):
        nonlocal checkpoint
        checkpoint = kwargs["deadline_checkpoint"]
        return run_benchmarks_module._test_chapter_impl(**kwargs)

    def interrupt_before_load(_path):
        assert checkpoint is not None
        assert checkpoint.active_result["example"] == "selected"
        assert checkpoint.active_result["attempt_state"] == "not_launched"
        raise SuiteDeadlineExceeded(60)

    monkeypatch.setattr(bench_commands, "test_chapter", run_real_chapter)
    monkeypatch.setattr(run_benchmarks_module, "load_benchmark", interrupt_before_load)

    result = bench_commands._execute_benchmarks(
        targets=["labs/demo:selected"],
        bench_root=bench_root,
        output_format="json",
        profile_type="none",
        suite_timeout=0,
        validity_profile="portable",
        artifacts_dir=str(tmp_path / "artifacts"),
        run_id="selected-before-launch",
        exit_on_failure=False,
    )
    source = Path(result["output_json"])
    payload = json.loads(source.read_text(encoding="utf-8"))
    (interrupted,) = payload["results"][0]["benchmarks"]
    assert interrupted["type"] == "python"
    assert interrupted["attempt_state"] == "not_launched"
    assert "baseline_device" not in interrupted

    inventory = payload["hardware_inventory"]
    success = {
        **_qualified_result("selected"),
        "validity_profile": "portable",
        "python_attempt": {"requested_device_count": 1},
    }
    _write_run(
        tmp_path / "artifacts" / "success" / "benchmark_test_results.json",
        run_id="sized-success",
        timestamp=(datetime.fromisoformat(payload["timestamp"]) + timedelta(seconds=1)).isoformat(),
        chapter="labs_demo",
        benchmarks=[success],
        run_state={
            "validity_profile": "portable",
            "hardware_inventory": inventory,
            "execution_filters": FULL_EXECUTION_FILTERS,
        },
    )

    data = load_benchmark_data(bench_roots=[tmp_path])

    assert data["unattributed_failures"] == []
    history = {row["run_id"]: row for row in data["unattributed_attempt_history"]}
    assert history["selected-before-launch"]["attempt_state"] == "not_launched"
    assert history["selected-before-launch"]["superseded_by"]["run_id"] == "sized-success"


def test_real_unit_exception_keeps_named_no_launch_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bench_root = tmp_path / "bench"
    _write_pair(bench_root / "labs" / "demo", "selected")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(bench_commands, "BENCHMARK_AVAILABLE", True)
    monkeypatch.setattr(bench_commands, "TEST_FUNCTIONS_AVAILABLE", True)
    monkeypatch.setattr(bench_commands, "dump_environment_and_capabilities", lambda: None)
    monkeypatch.setattr(bench_commands, "get_gpu_state", lambda **_kwargs: {})
    monkeypatch.setattr(run_benchmarks_module, "dump_environment_and_capabilities", lambda: None)
    monkeypatch.setattr(run_benchmarks_module, "get_gpu_state", lambda **_kwargs: {})
    monkeypatch.setattr(run_benchmarks_module, "reset_gpu_state", lambda: None)
    monkeypatch.setattr(run_benchmarks_module, "clean_build_directories", lambda _path: None)
    monkeypatch.setattr(
        run_benchmarks_module,
        "_reap_benchmark_process_leftovers",
        lambda *_args, **_kwargs: None,
    )

    actual_torch = run_benchmarks_module.torch

    class CudaGate:
        def __getattr__(self, name):
            return getattr(actual_torch.cuda, name)

        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def device_count() -> int:
            return 1

    class TorchGate:
        cuda = CudaGate()

        def __getattr__(self, name):
            return getattr(actual_torch, name)

    monkeypatch.setattr(run_benchmarks_module, "torch", TorchGate())
    checkpoint = None

    def run_real_chapter(**kwargs):
        nonlocal checkpoint
        checkpoint = kwargs["deadline_checkpoint"]
        return run_benchmarks_module._test_chapter_impl(**kwargs)

    def fail_reset_after_entry_is_published(*, allow_cuda_context: bool = False) -> None:
        del allow_cuda_context
        if checkpoint is None or checkpoint.active_result is None:
            return
        assert checkpoint.active_result["example"] == "selected"
        assert checkpoint.active_result["type"] == "python"
        assert checkpoint.active_result["attempt_state"] == "not_launched"
        raise RuntimeError("Synthetic reset failure before device binding")

    monkeypatch.setattr(bench_commands, "test_chapter", run_real_chapter)
    monkeypatch.setattr(run_benchmarks_module, "reset_cuda_state", fail_reset_after_entry_is_published)

    result = bench_commands._execute_benchmarks(
        targets=["labs/demo:selected"],
        bench_root=bench_root,
        output_format="json",
        profile_type="none",
        suite_timeout=0,
        validity_profile="portable",
        artifacts_dir=str(tmp_path / "artifacts"),
        run_id="unit-exception-before-binding",
        exit_on_failure=False,
    )
    source = Path(result["output_json"])
    payload = json.loads(source.read_text(encoding="utf-8"))
    (failed,) = payload["results"][0]["benchmarks"]
    assert failed["example"] == "selected"
    assert failed["type"] == "python"
    assert failed["attempt_state"] == "not_launched"
    assert "baseline_device" not in failed

    success = {
        **_qualified_result("selected"),
        "validity_profile": "portable",
        "python_attempt": {"requested_device_count": 1},
    }
    _write_run(
        tmp_path / "artifacts" / "later-success" / "benchmark_test_results.json",
        run_id="later-sized-success",
        timestamp=(datetime.fromisoformat(payload["timestamp"]) + timedelta(seconds=1)).isoformat(),
        chapter="labs_demo",
        benchmarks=[success],
        run_state={
            "validity_profile": "portable",
            "hardware_inventory": payload["hardware_inventory"],
            "execution_filters": FULL_EXECUTION_FILTERS,
        },
    )

    data = load_benchmark_data(bench_roots=[tmp_path])

    assert data["unattributed_failures"] == []
    history = {row["run_id"]: row for row in data["unattributed_attempt_history"]}
    assert history["unit-exception-before-binding"]["type"] == "python"
    assert history["unit-exception-before-binding"]["attempt_state"] == "not_launched"
    assert history["unit-exception-before-binding"]["superseded_by"]["run_id"] == (
        "later-sized-success"
    )


def test_device_binding_retires_no_launch_checkpoint_before_harness_work() -> None:
    device = run_benchmarks_module.torch.device("cpu")
    result = {"attempt_state": "not_launched"}
    benchmark = SimpleNamespace(
        _device=device,
        required_world_size=None,
        multi_gpu_required=False,
    )
    config = BenchmarkConfig(
        device=device,
        validity_profile="portable",
        enforce_environment_validation=False,
    )

    run_benchmarks_module._record_baseline_device(
        result,
        benchmark,
        device,
        config,
        single_device=True,
    )

    assert "attempt_state" not in result
    assert result["baseline_device"] == "cpu"
    assert result["hardware_key"] == "cpu"


def test_device_binding_interruption_preserves_no_launch_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = run_benchmarks_module.torch.device("cpu")
    result = {"attempt_state": "not_launched"}
    benchmark = SimpleNamespace(_device=device)
    config = BenchmarkConfig(
        device=device,
        validity_profile="portable",
        enforce_environment_validation=False,
    )

    def interrupt_device_binding(_device):
        raise SuiteDeadlineExceeded(60)

    monkeypatch.setattr(run_benchmarks_module.torch, "device", interrupt_device_binding)

    with pytest.raises(SuiteDeadlineExceeded):
        run_benchmarks_module._record_baseline_device(
            result,
            benchmark,
            device,
            config,
            single_device=True,
        )

    assert result == {"attempt_state": "not_launched"}


def test_untyped_native_no_launch_is_wildcard_but_typed_python_is_not(
    tmp_path: Path,
) -> None:
    run_state = {
        "validity_profile": "strict",
        "hardware_inventory": B200_INVENTORY,
        "execution_filters": FULL_EXECUTION_FILTERS,
    }
    _write_run(
        tmp_path / "artifacts" / "failures" / "benchmark_test_results.json",
        run_id="native-preflight",
        timestamp="2026-11-29T10:00:00Z",
        chapter="labs_demo",
        benchmarks=[
            {
                "example": "native_untyped",
                "status": "failed_error",
                "hardware_key": None,
                "optimizations": [],
            },
            {
                "example": "typed_python",
                "type": "python",
                "status": "failed_error",
                "attempt_state": "not_launched",
                "hardware_key": None,
                "optimizations": [],
            },
        ],
        run_state=run_state,
        chapter_state={"status": "failed_preflight"},
    )
    cuda_outcomes = []
    for name in ("native_untyped", "typed_python"):
        outcome = _qualified_result(name)
        outcome["type"] = "cuda"
        cuda_outcomes.append(outcome)
    _write_run(
        tmp_path / "artifacts" / "cuda-success" / "benchmark_test_results.json",
        run_id="cuda-success",
        timestamp="2026-11-29T11:00:00Z",
        chapter="labs_demo",
        benchmarks=cuda_outcomes,
        run_state=run_state,
    )

    data = load_benchmark_data(bench_roots=[tmp_path])

    assert [row["name"] for row in data["unattributed_failures"]] == ["typed_python"]
    history = {
        (row["run_id"], row["name"]): row
        for row in data["unattributed_attempt_history"]
    }
    assert history[("native-preflight", "native_untyped")]["type_recorded"] is False
    assert history[("native-preflight", "native_untyped")]["superseded_by"]["run_id"] == "cuda-success"
    assert history[("native-preflight", "typed_python")]["type_recorded"] is True
    assert history[("native-preflight", "typed_python")]["recency"] == "current"


def test_same_cohort_capability_skip_retires_only_its_incomplete_target(
    tmp_path: Path,
) -> None:
    scope = {
        "validity_profile": "strict",
        "hardware_inventory": B200_INVENTORY,
        "execution_filters": FULL_EXECUTION_FILTERS,
    }
    timeout = {
        "seconds": 60,
        "interrupted": None,
        "not_run": [{"chapter": "labs_demo", "examples": ["pending"]}],
    }
    _write_run(
        tmp_path / "artifacts" / "timeout" / "benchmark_test_results.json",
        run_id="pending-timeout",
        timestamp="2026-11-29T10:00:00Z",
        chapter="labs_demo",
        benchmarks=[],
        run_state={"status": "timed_out", "suite_timeout": timeout, **scope},
    )
    _write_run(
        tmp_path / "artifacts" / "unrelated" / "benchmark_test_results.json",
        run_id="unrelated-chapter-completion",
        timestamp="2026-11-29T11:00:00Z",
        chapter="labs_demo",
        benchmarks=[_qualified_result("other")],
        run_state=scope,
        chapter_state={"status": "completed", "execution_scope": {"scope": "chapter"}},
    )
    mismatched_skip = {
        "example": "pending",
        "type": "cuda",
        "status": "skipped",
        "hardware_key": None,
        "error": "Capability unavailable",
        "skip_reason": "Required CUDA capability is unavailable",
        "optimizations": [],
    }
    generic_skip = {
        **mismatched_skip,
        "error": "Example excluded by policy",
    }
    generic_skip.pop("skip_reason")
    _write_run(
        tmp_path / "artifacts" / "generic-skip" / "benchmark_test_results.json",
        run_id="generic-skip",
        timestamp="2026-11-29T11:30:00Z",
        chapter="labs_demo",
        benchmarks=[generic_skip],
        run_state=scope,
    )
    _write_run(
        tmp_path / "artifacts" / "mismatched-skip" / "benchmark_test_results.json",
        run_id="mismatched-skip",
        timestamp="2026-11-29T12:00:00Z",
        chapter="labs_demo",
        benchmarks=[mismatched_skip],
        run_state={**scope, "hardware_inventory": H100_INVENTORY},
    )

    still_current = load_benchmark_data(bench_roots=[tmp_path])
    assert [run["run_id"] for run in still_current["incomplete_runs"]] == ["pending-timeout"]

    _write_run(
        tmp_path / "artifacts" / "matching-skip" / "benchmark_test_results.json",
        run_id="matching-capability-skip",
        timestamp="2026-11-29T13:00:00Z",
        chapter="labs_demo",
        benchmarks=[mismatched_skip],
        run_state=scope,
    )

    retired = load_benchmark_data(bench_roots=[tmp_path])
    assert retired["incomplete_runs"] == []
    history = {run["run_id"]: run for run in retired["incomplete_run_history"]}
    assert history["pending-timeout"]["superseded_by"]["run_id"] == "matching-capability-skip"


def test_real_reasoned_hold_and_informational_skip_retire_pending_targets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bench_root = tmp_path / "bench"
    chapter_dir = bench_root / "labs" / "demo"
    hold_reason = "Held until a matched accuracy calibration is available"
    informational_reason = "Informational example is documented but not benchmarked"
    _write_held_pair(chapter_dir, "held", hold_reason)
    _write_pair(chapter_dir, "info")

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(bench_commands, "BENCHMARK_AVAILABLE", True)
    monkeypatch.setattr(bench_commands, "TEST_FUNCTIONS_AVAILABLE", True)
    monkeypatch.setattr(bench_commands, "dump_environment_and_capabilities", lambda: None)
    monkeypatch.setattr(bench_commands, "get_gpu_state", lambda **_kwargs: {})
    monkeypatch.setattr(run_benchmarks_module, "dump_environment_and_capabilities", lambda: None)
    monkeypatch.setattr(run_benchmarks_module, "get_gpu_state", lambda **_kwargs: {})
    monkeypatch.setattr(run_benchmarks_module, "reset_cuda_state", lambda **_kwargs: None)
    monkeypatch.setattr(run_benchmarks_module, "reset_gpu_state", lambda: None)
    monkeypatch.setattr(run_benchmarks_module, "clean_build_directories", lambda _path: None)
    monkeypatch.setattr(
        run_benchmarks_module,
        "_reap_benchmark_process_leftovers",
        lambda *_args, **_kwargs: None,
    )

    actual_torch = run_benchmarks_module.torch

    class CudaGate:
        def __getattr__(self, name):
            return getattr(actual_torch.cuda, name)

        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def device_count() -> int:
            return 1

    class TorchGate:
        cuda = CudaGate()

        def __getattr__(self, name):
            return getattr(actual_torch, name)

    monkeypatch.setattr(run_benchmarks_module, "torch", TorchGate())
    monkeypatch.setattr(
        run_benchmarks_module,
        "is_informational_example",
        lambda _chapter, example: example == "info",
    )
    real_test_chapter = bench_commands.test_chapter

    def run_real_chapter(**kwargs):
        kwargs["enforce_environment_validation"] = False
        return real_test_chapter(**kwargs)

    monkeypatch.setattr(bench_commands, "test_chapter", run_real_chapter)
    writer_root = tmp_path / "writer-root"
    result = bench_commands._execute_benchmarks(
        targets=["labs/demo:held", "labs/demo:info"],
        bench_root=bench_root,
        output_format="json",
        profile_type="none",
        suite_timeout=0,
        validity_profile="portable",
        artifacts_dir=str(writer_root / "artifacts"),
        run_id="terminal-nonexecution-rows",
        exit_on_failure=False,
    )
    payload = json.loads(Path(result["output_json"]).read_text(encoding="utf-8"))
    assert {chapter["chapter"] for chapter in payload["results"]} == {"labs_demo"}
    rows = {
        row["example"]: row
        for chapter in payload["results"]
        for row in chapter["benchmarks"]
    }
    assert rows["held"]["status"] == "comparison_unavailable"
    assert rows["held"]["comparison_unavailable_reason"] == hold_reason
    assert rows["held"]["attempt_state"] == "not_launched"
    assert rows["info"]["status"] == "skipped"
    assert rows["info"]["skip_reason"] == informational_reason
    assert rows["info"]["informational"] is True
    assert rows["info"]["attempt_state"] == "not_launched"
    summaries = {
        chapter["benchmarks"][0]["example"]: chapter["summary"]
        for chapter in payload["results"]
    }
    assert summaries["info"]["informational"] == 1
    assert summaries["info"]["total_benchmarks"] == 0
    assert summaries["info"]["total_skipped"] == 0
    assert summaries["held"]["total_benchmarks"] == 1
    assert summaries["held"]["comparison_unavailable"] == 1

    scope = {
        "validity_profile": "portable",
        "hardware_inventory": payload["hardware_inventory"],
        "execution_filters": FULL_EXECUTION_FILTERS,
    }
    control_root = tmp_path / "control-root"
    for run_id, example in (("held-timeout", "held"), ("info-timeout", "info")):
        _write_run(
            control_root / "artifacts" / run_id / "benchmark_test_results.json",
            run_id=run_id,
            timestamp="2000-01-01T10:00:00Z",
            chapter="labs_demo",
            benchmarks=[],
            run_state={
                "status": "timed_out",
                "suite_timeout": {
                    "seconds": 60,
                    "interrupted": None,
                    "not_run": [{"chapter": "labs_demo", "examples": [example]}],
                },
                **scope,
            },
        )
    _write_run(
        control_root / "artifacts" / "unreasoned-hold" / "benchmark_test_results.json",
        run_id="unreasoned-hold",
        timestamp="2000-01-01T11:00:00Z",
        chapter="labs_demo",
        benchmarks=[
            {
                "example": "held",
                "type": "python",
                "status": "comparison_unavailable",
                "hardware_key": None,
                "optimizations": [],
            }
        ],
        run_state=scope,
    )

    controls = load_benchmark_data(bench_roots=[control_root])
    assert {run["run_id"] for run in controls["incomplete_runs"]} == {
        "held-timeout",
        "info-timeout",
    }

    retired = load_benchmark_data(bench_roots=[control_root, writer_root])
    assert retired["incomplete_runs"] == []
    history = {run["run_id"]: run for run in retired["incomplete_run_history"]}
    held_by = history["held-timeout"]["superseded_by"]
    assert held_by["status"] == "comparison_unavailable"
    assert held_by["comparison_unavailable_reason"] == hold_reason
    info_by = history["info-timeout"]["superseded_by"]
    assert info_by["status"] == "skipped"
    assert info_by["skip_reason"] == informational_reason


def test_historic_reasoned_hold_retires_matching_incomplete_target(
    tmp_path: Path,
) -> None:
    scope = {
        "validity_profile": "strict",
        "hardware_inventory": B200_INVENTORY,
        "execution_filters": FULL_EXECUTION_FILTERS,
    }
    _write_run(
        tmp_path / "artifacts" / "timeout" / "benchmark_test_results.json",
        run_id="held-timeout",
        timestamp="2026-11-29T10:00:00Z",
        chapter="labs_demo",
        benchmarks=[],
        run_state={
            "status": "timed_out",
            "suite_timeout": {
                "seconds": 60,
                "interrupted": None,
                "not_run": [{"chapter": "labs_demo", "examples": ["held"]}],
            },
            **scope,
        },
    )
    reason = "Held until a matched output policy is available"
    _write_run(
        tmp_path / "artifacts" / "historic-hold" / "benchmark_test_results.json",
        run_id="historic-reasoned-hold",
        timestamp="2026-11-29T11:00:00Z",
        chapter="labs_demo",
        benchmarks=[
            {
                "example": "held",
                "type": "python",
                "status": "comparison_unavailable",
                "hardware_key": None,
                "error": reason,
                "optimizations": [],
            }
        ],
        run_state=scope,
    )

    data = load_benchmark_data(bench_roots=[tmp_path])

    assert data["incomplete_runs"] == []
    (history,) = data["incomplete_run_history"]
    assert history["superseded_by"]["comparison_unavailable_reason"] == reason


def test_executed_terminal_failure_retires_only_matching_incomplete_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scope = {
        "validity_profile": "strict",
        "hardware_inventory": B200_INVENTORY,
        "execution_filters": FULL_EXECUTION_FILTERS,
    }
    timeout = {
        "seconds": 60,
        "interrupted": None,
        "not_run": [{"chapter": "labs_demo", "examples": ["pending"]}],
    }
    _write_run(
        tmp_path / "artifacts" / "timeout" / "benchmark_test_results.json",
        run_id="pending-timeout",
        timestamp="2026-11-29T10:00:00Z",
        chapter="labs_demo",
        benchmarks=[],
        run_state={"status": "timed_out", "suite_timeout": timeout, **scope},
    )

    def failure(**fields: object) -> dict:
        return {
            "example": "pending",
            "type": "python",
            "status": "failed_error",
            "hardware_key": None,
            "error": "The selected attempt failed after device binding",
            "optimizations": [],
            **fields,
        }

    controls = [
        (
            "unproven-failure",
            "2026-11-29T11:00:00Z",
            failure(),
            scope,
        ),
        (
            "no-launch-failure",
            "2026-11-29T11:10:00Z",
            failure(attempt_state="not_launched", baseline_device="cuda:0"),
            scope,
        ),
        (
            "nonterminal-row",
            "2026-11-29T11:20:00Z",
            failure(status="running", baseline_device="cuda:0"),
            scope,
        ),
        (
            "unrelated-failure",
            "2026-11-29T11:30:00Z",
            failure(example="other", baseline_device="cuda:0"),
            scope,
        ),
        (
            "mismatched-cohort-failure",
            "2026-11-29T11:40:00Z",
            failure(baseline_device="cuda:0"),
            {**scope, "hardware_inventory": H100_INVENTORY},
        ),
    ]
    for run_id, timestamp, row, run_state in controls:
        _write_run(
            tmp_path / "artifacts" / run_id / "benchmark_test_results.json",
            run_id=run_id,
            timestamp=timestamp,
            chapter="labs_demo",
            benchmarks=[row],
            run_state=run_state,
        )

    still_current = load_benchmark_data(bench_roots=[tmp_path])
    assert [run["run_id"] for run in still_current["incomplete_runs"]] == [
        "pending-timeout"
    ]

    _write_run(
        tmp_path / "artifacts" / "matching-failure" / "benchmark_test_results.json",
        run_id="matching-executed-failure",
        timestamp="2026-11-29T12:00:00Z",
        chapter="labs_demo",
        benchmarks=[failure(baseline_device="cuda:0")],
        run_state=scope,
    )

    retired = load_benchmark_data(bench_roots=[tmp_path])

    assert retired["incomplete_runs"] == []
    history = {run["run_id"]: run for run in retired["incomplete_run_history"]}
    superseding = history["pending-timeout"]["superseded_by"]
    assert superseding["run_id"] == "matching-executed-failure"
    assert superseding["status"] == "failed_error"
    assert superseding["baseline_device"] == "cuda:0"

    report = generate_report(retired, tmp_path / "terminal-failure-report.html", format="html")
    html = report.read_text(encoding="utf-8")
    assert "Current Hardware-Unknown Failures" in html
    assert "The selected attempt failed after device binding" in html

    class BenchmarkService:
        @staticmethod
        def data() -> dict:
            return retired

    class Engine:
        benchmark = BenchmarkService()

    monkeypatch.setattr(handlers, "get_engine", lambda: Engine())
    api = handlers.benchmark_data({"status": "failed"})
    assert api["incomplete_runs"] == []
    assert any(
        row.get("run_id") == "matching-executed-failure" for row in api["benchmarks"]
    )


def test_unknown_scope_policy_is_visible_and_compare_does_not_relabel_other_chapters(
    tmp_path: Path,
) -> None:
    baseline = tmp_path / "baseline.json"
    baseline.write_text(
        json.dumps(
            {
                "run_id": "baseline",
                "timestamp": "2026-11-29T10:00:00Z",
                "results": [
                    {"chapter": "labs_x", "benchmarks": [_qualified_result("possibly_missing")]},
                    {"chapter": "ch04", "benchmarks": [_qualified_result("actually_removed")]},
                ],
            }
        ),
        encoding="utf-8",
    )
    candidate = tmp_path / "candidate.json"
    unknown = {
        "seconds": 60,
        "interrupted": {"chapter": "labs/x", "example": None},
        "not_run": [],
    }
    _write_run(
        candidate,
        run_id="historic-unknown",
        timestamp="2026-11-29T11:00:00Z",
        chapter="labs_x",
        benchmarks=[],
        run_state={"status": "timed_out", "suite_timeout": unknown},
    )

    data = load_benchmark_data(data_file=candidate)
    (current,) = data["incomplete_runs"]
    assert current["retirement_policy"] == "manual_review_missing_scope_and_cohort"
    assert current["remaining_targets"] == []

    html_path = generate_report(data, tmp_path / "unknown.html", format="html")
    html = html_path.read_text(encoding="utf-8")
    assert "Incomplete Runs Without Recorded Cohort" in html
    assert "Retirement Policy" in html
    assert "Manual review, scope and cohort unavailable" in html
    assert "Recorded Cohort" in html
    assert "not recorded" in html
    assert "scope unavailable" in html

    pdf_lines = report_generator._incomplete_run_pdf_lines(data["incomplete_runs"])
    assert pdf_lines == [
        "historic-unknown | timed out | 2026-11-29T11:00:00Z | scope unavailable | "
        "Manual review, scope and cohort unavailable | not recorded"
    ]
    try:
        from pypdf import PdfReader
    except ImportError:
        PdfReader = None
    if report_generator.REPORTLAB_AVAILABLE and PdfReader is not None:
        pdf_path = generate_report(data, tmp_path / "unknown.pdf", format="pdf")
        pdf_text = " ".join(
            "\n".join(page.extract_text() or "" for page in PdfReader(pdf_path).pages).split()
        )
        assert "Incomplete Runs Without Recorded Cohort" in pdf_text
        assert "Retirement Policy" in pdf_text
        assert "Manual review, scope and cohort unavailable" in pdf_text
        assert "scope unavailable" in pdf_text
        assert "not recorded" in pdf_text

    comparison = handlers.compare_benchmark_files(baseline, candidate, top=10)
    (incomplete,) = comparison["incomplete_benchmarks"]["candidate"]
    assert incomplete["key"] == "labs_x:possibly_missing"
    assert incomplete["incomplete_status"] == "incomplete, scope unavailable"
    assert incomplete["retirement_policy"] == "manual_review_missing_scope_and_cohort"
    assert incomplete["incomplete_validity_profile"] is None
    assert incomplete["incomplete_hardware_inventory"] is None
    assert incomplete["incomplete_execution_filters"] is None
    assert [row["key"] for row in comparison["removed_benchmarks"]] == [
        "ch04:actually_removed"
    ]

    cli = CliRunner().invoke(
        bench_commands.app,
        ["compare-runs", "--baseline", str(baseline), "--candidate", str(candidate)],
    )
    assert cli.exit_code == 0, cli.output
    assert "candidate labs_x:possibly_missing: incomplete, scope unavailable" in cli.stdout
    assert "retirement policy manual review missing scope and cohort" in cli.stdout
    assert "ch04:actually_removed" in cli.stdout


def test_report_renders_only_remaining_incomplete_targets(
    tmp_path: Path,
) -> None:
    timeout = {
        "seconds": 60,
        "interrupted": None,
        "not_run": [
            {
                "chapter": "labs/demo",
                "examples": ["retired_target", "still_pending"],
            }
        ],
    }
    run_state = {
        "validity_profile": "strict",
        "hardware_inventory": B200_INVENTORY,
        "execution_filters": FULL_EXECUTION_FILTERS,
    }
    _write_run(
        tmp_path / "artifacts" / "timeout" / "benchmark_test_results.json",
        run_id="partial-timeout",
        timestamp="2026-11-28T10:00:00Z",
        chapter="labs_demo",
        benchmarks=[],
        run_state={"status": "timed_out", "suite_timeout": timeout, **run_state},
    )
    _write_run(
        tmp_path / "artifacts" / "retired" / "benchmark_test_results.json",
        run_id="retired-success",
        timestamp="2026-11-28T11:00:00Z",
        chapter="labs_demo",
        benchmarks=[_qualified_result("retired_target")],
        run_state=run_state,
    )

    data = load_benchmark_data(bench_roots=[tmp_path])
    report = generate_report(data, tmp_path / "remaining-report.html", format="html")
    html = report.read_text(encoding="utf-8")

    assert "labs_demo:still_pending" in html
    assert "labs_demo:retired_target" not in html
    assert "Matching recorded cohort outcome" in html
    assert "profile strict" in html
    assert "inventory 1 visible CUDA device(s): NVIDIA B200" in html
    assert "filters Python and CUDA" in html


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


def test_benchmark_data_normalizes_historic_lab_chapter_filter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    row = {
        "chapter": "labs_demo",
        "name": "gemm",
        "type": "python",
        "status": "succeeded",
        "hardware_key": "b200",
        "validity_profile": "strict",
        "speedup": 2.0,
    }

    class BenchmarkService:
        @staticmethod
        def data() -> dict:
            return {
                "timestamp": "2026-11-28T10:00:00Z",
                "benchmarks": [row],
                "diagnostics": [],
                "current_outcomes": [row],
                "summary": {},
                "incomplete_runs": [],
                "incomplete_run_history": [],
            }

    class Engine:
        benchmark = BenchmarkService()

    monkeypatch.setattr(handlers, "get_engine", lambda: Engine())

    payload = handlers.benchmark_data({"chapter": "labs/demo"})

    assert payload["pagination"]["total"] == 1
    assert payload["benchmarks"][0]["chapter"] == "labs_demo"
    assert set(payload) == {
        "timestamp",
        "ingest_errors",
        "summary",
        "incomplete_runs",
        "incomplete_run_history",
        "benchmarks",
        "pagination",
        "filters",
    }
