from __future__ import annotations

import csv
import io
import json
import sys
import urllib.request
from pathlib import Path

import pytest

from core.benchmark.expectations import COMPARISON_VERIFICATION_VERSION
from core.analysis.performance_analyzer import PerformanceAnalyzer, load_benchmark_data
from core.analysis.reporting import BenchmarkData, BenchmarkReport, generate_report


@pytest.mark.parametrize("source", ["missing.json", "http://127.0.0.1:6970"])
def test_generate_report_requires_local_json_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    def reject_network(*_args, **_kwargs):
        pytest.fail("Report generation attempted a network request")

    monkeypatch.setattr(urllib.request, "urlopen", reject_network)
    input_path = tmp_path / source if source == "missing.json" else source
    output_path = tmp_path / "report.html"

    with pytest.raises(FileNotFoundError, match="Benchmark JSON file not found"):
        generate_report(input_path, output_path, format="html")

    assert not output_path.exists()

from tests.comparison_fixtures import comparison_receipts, comparison_summary

def _write_results(path: Path, timestamp: str, run_id: str | None, rows: list[dict], **metadata) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "run_id": run_id,
        "timestamp": timestamp,
        "results": [{"chapter": "ch01", "benchmarks": rows}],
        **metadata,
    }), encoding="utf-8")


def _verified_optimization(speedup: float, time_ms: float) -> dict:
    return {"status": "succeeded", "speedup": speedup, "time_ms": time_ms, **comparison_receipts()}


def _write_cohort_run(
    root: Path, run_id: str, date: str, *, model: str | None, profile: str | None,
    status: str, sidecar: bool = False, event_run_id: str | None = None,
    native_wrapper: bool = False,
) -> None:
    run_dir = root / "artifacts" / "runs" / run_id
    results = run_dir / "results" / "benchmark_test_results.json"
    row = {
        "example": "gemm", "type": "cuda" if native_wrapper else "python",
        "status": status, "baseline_file": "baseline_gemm.py",
    }
    if status == "succeeded":
        row.update(baseline_time_ms=12.0, best_speedup=2.0, optimizations=[_verified_optimization(2.0, 6.0)])
    _write_results(results, date, run_id, [row])

    if model is not None:
        manifest = {"target_label": "ch01:gemm", "variant": "baseline", "file": "baseline_gemm.py", "manifest": {
            "hardware": {"gpu_model": model} if model != "cpu" else {},
            "config": {"device": "cpu"} if model == "cpu" else {"device": "cuda:0"},
        }}
        if profile is not None and event_run_id is None:
            manifest["manifest"]["config"]["validity_profile"] = profile
        if sidecar:
            (run_dir / "manifest.json").write_text(json.dumps({"run_id": run_id, "manifests": [manifest]}), encoding="utf-8")
        else:
            payload = json.loads(results.read_text(encoding="utf-8"))
            payload["results"][0]["manifests"] = [manifest]
            results.write_text(json.dumps(payload), encoding="utf-8")
    if profile is not None:
        events = run_dir / "logs" / "benchmark_events.jsonl"
        events.parent.mkdir()
        events.write_text(json.dumps({
            "event_type": "run_start", "run_id": event_run_id or run_id, "validity_profile": profile,
        }) + "\n", encoding="utf-8")


@pytest.mark.parametrize("new_status", ["skipped", "failed_verification"])
@pytest.mark.parametrize(("new_model", "new_profile", "same_cohort"), [
    ("B200", "strict", True),
    ("NVIDIA B200", "portable", False),
    ("NVIDIA H100", "strict", False),
    ("cpu", "portable", False),
    (None, "portable", False),
    (None, "strict", False),
    ("NVIDIA B200", None, False),
    (None, None, False),
])
def test_report_supersession_uses_the_recorded_hardware_and_validity_profile(
    tmp_path: Path, new_model: str | None, new_profile: str | None, same_cohort: bool, new_status: str
) -> None:
    _write_cohort_run(tmp_path, "prior", "2026-01-01", model="NVIDIA B200", profile="strict", status="succeeded")
    _write_cohort_run(
        tmp_path, "later", "2026-01-02", model=new_model, profile=new_profile,
        status=new_status, event_run_id="later",
    )

    data = load_benchmark_data(bench_roots=[tmp_path])

    assert len(data["latest_outcomes"]) == (1 if same_cohort else 2)
    assert data["summary"]["qualified"] == (0 if same_cohort else 1)
    assert data["summary"]["avg_speedup"] == data["summary"]["max_speedup"] == (0.0 if same_cohort else 2.0)
    (diagnostic,) = data["diagnostics"]
    assert diagnostic["run_id"] == "later"
    assert diagnostic.get("validity_profile") == new_profile
    if same_cohort:
        assert data["benchmarks"] == []
        (prior,) = data["superseded_benchmarks"]
        assert prior["newer_diagnostic"]["run_id"] == "later"
        assert prior["newer_diagnostic"]["status"] == new_status
    else:
        assert data["superseded_benchmarks"] == []
        (prior,) = data["benchmarks"]
    assert (prior["hardware_key"], prior["validity_profile"], prior["speedup"]) == ("b200", "strict", 2.0)


def test_report_retains_two_proven_cohorts_and_ignores_an_unbound_profile(tmp_path: Path) -> None:
    _write_cohort_run(tmp_path, "b200", "2026-01-01", model="NVIDIA B200", profile="strict", status="succeeded")
    _write_cohort_run(
        tmp_path, "b200-portable", "2026-01-02", model="NVIDIA B200", profile="portable", status="succeeded", sidecar=True,
    )
    _write_cohort_run(
        tmp_path, "unbound", "2026-01-03", model="NVIDIA B200", profile="strict",
        status="skipped", event_run_id="other_run",
    )

    data = load_benchmark_data(bench_roots=[tmp_path])

    assert data["summary"]["qualified"] == 2
    assert data["superseded_benchmarks"] == []
    (diagnostic,) = data["diagnostics"]
    assert diagnostic["hardware_key"] == "b200"
    assert "validity_profile" not in diagnostic
    entries = PerformanceAnalyzer(lambda: data).get_categorized_leaderboards()["leaderboards"]["speed"]["entries"]
    assert {(row["name"], row["hardware_key"], row["validity_profile"], row["cohort_rank"]) for row in entries} == {
        ("ch01:gemm", "b200", "strict", 1), ("ch01:gemm", "b200", "portable", 1),
    }
    assert {row["validity_profile"] for row in data["summary"]["by_cohort"]} == {"strict", "portable"}


def test_cli_analysis_shows_cohorts_in_text_rankings(tmp_path: Path) -> None:
    from typer.testing import CliRunner
    from core.benchmark.bench_commands import _analysis_benchmark_label, app

    path = tmp_path / "benchmark_test_results.json"
    data = []
    for hardware, validity, speedup in (("b200", "strict", 2.0), ("2x_b200", "portable", 4.0)):
        data.append({
            "example": "gemm", "status": "succeeded", "baseline_time_ms": 12.0,
            "hardware_key": hardware, "validity_profile": validity, "best_speedup": speedup,
            "optimizations": [_verified_optimization(speedup, 12.0 / speedup)],
        })
    _write_results(path, "2026-01-01", "multi-cohort", data)
    runner = CliRunner()

    analysis = runner.invoke(app, ["analyze", "--data-file", str(path)])
    menu = runner.invoke(app, ["tui", "--data-file", str(path)], input="1\n2\n8\nq\n")

    assert analysis.exit_code == 0, analysis.output
    assert menu.exit_code == 0, menu.output
    for label in ("ch01:gemm [b200 / strict]", "ch01:gemm [2x_b200 / portable]"):
        assert analysis.output.count(label) >= 3
        assert menu.output.count(label) == 2
    assert "No result in the same cohort" in analysis.output
    assert "Pareto Optimal Within Cohort" in menu.output
    assert "Pareto optimal within its cohort" in menu.output
    assert _analysis_benchmark_label({"name": "legacy", "hardware_key": "b200"}) == "legacy"


def test_native_wrapper_report_uses_the_exact_python_baseline_file(tmp_path: Path) -> None:
    _write_cohort_run(
        tmp_path, "b200", "2026-01-01", model="NVIDIA B200", profile="strict",
        status="succeeded", native_wrapper=True,
    )
    _write_cohort_run(
        tmp_path, "h100", "2026-01-02", model="NVIDIA H100", profile="strict",
        status="failed_error", native_wrapper=True,
    )
    data = load_benchmark_data(bench_roots=[tmp_path])
    assert [(row["type"], row["hardware_key"]) for row in data["benchmarks"]] == [("cuda", "b200")]
    assert data["superseded_benchmarks"] == []

    _write_cohort_run(
        tmp_path, "b200_failure", "2026-01-03", model="NVIDIA B200", profile="strict",
        status="failed_error", native_wrapper=True,
    )
    data = load_benchmark_data(bench_roots=[tmp_path])
    assert data["benchmarks"] == []
    (superseded,) = data["superseded_benchmarks"]
    assert superseded["hardware_key"] == "b200"
    assert superseded["newer_diagnostic"]["run_id"] == "b200_failure"


def test_unidentified_selected_device_does_not_borrow_the_manifest_gpu(tmp_path: Path) -> None:
    _write_cohort_run(tmp_path, "known", "2026-01-01", model="NVIDIA B200", profile="strict", status="succeeded")
    _write_cohort_run(tmp_path, "unidentified", "2026-01-02", model="NVIDIA B200", profile="strict", status="failed_error")
    path = tmp_path / "artifacts/runs/unidentified/results/benchmark_test_results.json"
    rejected = json.loads(path.read_text(encoding="utf-8"))
    rejected["results"][0]["benchmarks"][0].update(baseline_device="cuda:1", hardware_key=None)
    path.write_text(json.dumps(rejected), encoding="utf-8")

    data = load_benchmark_data(bench_roots=[tmp_path])

    (current,) = data["benchmarks"]
    (diagnostic,) = data["diagnostics"]
    assert current["hardware_key"] == "b200"
    assert "hardware_key" not in diagnostic
    assert data["superseded_benchmarks"] == []


def test_dispatched_hardware_uses_the_selected_device_index(monkeypatch) -> None:
    import torch

    from core.harness import run_benchmarks
    from core.harness.benchmark_harness import BaseBenchmark, BenchmarkConfig

    inspected_devices = []
    config = BenchmarkConfig(use_subprocess=False)

    def observed_model(index: int) -> str:
        inspected_devices.append(index)
        return "NVIDIA H100"

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(run_benchmarks, "_observed_cuda_model", observed_model)
    benchmark = BaseBenchmark()
    benchmark.device = torch.device("cuda:1")
    result = {}

    run_benchmarks._record_baseline_device(
        result, benchmark, torch.device("cuda:0"), config, single_device=True
    )

    assert inspected_devices == [1]
    assert result["baseline_device"] == "cuda:1"
    assert result["hardware_key"] == "h100"


@pytest.mark.parametrize("configured_workers", [None, 2])
def test_dispatched_torchrun_hardware_keeps_attempt_separate_from_attribution(
    monkeypatch, configured_workers,
) -> None:
    import torch

    from core.harness import run_benchmarks
    from core.harness.benchmark_harness import BaseBenchmark, BenchmarkConfig, BenchmarkHarness, LaunchVia

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.setattr(
        run_benchmarks, "_observed_cuda_model",
        lambda index: pytest.fail("Launcher GPU properties are not measured rank devices"),
    )
    config = BenchmarkConfig(launch_via=LaunchVia.TORCHRUN, nnodes="1", nproc_per_node=configured_workers)
    assert BenchmarkHarness(config=config)._world_size_hint(config) == (configured_workers or 1)
    result = {}

    run_benchmarks._record_baseline_device(
        result, BaseBenchmark(), torch.device("cuda:0"), config, single_device=False,
    )

    assert result["hardware_key"] is None
    assert result["torchrun_attempt"] == {
        "requested_local_world_size": configured_workers or 1,
        "requested_nodes": "1",
        "coordinator_device": "cuda:0",
    }
    assert "No measured torchrun rank device receipts" in result["hardware_attribution_error"]


def test_report_rejection_preserves_success_at_a_different_gpu_count(tmp_path: Path) -> None:
    for name, key in (("single", "b200"), ("double", "2x_b200")):
        _write_results(
            tmp_path / "artifacts" / name / "benchmark_test_results.json", "2026-01-01", name, [{
                "example": "gemm", "status": "succeeded", "baseline_time_ms": 12.0,
                "best_speedup": 2.0, "optimizations": [_verified_optimization(2.0, 6.0)],
            }], hardware_key=key, validity_profile="strict",
        )
    _write_results(
        tmp_path / "artifacts" / "later" / "benchmark_test_results.json", "2026-01-02", "later",
        [{"example": "gemm", "status": "failed_error", "baseline_device": "cuda:0", "hardware_key": "2x_b200"}],
        validity_profile="strict",
    )

    data = load_benchmark_data(bench_roots=[tmp_path])

    assert [item["run_id"] for item in data["benchmarks"]] == ["single"]
    assert [item["run_id"] for item in data["superseded_benchmarks"]] == ["double"]


def test_normal_producer_keeps_an_early_selection_failure_in_its_own_cohort(tmp_path: Path, monkeypatch) -> None:
    import torch

    from core.benchmark import bench_commands
    from core.harness import run_benchmarks

    for run_id, model, profile in (
        ("prior_cpu", "cpu", "strict"), ("prior_gpu", "NVIDIA B200", "strict"), ("unknown", None, None),
    ):
        _write_cohort_run(tmp_path, run_id, "2026-01-01", model=model, profile=profile, status="succeeded")

    chapter = tmp_path / "ch01"
    chapter.mkdir()
    source = '''\
import torch
from core.benchmark.verification_mixin import VerificationPayloadMixin
from core.harness.benchmark_harness import BaseBenchmark, BenchmarkConfig

class CpuSetupFailure(VerificationPayloadMixin, BaseBenchmark):
    allow_cpu = True

    def __init__(self):
        super().__init__()
        self.device = torch.device("cpu")

    def get_config(self):
        return BenchmarkConfig(device=self.device)

    def setup(self):
        raise RuntimeError("Intentional cohort test setup error")

    def benchmark_fn(self):
        raise AssertionError("The failing fixture must never be timed")

def get_benchmark():
    return CpuSetupFailure()
'''
    for arm in ("baseline", "optimized"):
        (chapter / f"{arm}_gemm.py").write_text(source, encoding="utf-8")

    # A launcher inventory is not evidence that this CPU arm executed on a GPU.
    inventory = {"visible_cuda_device_count": 1, "visible_cuda_models": ["NVIDIA B200"]}
    monkeypatch.setattr(bench_commands, "observed_run_hardware", lambda: inventory)
    actual_cuda_available = torch.cuda.is_available

    def admit_cpu_fixture_to_chapter() -> bool:
        # Bypass only the suite's chapter gate. The actual CPU harness still
        # performs its own environment and device checks.
        if sys._getframe(1).f_code is run_benchmarks._test_chapter_impl.__code__:
            return True
        return actual_cuda_available()

    monkeypatch.setattr(torch.cuda, "is_available", admit_cpu_fixture_to_chapter)
    monkeypatch.setenv("AISP_BENCHMARK_OWNER_RUN_ID", "before_test")
    monkeypatch.setenv("AISP_BENCHMARK_OWNER_PID", "before_test")
    execution = bench_commands._execute_benchmarks(
        targets=["ch01:gemm"], bench_root=tmp_path, output_format="json", profile_type="none",
        run_id="early_cpu_failure", validity_profile="strict", exit_on_failure=False,
    )

    written = json.loads(Path(execution["output_json"]).read_text(encoding="utf-8"))
    assert written["hardware_inventory"] == inventory
    assert written["validity_profile"] == "strict"
    (row,) = written["results"][0]["benchmarks"]
    assert row["status"] == "failed_error"
    assert row["baseline_device"] == row["hardware_key"] == "cpu"
    assert row["hardware_attribution_scope"] == "selected_baseline"
    assert written["results"][0]["manifests"] == []
    events_path = Path(execution["artifact_root"]) / "logs" / "benchmark_events.jsonl"
    events = [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines()]
    run_start = next(event for event in events if event["event_type"] == "run_start")
    assert run_start["hardware_inventory"] == inventory
    assert any(event.get("phase") == "baseline_timing" and event["event_type"] == "phase_start" for event in events)

    data = load_benchmark_data(bench_roots=[tmp_path])
    assert {row["run_id"] for row in data["benchmarks"]} == {"prior_gpu"}
    assert any(
        row["run_id"] == "unknown" and row["status"] == "unattributed"
        for row in data["diagnostics"]
    )
    (superseded,) = data["superseded_benchmarks"]
    assert superseded["run_id"] == "prior_cpu"
    assert superseded["newer_diagnostic"]["run_id"] == "early_cpu_failure"
    assert superseded["newer_diagnostic"]["hardware_attribution_scope"] == "selected_baseline"


def test_report_cannot_use_expectation_provenance_to_attach_a_skip_to_an_actual_cohort(tmp_path: Path) -> None:
    _write_cohort_run(tmp_path, "known", "2026-01-01", model="NVIDIA B200", profile="strict", status="succeeded")
    _write_cohort_run(tmp_path, "unknown", "2026-01-01", model=None, profile=None, status="succeeded")
    _write_results(
        tmp_path / "artifacts" / "later" / "benchmark_test_results.json", "2026-01-02", "later", [{
            "example": "gemm", "type": "python", "status": "skipped",
            "expectation": {"entry": {
                "example": "gemm",
                "type": "python",
                "provenance": {"hardware_key": "b200", "validity_profile": "strict"},
            }},
        }],
    )

    data = load_benchmark_data(bench_roots=[tmp_path])

    assert {row["run_id"] for row in data["benchmarks"]} == {"known"}
    assert not data["superseded_benchmarks"]
    diagnostics = {row["run_id"]: row for row in data["diagnostics"]}
    assert diagnostics["unknown"]["status"] == "unattributed"
    assert diagnostics["unknown"]["speedup"] == 2.0
    assert "hardware_key" not in diagnostics["later"]


def test_unattributed_measurements_stay_visible_without_joining_current_exports(tmp_path: Path) -> None:
    from core.profile_artifacts import export_benchmarks_csv, export_detailed_csv
    from core.report_export import generate_html_report

    def write_run(
        index: int, run_id: str, hardware_key: str | None,
        validity_profile: str | None, speedup: float | None,
    ) -> None:
        path = tmp_path / "artifacts" / "runs" / run_id / "results" / "benchmark_test_results.json"
        row = {"example": "gemm", "baseline_device": "cuda:0", "hardware_key": hardware_key}
        if speedup is None:
            row["status"] = "failed_verification"
            if hardware_key is None:
                del row["baseline_device"]
        else:
            row.update(
                status="succeeded",
                baseline_time_ms=16.0,
                best_speedup=speedup,
                optimizations=[_verified_optimization(speedup, 16.0 / speedup)],
            )
        _write_results(
            path, f"2026-01-0{index}T00:00:00Z", run_id, [row],
            validity_profile=validity_profile,
            hardware_inventory={"visible_cuda_device_count": 2, "visible_cuda_models": ["NVIDIA B200"] * 2},
            **({"hardware_key": "2x_b200"} if run_id == "unknown_failure" else {}),
        )

    write_run(1, "single", "b200", "strict", 2.0)
    write_run(2, "dual", "2x_b200", "strict", 4.0)
    write_run(3, "unknown_early", None, "strict", 8.0)
    write_run(4, "unknown_later", None, "strict", 16.0)
    write_run(5, "unknown_profile", "b200", None, 32.0)
    write_run(6, "unknown_failure", None, "strict", None)

    data = load_benchmark_data(bench_roots=[tmp_path])

    assert [(row["hardware_key"], row["speedup"]) for row in data["benchmarks"]] == [
        ("2x_b200", 4.0), ("b200", 2.0),
    ]
    assert data["summary"]["avg_speedup"] == 3.0
    assert data["summary"]["max_speedup"] == 4.0
    assert data["summary"]["total_benchmarks"] == 2
    assert data["summary"]["unattributed_history_count"] == 4
    assert data["summary"]["failed"] == 0
    assert {row["run_id"] for row in data["current_outcomes"]} == {"single", "dual"}
    assert {row["run_id"] for row in data["unattributed_history"]} == {
        "unknown_early", "unknown_later", "unknown_profile", "unknown_failure",
    }
    assert {
        (entry["hardware_key"], entry["validity_profile"]): (
            entry["total_benchmarks"], entry["qualified"], entry["avg_speedup"],
        )
        for entry in data["summary"]["by_cohort"]
    } == {("b200", "strict"): (1, 1, 2.0), ("2x_b200", "strict"): (1, 1, 4.0)}
    assert data["superseded_benchmarks"] == []
    diagnostics = {row["run_id"]: row for row in data["diagnostics"]}
    unknown = {
        row["run_id"]: row["speedup"] for row in data["latest_outcomes"]
        if row["status"] == "unattributed"
    }
    assert unknown == {"unknown_early": 8.0, "unknown_later": 16.0, "unknown_profile": 32.0}
    for run_id in unknown:
        assert diagnostics[run_id]["comparison_verified"] is True
        assert diagnostics[run_id]["optimized_time_ms"] == 16.0 / unknown[run_id]
    assert diagnostics["unknown_failure"]["status"] == "failed_verification"
    assert "hardware_key" not in diagnostics["unknown_failure"]

    for export in (export_benchmarks_csv, export_detailed_csv):
        rows = list(csv.DictReader(io.StringIO(export(data))))
        assert [
            (row["Evidence Scope"], row["Speedup"], row["Hardware Key"], row["Validity Profile"])
            for row in rows
        ] == [
            ("current", "4.00", "2x_b200", "strict"), ("current", "2.00", "b200", "strict"),
        ]
    dashboard = generate_html_report(data, {}, {}, {}, {}, {})
    assert "<div class='stat'>4</div><div class='label'>Unattributed History</div>" in dashboard
    assert "<td>2x_b200</td><td>strict</td>" in dashboard
    assert "<td>b200</td><td>strict</td>" in dashboard
    analyzer = PerformanceAnalyzer(lambda: data)
    assert {point["hardware_key"] for point in analyzer.get_pareto_frontier()["pareto_frontier"]} == {
        "b200", "2x_b200",
    }
    assert {row["hardware_key"] for row in analyzer.get_tradeoff_analysis()["tradeoffs"]} == {
        "b200", "2x_b200",
    }
    report_path = generate_report(data, tmp_path / "report.html", format="html")
    ranking, report_history = report_path.read_text(encoding="utf-8").split("Run Diagnostics", 1)
    assert "By Chapter and Cohort" in ranking
    assert "<td>2x_b200 / strict</td><td>1</td><td>4.00x</td>" in ranking
    assert "<td>b200 / strict</td><td>1</td><td>2.00x</td>" in ranking
    assert "Unattributed History" in ranking
    for run_id, value in unknown.items():
        speedup = f"{value:.2f}x"
        assert speedup not in ranking and speedup not in dashboard
        assert run_id in report_history and f"<td>unattributed</td><td>{speedup}</td>" in report_history

    write_run(7, "dual_failure", "2x_b200", "strict", None)
    data = load_benchmark_data(bench_roots=[tmp_path])
    (current,) = data["benchmarks"]
    assert current["run_id"] == "single"
    (superseded,) = data["superseded_benchmarks"]
    assert superseded["run_id"] == "dual"
    assert superseded["newer_diagnostic"]["run_id"] == "dual_failure"


def test_latest_qualified_measurement_is_selected_and_failures_stay_visible(tmp_path: Path) -> None:
    old = tmp_path / "artifacts" / "a" / "benchmark_test_results.json"
    new = tmp_path / "artifacts" / "b" / "benchmark_test_results.json"
    cohort = {"hardware_key": "b200", "validity_profile": "strict"}
    _write_results(old, "2026-01-01T00:00:00Z", "earlier", [
        {
            "example": "gemm", "status": "succeeded", "best_speedup": 8.0, "baseline_time_ms": 16.0,
            "optimizations": [_verified_optimization(8.0, 2.0)],
        },
    ], **cohort)
    legacy = tmp_path / "artifacts" / "legacy" / "benchmark_test_results.json"
    _write_results(legacy, "2026-01-01T00:00:00Z", None, [
        {"example": "gemm", "type": "cuda", "baseline_time_ms": 3.0, "best_speedup": 1.5, **comparison_summary(1.5, 2.0)},
    ], **cohort)
    failure_statuses = [
        "failed_verification", "failed_profiler", "failed_expectation_invalid",
        "failed_regression", "failed_no_speedup",
    ]
    _write_results(new, "2026-01-02T00:00:00Z", "later", [
        {
            "example": "gemm", "status": "succeeded", "baseline_time_ms": 10.0, "best_speedup": 2.0,
            "optimizations": [_verified_optimization(2.0, 5.0)],
        },
        *[
            {"example": "gemm", "status": status, "baseline_time_ms": 10.0, "best_speedup": 99.0}
            for status in failure_statuses
        ],
    ], **cohort)

    data = load_benchmark_data(bench_roots=[tmp_path])

    assert [(row["type"], row["speedup"]) for row in data["benchmarks"]] == [
        ("python", 2.0), ("cuda", 1.5),
    ]
    assert data["benchmarks"][0]["run_id"] == "later"
    assert data["benchmarks"][1]["status_source"] == "legacy_unrecorded"
    assert data["summary"]["avg_speedup"] == 1.75
    assert data["summary"]["max_speedup"] == 2.0
    assert {row["status"] for row in data["diagnostics"]} == set(failure_statuses)
    assert all(row["source_file"] == str(new) for row in data["diagnostics"])

    output = generate_report(new, tmp_path / "report.html", format="html")
    ranking, diagnostics = output.read_text(encoding="utf-8").split("Run Diagnostics")
    assert "99.00x" not in ranking
    assert "Top Performers" in ranking
    assert "99.00x" not in diagnostics
    assert "failed_profiler" in diagnostics


def test_explicit_variants_must_back_the_reported_speedup(tmp_path: Path) -> None:
    result = tmp_path / "benchmark_test_results.json"
    measured = _verified_optimization(2.0, 5.0)
    _write_results(result, "2026-01-02T00:00:00Z", "measured", [
        {
            "example": name,
            "status": "succeeded",
            "baseline_file": "baseline.py",
            "baseline_time_ms": 10.0,
            "best_speedup": speedup,
            "optimizations": optimizations,
        }
        for name, speedup, optimizations in [
            ("rejected_variant", 99.0, [{
                **measured, "status": "failed_verification", "speedup": 99.0, "comparison_verified": False,
            }]),
            ("unverified_pair", 2.0, [{**measured, "comparison_verified": False}]),
            ("legacy_verdict", 2.0, [{**measured, "comparison_verification_version": None}]),
            ("bare_verdict", 2.0, [{"status": "succeeded", "time_ms": 5.0, "speedup": 2.0,
                                     "comparison_verified": True, "comparison_verification_version": COMPARISON_VERIFICATION_VERSION}]),
            ("contradictory_receipt", 2.0, [{**measured, "verification": {"passed": False}}]),
            ("baseline_only", 1.0, []),
            ("invalid_variant_time", 1.0, [{**measured, "time_ms": 0.0, "speedup": 1.0}]),
            ("unsupported_best", 99.0, [measured]),
            ("inconsistent_pair", 99.0, [{**measured, "speedup": 99.0}]),
            ("measured_equal", 1.0, [{**measured, "time_ms": 10.0, "speedup": 1.0}]),
        ]
    ], hardware_key="b200", validity_profile="strict")

    data = load_benchmark_data(data_file=result)
    assert [row["name"] for row in data["benchmarks"]] == ["measured_equal"]
    assert data["summary"]["max_speedup"] == 1.0
    assert len(data["diagnostics"]) == 9
    assert all(row["status"] == "unqualified" for row in data["diagnostics"])
    assert all(row["optimized_time_ms"] is None for row in data["diagnostics"])
    diagnostic_speedups = {row["name"]: row["speedup"] for row in data["diagnostics"]}
    assert diagnostic_speedups["rejected_variant"] is None
    assert diagnostic_speedups["unverified_pair"] is None
    assert diagnostic_speedups["legacy_verdict"] is None
    assert diagnostic_speedups["bare_verdict"] is None
    assert diagnostic_speedups["contradictory_receipt"] is None

    output = generate_report(result, tmp_path / "report.html", format="html")
    ranking, diagnostics = output.read_text(encoding="utf-8").split("Run Diagnostics")
    assert "measured_equal" in ranking
    assert "99.00x" not in ranking
    assert "No verified optimization with measured timings and speedup" in diagnostics
    assert "Recorded best speedup disagrees with the best successful optimization" in diagnostics


def test_retired_hardware_contract_stays_in_history(tmp_path: Path) -> None:
    result = tmp_path / "benchmark_test_results.json"
    _write_results(result, "2026-11-28T00:00:00Z", "old-roster", [{
        "example": "distributed",
        "status": "succeeded",
        "hardware_key": "2x_b200",
        "validity_profile": "strict",
        "baseline_time_ms": 10.0,
        "best_speedup": 2.0,
        "optimizations": [{
            **_verified_optimization(2.0, 5.0),
            "comparison_verification_version": 3,
            "hardware_key": "2x_b200",
        }],
    }])

    data = load_benchmark_data(data_file=result)

    assert data["benchmarks"] == data["current_outcomes"] == []
    (retained,) = data["unattributed_history"]
    assert retained["run_id"] == "old-roster"
    assert retained["status"] == "unqualified"
    assert "hardware_key" not in retained


@pytest.mark.parametrize("placement", ["same", "rank_swap", "missing", "baseline_only"])
def test_distributed_report_requires_the_measured_rank_placement(tmp_path: Path, placement: str) -> None:
    from core.harness.run_benchmarks import _append_benchmark_result

    def receipt(order):
        return {
            "hardware_key": "2x_b200", "world_size": 2,
            "devices_by_rank": {
                str(rank): {
                    "device_type": "cuda", "ordinal": 0, "model": "NVIDIA B200",
                    "uuid": f"GPU-00000000-0000-0000-0000-{device:012d}",
                }
                for rank, device in enumerate(order)
            },
        }

    variant = {
        **_verified_optimization(2.0, 5.0),
        "hardware_key": "2x_b200", "torchrun_attempt": {},
    }
    if placement in {"same", "rank_swap"}:
        variant["torchrun_hardware"] = receipt((1, 2) if placement == "same" else (2, 1))
    if placement == "baseline_only":
        variant["status"] = "failed_error"
    row = {
        "example": "distributed", "status": "failed_error" if placement == "baseline_only" else "succeeded",
        "hardware_key": "2x_b200", "validity_profile": "strict", "torchrun_hardware": receipt((1, 2)),
        "baseline_time_ms": 10.0, "best_speedup": 2.0, "optimizations": [variant],
    }
    rows = []
    _append_benchmark_result(rows, row)
    if placement in {"missing", "rank_swap"}:
        assert rows[0]["hardware_key"] is None
        rows[0]["hardware_key"] = "2x_b200"  # A raw cohort claim cannot replace the receipt.
    result = tmp_path / "benchmark_test_results.json"
    _write_results(result, "2026-11-28T00:00:00Z", "distributed", rows)

    data = load_benchmark_data(data_file=result)

    if placement == "same":
        (current,) = data["benchmarks"]
        assert current["hardware_key"] == "2x_b200" and current["speedup"] == 2.0
    elif placement == "baseline_only":
        (current,) = data["current_outcomes"]
        assert current["status"] == "failed_error"
        assert current["hardware_attribution_scope"] == "measured_baseline"
    else:
        assert data["current_outcomes"] == []
        (diagnostic,) = data["unattributed_history"]
        assert diagnostic["status"] == "unattributed"
        assert "measured" in diagnostic["hardware_attribution_error"]


def test_normalized_rows_are_filtered_at_analysis_and_report_boundaries(tmp_path: Path) -> None:
    rows = [
        {"name": "legacy", "chapter": "ch01", "baseline_time_ms": 10.0, "speedup": 2.0, **comparison_summary(2.0, 5.0)},
        {"name": "reject", "chapter": "ch01", "status": "failed_profiler", "speedup": 99.0},
        {"name": "unverified", "chapter": "ch01", "status": "succeeded", "speedup": 70.0},
        {"name": "baseline_only", "chapter": "ch01", "status": "succeeded", "speedup": 1.0, "optimizations": []},
    ]
    analyzer = PerformanceAnalyzer(lambda: {"benchmarks": rows})

    entries = analyzer.get_categorized_leaderboards()["leaderboards"]["speed"]["entries"]
    assert [row["name"] for row in entries] == ["ch01:legacy"]
    assert [row["name"] for row in analyzer.get_pareto_frontier()["all_points"]] == ["ch01:legacy"]
    report = BenchmarkReport([BenchmarkData(**row) for row in rows[:3]])
    assert report.summary()["avg_speedup"] == 2.0

    output = generate_report({"benchmarks": rows}, tmp_path / "report.html", format="html")
    ranking, diagnostics = output.read_text(encoding="utf-8").split("Run Diagnostics")
    assert "legacy" in ranking.split("Top Performers", 1)[1]
    assert "99.00x" not in ranking
    assert "unverified" not in ranking
    assert "unverified" in diagnostics
    assert "99.00x" in diagnostics


@pytest.mark.parametrize("payload", ['{not-json', '{}', '{"results": [{"chapter": "ch01", "benchmarks": [42]}]}'])
def test_malformed_input_is_explicit_and_discovered_scan_retains_error(tmp_path: Path, payload: str) -> None:
    data_file = tmp_path / "benchmark_test_results.json"
    data_file.write_text(payload, encoding="utf-8")

    with pytest.raises(ValueError, match=data_file.name):
        load_benchmark_data(data_file=data_file)
    with pytest.raises(ValueError, match=data_file.name):
        PerformanceAnalyzer(lambda: load_benchmark_data(data_file=data_file)).get_pareto_frontier()
    with pytest.raises(ValueError, match=data_file.name):
        generate_report(data_file, tmp_path / "report.html", format="html")
    assert not (tmp_path / "report.html").exists()

    data = load_benchmark_data(bench_roots=[tmp_path])
    assert data["benchmarks"] == []
    assert data["ingest_errors"][0]["source_file"] == str(data_file)


@pytest.mark.parametrize(
    ("latest_result", "latest_status", "attempt_run_id", "attempt_status"),
    [
        (
            {"status": "failed_verification", "best_speedup": 99.0},
            "failed_verification",
            "latest",
            "failed_verification",
        ),
        (
            {"status": "succeeded", "best_speedup": 99.0, "optimizations": []},
            "unqualified",
            "later",
            "failed_verification",
        ),
    ],
)
def test_header_only_diagnostics_do_not_retire_an_attributed_measurement(
    tmp_path: Path,
    latest_result: dict,
    latest_status: str,
    attempt_run_id: str,
    attempt_status: str,
) -> None:
    old = tmp_path / "artifacts/a/benchmark_test_results.json"
    new = tmp_path / "artifacts/b/benchmark_test_results.json"
    alternate = tmp_path / "artifacts/c/benchmark_test_results.json"
    cohort = {"hardware_key": "b200", "validity_profile": "strict"}
    qualified = {
        "status": "succeeded", "baseline_time_ms": 10.0, "best_speedup": 2.0,
        "optimizations": [_verified_optimization(2.0, 5.0)],
    }
    failed = {"status": "failed_verification", "best_speedup": 99.0}
    _write_results(old, "2026-01-01T00:00:00Z", "earlier", [
        {
            "example": "broke", **qualified, "best_speedup": 8.0,
            "optimizations": [_verified_optimization(8.0, 1.25)],
        },
        {"example": "fixed", **failed},
        {
            "example": "old_only", **qualified, "best_speedup": 1.5,
            "optimizations": [_verified_optimization(1.5, 10.0 / 1.5)],
        },
    ], **cohort)
    _write_results(new, "2026-01-02T00:00:00Z", "later", [
        {"example": "broke", **failed}, {"example": "fixed", **qualified},
    ], **cohort)
    _write_results(alternate, "2026-01-03T00:00:00Z", "latest", [{"example": "broke", **latest_result}], **cohort)

    data = load_benchmark_data(bench_roots=[tmp_path])

    assert data["summary"]["total_benchmarks"] == 3
    assert data["summary"]["successful"] == 3
    assert data["summary"]["failed"] == 0
    assert data["summary"]["qualified"] == 3
    assert data["summary"]["max_speedup"] == 8.0
    assert data["summary"]["avg_speedup"] == pytest.approx((8.0 + 2.0 + 1.5) / 3)
    assert len(data["diagnostics"]) == 3
    by_target = {row["name"]: row for row in data["benchmarks"]}
    assert set(by_target) == {"broke", "fixed", "old_only"}
    assert by_target["old_only"]["run_id"] == "earlier"
    assert "newer_diagnostic" not in by_target["fixed"]
    assert data["superseded_benchmarks"] == []
    assert by_target["broke"]["run_id"] == "earlier"
    assert by_target["broke"]["speedup"] == 8.0
    attempt = by_target["broke"]["newer_unattributed_attempt"]
    assert attempt["run_id"] == attempt_run_id
    assert attempt["status"] == attempt_status
    assert "hardware_key" not in attempt
    leaderboard = PerformanceAnalyzer(lambda: data).get_categorized_leaderboards()
    assert [entry["name"] for entry in leaderboard["leaderboards"]["speed"]["entries"]] == [
        "ch01:broke", "ch01:fixed", "ch01:old_only",
    ]

    output = generate_report(data, tmp_path / "current.html", format="html")
    ranking, diagnostics = output.read_text(encoding="utf-8").split("Run Diagnostics")
    assert "broke" in ranking and "8.00x" in ranking
    assert "old_only" in ranking
    assert f"Newer unattributed attempt {attempt_status} from {attempt_run_id}" in ranking
    assert latest_status in diagnostics


def test_modern_rows_require_status_and_variants(tmp_path: Path) -> None:
    path = tmp_path / "benchmark_test_results.json"
    _write_results(path, "2026-01-01T00:00:00Z", "modern", [
        {"example": "missing_variants", "status": "succeeded", "best_speedup": 99.0},
        {"example": "missing_status", "best_speedup": 2.0, "baseline_time_ms": 10.0,
         "optimizations": [_verified_optimization(2.0, 5.0)]},
    ])
    data = load_benchmark_data(data_file=path)

    assert data["benchmarks"] == []
    assert [row["error"] for row in data["diagnostics"]] == [
        "Current benchmark result is missing its optimization records",
        "Current benchmark result is missing its final status",
    ]


def test_scanned_malformed_rows_keep_valid_siblings_and_report_errors(tmp_path: Path) -> None:
    path = tmp_path / "benchmark_test_results.json"
    _write_results(path, "2026-01-01T00:00:00Z", None, [
        None,
        {"example": "legacy", "baseline_time_ms": 10.0, "best_speedup": 2.0, **comparison_summary(2.0, 5.0)},
        {"example": "broken", "best_speedup": "unknown"},
    ], hardware_key="b200", validity_profile="strict")
    with pytest.raises(ValueError, match="Invalid benchmark"):
        load_benchmark_data(data_file=path)

    data = load_benchmark_data(bench_roots=[tmp_path])

    assert [row["name"] for row in data["benchmarks"]] == ["legacy"]
    assert len(data["ingest_errors"]) == 2
    output = generate_report(data, tmp_path / "report.html", format="html")
    rendered = output.read_text(encoding="utf-8")
    assert "Input Errors" in rendered and "Invalid best_speedup" in rendered


def test_legacy_normalized_export_preserves_pairs_as_diagnostics(tmp_path: Path) -> None:
    data = {"benchmarks": [{
        "name": "old_export", "status": "succeeded", "speedup": 2.0, "baseline_time_ms": 10.0,
        "optimized_time_ms": 5.0,
        "optimizations": [{
            "time_ms": 5.0,
            "speedup": 2.0,
            "input_verification": {"passed": True},
            "verification": {"passed": True},
        }],
    }]}
    path = tmp_path / "old-export.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    output = generate_report(path, tmp_path / "report.html", format="html")

    ranking, diagnostics = output.read_text(encoding="utf-8").split("Run Diagnostics", 1)
    assert "old_export" not in ranking
    assert "old_export" in diagnostics
    assert BenchmarkData(
        name="incomplete", run_id="modern", speedup=2.0, baseline_time_ms=10.0
    ).qualified is False
    assert BenchmarkData(name="no_measurement").qualified is False


@pytest.mark.parametrize("has_success", [True, False])
def test_cli_triage_keeps_header_only_failure_in_unattributed_history(
    tmp_path: Path,
    has_success: bool,
) -> None:
    from typer.testing import CliRunner
    from core.benchmark.bench_commands import app

    path = tmp_path / "benchmark_test_results.json"
    rows = [{"example": "failed", "status": "failed_profiler", "best_speedup": 99.0}]
    if has_success:
        rows.append({
            "example": "qualified", "status": "succeeded", "baseline_time_ms": 10.0, "best_speedup": 2.0,
            "optimizations": [_verified_optimization(2.0, 5.0)],
        })
    _write_results(path, "2026-01-01T00:00:00Z", "triage", rows, hardware_key="b200", validity_profile="strict")

    result = CliRunner().invoke(app, ["triage", "--data-file", str(path), "--json"])

    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["summary"]["failed"] == 0
    assert payload["summary"]["passed"] == int(has_success)
    assert payload["summary"]["avg_speedup"] == (2.0 if has_success else 0)
    assert payload["summary"]["unattributed_history_count"] == 1
    assert [row["benchmark"] for row in payload["improvements"]] == (["ch01:qualified"] if has_success else [])
    assert payload["diagnostics"][0]["name"] == "failed"


def test_cli_triage_retains_an_unattributed_only_run(tmp_path: Path) -> None:
    from typer.testing import CliRunner
    from core.benchmark.bench_commands import app

    path = tmp_path / "benchmark_test_results.json"
    _write_results(path, "2026-01-01T00:00:00Z", "triage-unattributed", [{
        "example": "gemm", "status": "succeeded", "baseline_device": "cuda:0", "hardware_key": None,
        "baseline_time_ms": 10.0, "best_speedup": 2.0, "optimizations": [_verified_optimization(2.0, 5.0)],
    }], validity_profile="strict")

    result = CliRunner().invoke(app, ["triage", "--data-file", str(path), "--json"])

    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["summary"]["total"] == 0
    assert payload["summary"]["passed"] == 0
    assert payload["summary"]["unqualified"] == 0
    assert payload["summary"]["unattributed_history_count"] == 1
    assert payload["improvements"] == []
    assert payload["diagnostics"][0]["status"] == "unattributed"


def test_cli_triage_surfaces_discovered_ingest_errors_without_discarding_good_rows(tmp_path: Path, monkeypatch) -> None:
    import inspect
    from typer.testing import CliRunner
    from core.benchmark import bench_commands

    path = tmp_path / "benchmark_test_results.json"
    _write_results(path, "2026-01-01T00:00:00Z", None, [
        {"example": "legacy", "baseline_time_ms": 10.0, "best_speedup": 2.0, **comparison_summary(2.0, 5.0)},
        {"example": "broken", "best_speedup": "unknown"},
    ], hardware_key="b200", validity_profile="strict")
    monkeypatch.setattr(
        bench_commands, "load_benchmark_results",
        lambda data_file: load_benchmark_data(data_file, bench_roots=[tmp_path]),
    )

    runner_kwargs = (
        {"mix_stderr": False}
        if "mix_stderr" in inspect.signature(CliRunner.__init__).parameters
        else {}
    )
    result = CliRunner(**runner_kwargs).invoke(bench_commands.app, ["triage", "--json"])

    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["summary"]["passed"] == 1
    assert payload["improvements"][0]["baseline_ms"] == 10.0
    assert payload["ingest_errors"][0]["source_file"] == str(path)
    assert "Invalid best_speedup" in result.stderr
