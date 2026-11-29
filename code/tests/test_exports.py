import csv
import io
import json
from pathlib import Path

import pytest

from core.benchmark.expectations import COMPARISON_VERIFICATION_VERSION
from tests.comparison_fixtures import comparison_receipts, comparison_summary


def test_export_csv_html_pdf_minimal():
    from core.engine import get_engine

    engine = get_engine()
    csv_basic = engine.export.csv()
    assert isinstance(csv_basic, str) and len(csv_basic) > 0

    csv_detailed = engine.export.csv_detailed()
    assert isinstance(csv_detailed, str) and len(csv_detailed) > 0

    html = engine.export.html()
    assert isinstance(html, str) and "<html" in html.lower()

    # PDF may be bytes or empty fallback; accept both but ensure type is bytes/str
    pdf_bytes = engine.export.pdf()
    assert isinstance(pdf_bytes, (bytes, str))



def test_speedup_exports_require_a_verified_origin(tmp_path: Path, monkeypatch):
    import core.engine as engine_module
    from core.perf_core import PerfCore
    from core.report_export import generate_html_report

    source = tmp_path / "benchmark_test_results.json"
    source.write_text(json.dumps({
        "hardware_key": "b200",
        "validity_profile": "strict",
        "results": [{"chapter": "ch01", "benchmarks": [
            {"example": "legacy_cuda", "type": "cuda", "best_speedup": 1.5, "comparison_verified": True, "comparison_verification_version": COMPARISON_VERIFICATION_VERSION},
            {"example": "with_baseline", "baseline_time_ms": 10.0, "best_speedup": 2.0, **comparison_summary(2.0, 5.0)},
            {"example": "unverified", "best_speedup": 70.0},
        ]}],
    }), encoding="utf-8")
    core = PerfCore(data_file=source, bench_root=tmp_path)
    monkeypatch.setattr(engine_module, "_get_handler", lambda: core)

    engine = engine_module.get_engine()
    for exported in (engine.export.csv(), engine.export.csv_detailed()):
        rows = {row["Benchmark"]: row for row in csv.DictReader(io.StringIO(exported))}
        assert set(rows) == {"with_baseline"}
        assert rows["with_baseline"]["Baseline Time (ms)"] == "10.0000"
        assert rows["with_baseline"]["Optimized Time (ms)"] == "5.0000"

    html = generate_html_report(
        core.load_benchmark_data(), {"gpu": {"name": "NVIDIA H100"}, "architecture": "Hopper"}, {}, {}, {}, {},
    )
    assert "<title>GPU Performance Report</title>" in html
    assert "| Generated" not in html and "Report host NVIDIA H100 · Hopper" in html
    assert "legacy_cuda</td><td>n/a</td><td>n/a</td>" not in html
    assert "with_baseline</td><td>10.00 ms</td><td>5.00 ms</td>" in html


def test_compile_analysis_requires_verified_speedup_and_independent_compile_time(tmp_path: Path):
    from core.perf_core import PerfCore

    source = tmp_path / "benchmark_test_results.json"
    source.write_text(json.dumps({
        "hardware_key": "b200",
        "validity_profile": "strict",
        "results": [{"chapter": "ch01", "benchmarks": [
            {"example": "model_compile", "best_speedup": 1.5, "baseline_time_ms": 3.0, **comparison_summary(1.5, 2.0)},
        ]}],
    }), encoding="utf-8")
    core = PerfCore(data_file=source, bench_root=tmp_path)

    analysis = core.get_compile_analysis()

    assert analysis["speedup"] == 1.5
    assert analysis["compile_time_ms"] is None
    assert analysis["has_real_data"]
    assert analysis["compile_benchmarks"][0]["baseline_time_ms"] == 3.0

    (tmp_path / "compile_report.json").write_text('{"compile_time_ms": 42.0}', encoding="utf-8")
    assert core.get_compile_analysis()["compile_time_ms"] == 42.0


@pytest.fixture
def benchmark_export_root(tmp_path: Path) -> Path:
    for run_id, date, outcome in (("earlier", "2026-04-01", "succeeded"), ("later", "2026-04-02", "failed_verification")):
        target = tmp_path / "artifacts" / run_id / "benchmark_test_results.json"
        target.parent.mkdir(parents=True)
        speedup = 2.0 if outcome == "succeeded" else 99.0
        rows = [{
            "example": "superseded_case",
            "status": outcome,
            "baseline_time_ms": 20.0,
            "best_speedup": speedup,
            "optimizations": [{
                "status": outcome,
                "speedup": speedup,
                "time_ms": 20.0 / speedup,
                **(comparison_receipts() if outcome == "succeeded" else {}),
            }],
        }]
        if outcome != "succeeded":
            rows[0].update(hardware_key="b200", validity_profile="strict")
        if outcome == "succeeded":
            rows.append({
                "example": "current_case",
                "status": "succeeded",
                "baseline_time_ms": 12.0,
                "best_speedup": 1.2,
                "optimizations": [{
                    "status": "succeeded", "speedup": 1.2, "time_ms": 10.0, **comparison_receipts(),
                }],
            })
        target.write_text(json.dumps({
            "run_id": run_id,
            "timestamp": date,
            "hardware_key": "b200",
            "validity_profile": "strict",
            "results": [{"chapter": "ch01", "benchmarks": rows}],
        }), encoding="utf-8")
    return tmp_path


def _assert_current_and_historical_html(html: str) -> None:
    top, history = html.split("<h2>Historical Measurements</h2>", maxsplit=1)
    assert "<div class='stat'>1</div><div class='label'>Current Benchmarks</div>" in top
    assert "Top Benchmarks" in top
    assert "current_case</td><td>12.00 ms</td><td>10.00 ms</td>" in top
    assert "superseded_case" not in top
    assert "2.00x" not in top
    assert "superseded_case" in history
    assert "2.00x" in history
    assert "Newer result: failed_verification (later, 2026-04-02)" in history
    assert "99.00x" not in html


@pytest.mark.parametrize("legacy_layout", [False, True])
def test_csv_and_html_exports_label_a_later_rejection(benchmark_export_root: Path, legacy_layout: bool) -> None:
    from core.analysis.performance_analyzer import load_benchmark_data
    from core.profile_artifacts import export_benchmarks_csv, export_detailed_csv
    from core.report_export import generate_html_report

    data = load_benchmark_data(bench_roots=[benchmark_export_root])
    if legacy_layout:
        data["benchmarks"].extend(data.pop("superseded_benchmarks"))
    for export in (export_benchmarks_csv, export_detailed_csv):
        current, historical = csv.DictReader(io.StringIO(export(data)))
        assert current["Benchmark"] == "current_case"
        assert current["Speedup"] == "1.20"
        assert current["Evidence Scope"] == "current"
        assert current["Newer Result"] == ""
        assert historical["Benchmark"] == "superseded_case"
        assert historical["Speedup"] == "2.00"
        assert historical["Evidence Scope"] == "historical"
        assert historical["Hardware Key"] == "b200"
        assert historical["Validity Profile"] == "strict"
        assert historical["Newer Result"] == "failed_verification (later, 2026-04-02)"
    assert "Earlier qualified result" in export_benchmarks_csv(data)
    _assert_current_and_historical_html(generate_html_report(data, {}, {}, {}, {}, {}))


def test_engine_exports_retained_measurements_as_html(benchmark_export_root: Path, monkeypatch) -> None:
    import core.engine as engine_module
    from core.perf_core import PerfCore

    trace = benchmark_export_root / "artifacts" / "runs" / "trace_run" / "profiles" / "trace.json"
    trace.parent.mkdir(parents=True)
    trace.write_text(json.dumps({"traceEvents": [
        {"ph": "X", "cat": "kernel", "name": "fixture_kernel", "ts": 0, "dur": 100},
    ]}), encoding="utf-8")
    core = PerfCore(bench_root=benchmark_export_root)
    monkeypatch.setattr(engine_module, "_get_handler", lambda: core)

    html = engine_module.get_engine().export.html()

    _assert_current_and_historical_html(html)
    assert "Detected Bottlenecks" in html and "fixture_kernel" in html
    assert "Hardware:" not in html
    assert "Cost Savings/M ops" not in html


@pytest.mark.parametrize("format_name", ["csv", "markdown", "json"])
def test_bench_export_preserves_evidence_scope(benchmark_export_root: Path, format_name: str, monkeypatch) -> None:
    from typer.testing import CliRunner

    from core.analysis import performance_analyzer
    from core.benchmark.bench_commands import app

    monkeypatch.setattr(performance_analyzer, "get_bench_roots", lambda **_kwargs: [benchmark_export_root])
    output = benchmark_export_root / f"export.{format_name}"
    result = CliRunner().invoke(app, ["export", "--format", format_name, "--output", str(output)])

    assert result.exit_code == 0, result.output
    content = output.read_text(encoding="utf-8")
    if format_name == "csv":
        current, historical = csv.DictReader(io.StringIO(content))
        assert current["benchmark"] == "ch01:current_case"
        assert current["evidence_scope"] == "current"
        assert historical["benchmark"] == "ch01:superseded_case"
        assert historical["speedup"] == "2.00"
        assert historical["evidence_scope"] == "historical"
        assert historical["hardware_key"] == "b200"
        assert historical["validity_profile"] == "strict"
        assert "failed_verification (later" in historical["newer_result"]
    elif format_name == "markdown":
        assert "| ch01:current_case | 1.20x | 12.000 | python |  | current | b200 | strict |" in content
        assert (
            "| ch01:superseded_case | 2.00x | 20.000 | python | "
            "failed_verification (later, 2026-04-02) | historical | b200 | strict |"
        ) in content
    else:
        data = json.loads(content)
        (current,) = data["benchmarks"]
        (historical,) = data["superseded_benchmarks"]
        assert current["name"] == "current_case"
        assert historical["name"] == "superseded_case"
        assert historical["newer_diagnostic"]["status"] == "failed_verification"
