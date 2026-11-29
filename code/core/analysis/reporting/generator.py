"""
Report Generator - Create PDF and HTML reports from benchmark data.

Supports multiple output formats and customizable templates.
"""

import base64
import io
import subprocess
import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from core.analysis.performance_analyzer import (
    has_success_status,
    is_finite_measurement,
    is_qualified_benchmark,
    load_benchmark_data,
    measured_optimizations,
    read_benchmark_json,
)
from core.benchmark.expectations import has_verified_comparison_summary
from core.benchmark.target_overrides import normalize_target_label
from core.profile_artifacts import hardware_attribution_label

# Try to import PDF libraries
try:
    from weasyprint import HTML, CSS
    WEASYPRINT_AVAILABLE = True
except ImportError:
    WEASYPRINT_AVAILABLE = False

try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter, A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
    from reportlab.graphics.shapes import Drawing
    from reportlab.graphics.charts.barcharts import VerticalBarChart
    from reportlab.graphics.charts.piecharts import Pie
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False


@dataclass
class ReportConfig:
    """Configuration for report generation."""
    title: str = "GPU Performance Report"
    subtitle: str = "Benchmark Analysis and Optimization Results"
    author: str = "AI Performance Engineering"
    logo_path: Optional[str] = None
    
    # Styling
    primary_color: str = "#00f5d4"
    secondary_color: str = "#9d4edd"
    accent_color: str = "#f72585"
    background_color: str = "#0f172a"
    text_color: str = "#ffffff"
    
    # Content options
    include_summary: bool = True
    include_charts: bool = True
    include_details: bool = True
    include_recommendations: bool = True
    include_code_snippets: bool = False
    
    # Page settings
    page_size: str = "A4"  # "A4" or "letter"
    orientation: str = "portrait"


@dataclass
class BenchmarkData:
    """Benchmark data for report generation."""
    name: str
    chapter: str = ""
    baseline_time_ms: Optional[float] = None
    optimized_time_ms: Optional[float] = None
    speedup: Optional[float] = None
    techniques: List[str] = field(default_factory=list)
    memory_baseline_mb: float = 0
    memory_optimized_mb: float = 0
    status: str = "success"
    notes: str = ""
    source_file: str = ""
    run_id: str = ""
    pair_role: str = ""
    chapter_alignment: str = ""
    chapter_native_exemplar: Optional[bool] = None
    optimizations: Optional[List[dict]] = None
    comparison_verified: bool = False
    comparison_verification_version: Optional[int] = None
    comparison_origin: Optional[dict] = None
    hardware_key: str = ""
    validity_profile: str = ""
    evidence_scope: str = ""

    @property
    def cohort_label(self) -> str:
        return f"{self.hardware_key or 'Unrecorded'} / {self.validity_profile or 'Unrecorded'}"

    @property
    def unattributed(self) -> bool:
        return self.status == "unattributed" or self.evidence_scope == "unattributed_history"

    @property
    def qualified(self) -> bool:
        if self.unattributed:
            return False
        row = {
            "name": self.name,
            "status": self.status,
            "speedup": self.speedup,
            "baseline_time_ms": self.baseline_time_ms,
            "comparison_verified": self.comparison_verified,
            "comparison_verification_version": self.comparison_verification_version,
            "comparison_origin": self.comparison_origin,
        }
        if self.run_id:
            row["run_id"] = self.run_id
        if self.optimizations is not None:
            row["optimizations"] = self.optimizations
        return is_qualified_benchmark(row)


def _speedup_label(speedup: Optional[float], precision: int = 2) -> str:
    return f"{speedup:.{precision}f}x" if speedup is not None else "n/a"


def _time_label(time_ms: Optional[float]) -> str:
    return f"{time_ms:.2f}" if time_ms is not None else "n/a"


def _report_summary(benchmarks: List[BenchmarkData]) -> tuple:
    qualified = sorted((b for b in benchmarks if b.qualified), key=lambda b: b.speedup, reverse=True)
    diagnostics = [b for b in benchmarks if not b.qualified]
    average = sum(b.speedup for b in qualified) / len(qualified) if qualified else None
    best = qualified[0].speedup if qualified else None
    successful = sum(b.speedup > 1.0 for b in qualified)
    return qualified, diagnostics, average, best, successful


def _qualified_cohort_summary(qualified: List[BenchmarkData]) -> list[tuple[str, int, float, float]]:
    cohorts: dict[str, list[float]] = {}
    for benchmark in qualified:
        if benchmark.hardware_key and benchmark.validity_profile and benchmark.speedup is not None:
            cohorts.setdefault(benchmark.cohort_label, []).append(benchmark.speedup)
    return [
        (label, len(speedups), sum(speedups) / len(speedups), max(speedups))
        for label, speedups in sorted(cohorts.items())
    ]


def _report_run_state(data: object) -> tuple[list[dict], list[dict], int]:
    if not isinstance(data, dict):
        return [], [], 0
    incomplete_runs = data.get("incomplete_runs", [])
    incomplete_history = data.get("incomplete_run_history")
    hardware_unknown_failures = data.get("unattributed_failures", [])
    summary = data.get("summary", {})
    if not isinstance(incomplete_runs, list) or any(
        not isinstance(item, dict) for item in incomplete_runs
    ):
        raise ValueError("Expected incomplete run records in report input 'incomplete_runs'")
    if incomplete_history is not None:
        if not isinstance(incomplete_history, list) or any(
            not isinstance(item, dict) for item in incomplete_history
        ):
            raise ValueError(
                "Expected incomplete run history records in report input "
                "'incomplete_run_history'"
            )
        if incomplete_history or not incomplete_runs:
            incomplete_runs = [
                item for item in incomplete_history if item.get("recency") == "current"
            ]
    if not isinstance(hardware_unknown_failures, list) or any(
        not isinstance(item, dict) for item in hardware_unknown_failures
    ):
        raise ValueError(
            "Expected failure records in report input 'unattributed_failures'"
        )
    history_count = (
        summary.get("unattributed_history_count", 0) if isinstance(summary, dict) else 0
    )
    if type(history_count) is not int or history_count < 0:
        raise ValueError("Expected a non-negative unattributed history count in report input")
    return incomplete_runs, hardware_unknown_failures, history_count


def _incomplete_run_scope_labels(run: dict) -> list[str]:
    remaining = run.get("remaining_targets")
    if isinstance(remaining, list) and all(isinstance(label, str) for label in remaining):
        return list(dict.fromkeys(remaining))
    receipt_key = "suite_timeout" if run.get("status") == "timed_out" else "suite_interruption"
    receipt = run.get(receipt_key)
    if not isinstance(receipt, dict):
        return []
    labels = []
    interrupted = receipt.get("interrupted")
    if isinstance(interrupted, dict) and isinstance(interrupted.get("chapter"), str):
        example = interrupted.get("example")
        if isinstance(example, str) and example:
            labels.append(f"{normalize_target_label(interrupted['chapter'])}:{example}")
        elif interrupted.get("scope") == "chapter":
            labels.append(f"{normalize_target_label(interrupted['chapter'])}:*")
    not_run = receipt.get("not_run", [])
    if isinstance(not_run, list):
        for group in not_run:
            if not isinstance(group, dict) or not isinstance(group.get("chapter"), str):
                continue
            examples = group.get("examples")
            chapter = normalize_target_label(group["chapter"])
            if group.get("scope") == "chapter" or examples is None or examples == []:
                label = f"{chapter}:*"
                if label not in labels:
                    labels.append(label)
                continue
            if isinstance(examples, list):
                for example in examples:
                    if isinstance(example, str) and example:
                        label = f"{chapter}:{example}"
                        if label not in labels:
                            labels.append(label)
    return labels


def _incomplete_run_policy_label(run: dict) -> str:
    labels = {
        "matching_recorded_cohort_outcome": "Matching recorded cohort outcome",
        "manual_review_missing_scope": "Manual review, scope unavailable",
        "manual_review_missing_cohort": "Manual review, cohort unavailable",
        "manual_review_missing_scope_and_cohort": (
            "Manual review, scope and cohort unavailable"
        ),
    }
    policy = run.get("retirement_policy")
    return labels.get(str(policy), "Policy not recorded")


def _hardware_unknown_policy_label(failure: dict) -> str:
    labels = {
        "matching_attributed_outcome": "Matching attributed outcome",
        "matching_recorded_workload": (
            "Matching attributed outcome with the same recorded workload"
        ),
        "requires_recorded_workload": (
            "Manual review, requested workload unavailable"
        ),
    }
    return labels.get(str(failure.get("retirement_policy")), "Policy not recorded")


def _has_recorded_incomplete_cohort(run: dict) -> bool:
    return all(
        run.get(field) is not None
        for field in ("validity_profile", "hardware_inventory", "execution_filters")
    )


def _incomplete_run_cohort_label(run: dict) -> str:
    parts = []
    missing = []
    profile = run.get("validity_profile")
    if profile is not None:
        parts.append(f"profile {profile}")
    else:
        missing.append("profile")

    inventory = run.get("hardware_inventory")
    if isinstance(inventory, dict):
        count = inventory.get("visible_cuda_device_count")
        models = inventory.get("visible_cuda_models")
        if isinstance(count, int) and isinstance(models, list):
            model_label = ", ".join(str(model or "model unavailable") for model in models)
            parts.append(f"inventory {count} visible CUDA device(s): {model_label or 'none'}")
        else:
            missing.append("inventory")
    else:
        missing.append("inventory")

    filters = run.get("execution_filters")
    if isinstance(filters, dict):
        if filters.get("only_cuda") is True:
            filter_label = "CUDA only"
        elif filters.get("only_python") is True:
            filter_label = "Python only"
        else:
            filter_label = "Python and CUDA"
        parts.append(f"filters {filter_label}")
    else:
        missing.append("filters")
    if not parts:
        return "not recorded"
    if missing:
        parts.append(f"not recorded: {', '.join(missing)}")
    return " | ".join(parts)


def _incomplete_run_pdf_lines(incomplete_runs: list[dict]) -> list[str]:
    lines = []
    for run in incomplete_runs:
        source = str(run.get("run_id") or run.get("source_file") or "unknown source")
        status = str(run.get("status") or "unknown").replace("_", " ")
        timestamp = str(run.get("source_timestamp") or "unknown time")
        scopes = ", ".join(_incomplete_run_scope_labels(run)) or "scope unavailable"
        policy = _incomplete_run_policy_label(run)
        cohort = _incomplete_run_cohort_label(run)
        lines.append(f"{source} | {status} | {timestamp} | {scopes} | {policy} | {cohort}")
    return lines


def _hardware_unknown_failure_pdf_lines(failures: list[dict]) -> list[str]:
    lines = []
    for failure in failures:
        benchmark = str(
            failure.get("benchmark")
            or f"{failure.get('chapter', '')}:{failure.get('name', '')}"
        ).strip(":")
        source = str(failure.get("run_id") or failure.get("source_file") or "unknown source")
        status = str(failure.get("status") or "unknown").replace("_", " ")
        requested = failure.get("requested_world_size")
        if requested is None:
            requested = failure.get("requested_local_world_size")
        requested_label = str(requested) if requested is not None else "not recorded"
        policy = _hardware_unknown_policy_label(failure)
        error = str(failure.get("error") or "No error recorded")
        lines.append(
            f"{benchmark} | {status} | {requested_label} | {source} | {policy} | {error}"
        )
    return lines


class ReportGenerator:
    """
    Generate PDF and HTML reports from benchmark data.
    
    Usage:
        generator = ReportGenerator(config=ReportConfig(title="My Report"))
        
        # From benchmark data
        generator.generate_pdf(benchmarks, "report.pdf")
        
    """
    
    def __init__(self, config: Optional[ReportConfig] = None):
        self.config = config or ReportConfig()
        self._check_dependencies()
    
    def _check_dependencies(self):
        """Check available PDF libraries."""
        self.pdf_method = None
        
        if WEASYPRINT_AVAILABLE:
            self.pdf_method = "weasyprint"
        elif REPORTLAB_AVAILABLE:
            self.pdf_method = "reportlab"
        else:
            # Check for wkhtmltopdf
            try:
                subprocess.run(["wkhtmltopdf", "--version"], capture_output=True)
                self.pdf_method = "wkhtmltopdf"
            except FileNotFoundError:
                pass
    
    def generate_pdf(
        self,
        data: Union[Dict[str, Any], List[BenchmarkData]],
        output_path: Union[str, Path],
        template: str = "default",
    ) -> Path:
        """
        Generate a PDF report.
        
        Args:
            data: Benchmark data (dict or list of BenchmarkData)
            output_path: Output PDF path
            template: Template name ("default", "minimal", "detailed")
            
        Returns:
            Path to generated PDF
        """
        output_path = Path(output_path)
        
        # Normalize data
        if isinstance(data, dict):
            benchmarks = self._parse_dict_data(data)
        else:
            benchmarks = data
        
        # Generate HTML first
        ingest_errors = data.get("ingest_errors", []) if isinstance(data, dict) else []
        incomplete_runs, hardware_unknown_failures, unattributed_history_count = (
            _report_run_state(data)
        )
        html_content = self._generate_html(
            benchmarks,
            template,
            ingest_errors=ingest_errors,
            incomplete_runs=incomplete_runs,
            hardware_unknown_failures=hardware_unknown_failures,
            unattributed_history_count=unattributed_history_count,
        )
        
        # Convert to PDF
        if self.pdf_method == "weasyprint":
            self._generate_pdf_weasyprint(html_content, output_path)
        elif self.pdf_method == "reportlab":
            self._generate_pdf_reportlab(
                benchmarks,
                output_path,
                ingest_errors=ingest_errors,
                incomplete_runs=incomplete_runs,
                hardware_unknown_failures=hardware_unknown_failures,
                unattributed_history_count=unattributed_history_count,
            )
        elif self.pdf_method == "wkhtmltopdf":
            self._generate_pdf_wkhtmltopdf(html_content, output_path)
        else:
            # Fallback: save as HTML
            html_path = output_path.with_suffix(".html")
            html_path.write_text(html_content)
            print(f"⚠️ No PDF library available. Saved as HTML: {html_path}")
            print("Install weasyprint: pip install weasyprint")
            return html_path
        
        return output_path
    
    def generate_html(
        self,
        data: Union[Dict[str, Any], List[BenchmarkData]],
        output_path: Union[str, Path],
        template: str = "default",
    ) -> Path:
        """Generate an HTML report."""
        output_path = Path(output_path)
        
        if isinstance(data, dict):
            benchmarks = self._parse_dict_data(data)
        else:
            benchmarks = data
        
        ingest_errors = data.get("ingest_errors", []) if isinstance(data, dict) else []
        incomplete_runs, hardware_unknown_failures, unattributed_history_count = (
            _report_run_state(data)
        )
        html_content = self._generate_html(
            benchmarks,
            template,
            ingest_errors=ingest_errors,
            incomplete_runs=incomplete_runs,
            hardware_unknown_failures=hardware_unknown_failures,
            unattributed_history_count=unattributed_history_count,
        )
        output_path.write_text(html_content)
        
        return output_path
    
    def _parse_dict_data(self, data: Dict[str, Any]) -> List[BenchmarkData]:
        """Parse dictionary data into BenchmarkData objects."""
        benchmarks = []
        rows = data.get("benchmarks")
        diagnostics = data.get("diagnostics", [])
        superseded = data.get("superseded_benchmarks", [])
        ingest_errors = data.get("ingest_errors", [])
        if not isinstance(ingest_errors, list) or any(
            not isinstance(item, dict) or not isinstance(item.get("error"), str) for item in ingest_errors
        ):
            raise ValueError("Expected error records in report input 'ingest_errors'")
        if not all(isinstance(group, list) for group in (rows, diagnostics, superseded)):
            raise ValueError("Expected lists for benchmarks, diagnostics, and superseded measurements")

        for index, item in enumerate(rows + diagnostics + superseded):
            if not isinstance(item, dict) or not isinstance(item.get("name"), str):
                raise ValueError(f"Invalid benchmark at report row {index}")
            for key in ("baseline_time_ms", "optimized_time_ms", "speedup"):
                value = item.get(key)
                if value is not None and not is_finite_measurement(value):
                    raise ValueError(f"Invalid {key} for report row {item['name']}")
            status = item.get("status", "success")
            chapter = item.get("chapter", "")
            techniques = item.get("techniques", [])
            if not isinstance(status, str) or not isinstance(chapter, str):
                raise ValueError(f"Invalid status or chapter for report row {item['name']}")
            if not isinstance(techniques, list) or any(not isinstance(technique, str) for technique in techniques):
                raise ValueError(f"Expected techniques list for report row {item['name']}")
            newer_diagnostic = item.get("newer_diagnostic")
            newer_unattributed = item.get("newer_unattributed_attempt")
            newer = newer_diagnostic or newer_unattributed
            if index >= len(rows) + len(diagnostics) or newer_diagnostic:
                status = "superseded"
            elif has_success_status(status) and (
                index >= len(rows) or not is_qualified_benchmark(item)
            ):
                status = "unqualified"
            optimized_time = item.get("optimized_time_ms")
            if "optimizations" in item:
                measured = measured_optimizations(item)
                best = max(measured, key=lambda opt: opt["speedup"], default=None)
                optimized_time = best["time_ms"] if best is not None and has_success_status(status) else None
            notes = [
                text for text in (item.get("story_note") or item.get("notes"), item.get("error")) if text
            ]
            if label := hardware_attribution_label(item):
                notes.append(f"{label}.")
            if item.get("measurement_source") == "legacy_speedup_only":
                notes.append("Historical speedup. Optimized timing unavailable.")
            if isinstance(newer, dict) and newer.get("status"):
                source = newer.get("run_id") or newer.get("source_file") or "unknown source"
                timestamp = newer.get("source_timestamp") or "unknown time"
                qualifier = "unattributed attempt" if newer is newer_unattributed else "result"
                notes.append(f"Newer {qualifier} {newer['status']} from {source} at {timestamp}.")
                if newer is newer_unattributed:
                    notes.append("Newer attempt hardware: unknown.")
                if newer is newer_unattributed and newer.get("error"):
                    notes.append(f"Newer attempt error: {newer['error']}.")
                if newer is newer_unattributed and newer.get("hardware_attribution_error"):
                    notes.append(f"Attribution error: {newer['hardware_attribution_error']}.")
                if newer is newer_unattributed:
                    requested_size = newer.get("requested_world_size")
                    requested_label = "Requested world size"
                    if requested_size is None:
                        requested_size = newer.get("requested_local_world_size")
                        requested_label = "Requested local world size"
                    if requested_size is not None:
                        notes.append(f"{requested_label}: {requested_size}.")
                if label := hardware_attribution_label(newer):
                    notes.append(f"{label}.")
            benchmarks.append(BenchmarkData(
                name=item["name"],
                chapter=chapter,
                baseline_time_ms=item.get("baseline_time_ms"),
                optimized_time_ms=optimized_time,
                speedup=item.get("speedup"),
                techniques=techniques,
                memory_baseline_mb=item.get("baseline_memory_mb", 0),
                memory_optimized_mb=item.get("optimized_memory_mb", 0),
                status=status,
                notes=" ".join(str(note) for note in notes),
                source_file=str(item.get("source_file") or ""),
                run_id=str(item.get("run_id") or ""),
                pair_role=item.get("pair_role", ""),
                chapter_alignment=item.get("chapter_alignment", ""),
                chapter_native_exemplar=item.get("chapter_native_exemplar"),
                optimizations=item.get("optimizations"),
                comparison_verified=has_verified_comparison_summary(item),
                comparison_verification_version=item.get("comparison_verification_version"),
                comparison_origin=item.get("comparison_origin"),
                hardware_key=str(item.get("hardware_key") or ""),
                validity_profile=str(item.get("validity_profile") or ""),
                evidence_scope=str(item.get("evidence_scope") or ""),
            ))

        return benchmarks
    
    def _generate_html(
        self,
        benchmarks: List[BenchmarkData],
        template: str,
        *,
        ingest_errors: Optional[List[dict]] = None,
        incomplete_runs: Optional[List[dict]] = None,
        hardware_unknown_failures: Optional[List[dict]] = None,
        unattributed_history_count: int = 0,
    ) -> str:
        """Generate HTML content for the report."""
        
        incomplete_runs = incomplete_runs or []
        hardware_unknown_failures = hardware_unknown_failures or []
        total = sum(b.status != "superseded" and not b.unattributed for b in benchmarks)
        unattributed_count = unattributed_history_count or sum(b.unattributed for b in benchmarks)
        qualified, diagnostics, avg_speedup, best_speedup, successful = _report_summary(benchmarks)
        cohorts = _qualified_cohort_summary(qualified)

        chapters: Dict[tuple[str, str], List[BenchmarkData]] = {}
        for b in qualified:
            chapters.setdefault((b.chapter or "Other", b.cohort_label), []).append(b)

        benchmark_rows = ""
        for b in qualified[:50]:
            status_color = "#22c55e" if b.speedup > 1.1 else "#f59e0b" if b.speedup > 1.0 else "#ef4444"
            techniques_str = ", ".join(b.techniques[:3]) if b.techniques else "-"
            note_html = ""
            if b.notes:
                note_html = (
                    f'<div style="margin-top: 6px; font-size: 11px; color: #94a3b8;">{escape(b.notes)}</div>'
                )
            benchmark_rows += f"""
            <tr>
                <td style="padding: 12px; border-bottom: 1px solid #334155;">{escape(b.name)}{note_html}</td>
                <td style="padding: 12px; border-bottom: 1px solid #334155;">{escape(b.chapter)}</td>
                <td style="padding: 12px; border-bottom: 1px solid #334155; text-align: right;">{_time_label(b.baseline_time_ms)}</td>
                <td style="padding: 12px; border-bottom: 1px solid #334155; text-align: right;">{_time_label(b.optimized_time_ms)}</td>
                <td style="padding: 12px; border-bottom: 1px solid #334155; text-align: right; color: {status_color}; font-weight: bold;">{_speedup_label(b.speedup)}</td>
                <td style="padding: 12px; border-bottom: 1px solid #334155; font-size: 12px;">{escape(techniques_str)}</td>
                <td style="padding: 12px; border-bottom: 1px solid #334155;">{escape(b.cohort_label)}</td>
            </tr>
            """

        chapter_summary = ""
        for (ch, cohort), ch_benchmarks in sorted(chapters.items()):
            ch_avg = sum(b.speedup for b in ch_benchmarks) / len(ch_benchmarks)
            ch_best = max(b.speedup for b in ch_benchmarks)
            chapter_summary += f"""
            <div style="background: rgba(255,255,255,0.05); padding: 15px; border-radius: 8px; margin-bottom: 10px;">
                <div style="font-weight: 600; margin-bottom: 5px;">{escape(ch)} · {escape(cohort)}</div>
                <div style="display: flex; gap: 20px; font-size: 14px; color: #94a3b8;">
                    <span>{len(ch_benchmarks)} benchmarks</span>
                    <span>Avg: {ch_avg:.2f}x</span>
                    <span>Best: {ch_best:.2f}x</span>
                </div>
            </div>
            """

        top_performers = ""
        for b in qualified[:5]:
            top_performers += f"""
            <div style="display: flex; justify-content: space-between; padding: 10px 0; border-bottom: 1px solid #334155;">
                <span>{escape(b.name)} · {escape(b.cohort_label)}</span>
                <span style="color: #22c55e; font-weight: bold;">{_speedup_label(b.speedup)}</span>
            </div>
            """

        diagnostics_section = ""
        if diagnostics:
            diagnostic_rows = []
            for b in diagnostics:
                details = " · ".join(part for part in (b.notes, b.run_id, b.source_file) if part)
                diagnostic_rows.append(
                    f"<tr><td>{escape(b.chapter)}:{escape(b.name)}</td>"
                    f"<td>{escape(b.status)}</td><td>{_speedup_label(b.speedup)}</td>"
                    f"<td>{escape(details)}</td><td>{escape(b.cohort_label)}</td></tr>"
                )
            diagnostics_section = f"""
            <div class="section">
                <h2 class="section-title">Run Diagnostics</h2>
                <table>
                    <thead><tr><th>Benchmark</th><th>Status</th><th>Recorded Speedup</th><th>Details</th>
                    <th>Hardware Key / Validity Profile</th></tr></thead>
                    <tbody>{"".join(diagnostic_rows)}</tbody>
                </table>
            </div>
            """

        if ingest_errors:
            messages = "".join(f"<li>{escape(item['error'])}</li>" for item in ingest_errors)
            diagnostics_section += (
                f'<div class="section"><h2 class="section-title">Input Errors</h2><ul>{messages}</ul></div>'
            )

        incomplete_section = ""
        if incomplete_runs:
            def incomplete_table(title: str, runs: list[dict]) -> str:
                if not runs:
                    return ""
                rows = []
                for run in runs:
                    source = str(run.get("run_id") or run.get("source_file") or "unknown source")
                    status = str(run.get("status") or "unknown").replace("_", " ")
                    timestamp = str(run.get("source_timestamp") or "unknown time")
                    scopes = ", ".join(_incomplete_run_scope_labels(run)) or "scope unavailable"
                    receipt_key = (
                        "suite_timeout"
                        if run.get("status") == "timed_out"
                        else "suite_interruption"
                    )
                    receipt = run.get(receipt_key)
                    error = receipt.get("error") if isinstance(receipt, dict) else None
                    rows.append(
                        f"<tr><td>{escape(source)}</td><td>{escape(status)}</td>"
                        f"<td>{escape(timestamp)}</td><td>{escape(scopes)}</td>"
                        f"<td>{escape(_incomplete_run_policy_label(run))}</td>"
                        f"<td>{escape(_incomplete_run_cohort_label(run))}</td>"
                        f"<td>{escape(str(error or ''))}</td></tr>"
                    )
                return f"""
                <div class="section">
                    <h2 class="section-title">{escape(title)}</h2>
                    <table>
                        <thead><tr><th>Run</th><th>Status</th><th>Timestamp</th><th>Incomplete Scope</th>
                        <th>Retirement Policy</th><th>Recorded Cohort</th><th>Reason</th></tr></thead>
                        <tbody>{"".join(rows)}</tbody>
                    </table>
                </div>
                """

            recorded_runs = [run for run in incomplete_runs if _has_recorded_incomplete_cohort(run)]
            unrecorded_runs = [
                run for run in incomplete_runs if not _has_recorded_incomplete_cohort(run)
            ]
            incomplete_section = incomplete_table("Incomplete Runs", recorded_runs)
            incomplete_section += incomplete_table(
                "Incomplete Runs Without Recorded Cohort",
                unrecorded_runs,
            )

        hardware_unknown_section = ""
        if hardware_unknown_failures:
            rows = []
            for failure in hardware_unknown_failures:
                benchmark = str(
                    failure.get("benchmark")
                    or f"{failure.get('chapter', '')}:{failure.get('name', '')}"
                ).strip(":")
                source = str(
                    failure.get("run_id") or failure.get("source_file") or "unknown source"
                )
                status = str(failure.get("status") or "unknown").replace("_", " ")
                error = str(failure.get("error") or "No error recorded")
                requested = failure.get("requested_world_size")
                if requested is None:
                    requested = failure.get("requested_local_world_size")
                requested_label = str(requested) if requested is not None else "not recorded"
                rows.append(
                    f"<tr><td>{escape(benchmark)}</td><td>{escape(status)}</td>"
                    f"<td>{escape(requested_label)}</td>"
                    f"<td>{escape(_hardware_unknown_policy_label(failure))}</td>"
                    f"<td>{escape(source)}</td>"
                    f"<td>{escape(error)}</td></tr>"
                )
            hardware_unknown_section = f"""
            <div class="section">
                <h2 class="section-title">Current Hardware-Unknown Failures</h2>
                <table>
                    <thead><tr><th>Benchmark</th><th>Status</th><th>Requested Size</th>
                    <th>Retirement Policy</th><th>Source</th><th>Error</th></tr></thead>
                    <tbody>{"".join(rows)}</tbody>
                </table>
            </div>
            """

        cohort_summary = ""
        if cohorts:
            cohort_rows = "".join(
                f"<tr><td>{escape(cohort)}</td><td>{count}</td><td>{average:.2f}x</td><td>{best:.2f}x</td></tr>"
                for cohort, count, average, best in cohorts
            )
            cohort_summary = (
                '<div class="section"><h2 class="section-title">Results by Cohort</h2><table>'
                '<thead><tr><th>Hardware Key / Validity Profile</th><th>Qualified</th>'
                f'<th>Average Speedup</th><th>Best Speedup</th></tr></thead><tbody>{cohort_rows}</tbody></table></div>'
            )

        # Generate full HTML
        html = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>{self.config.title}</title>
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
        
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        
        body {{
            font-family: 'Inter', -apple-system, sans-serif;
            background: {self.config.background_color};
            color: {self.config.text_color};
            line-height: 1.6;
            padding: 40px;
        }}
        
        .container {{
            max-width: 1000px;
            margin: 0 auto;
        }}
        
        .header {{
            text-align: center;
            margin-bottom: 40px;
            padding-bottom: 30px;
            border-bottom: 2px solid {self.config.primary_color};
        }}
        
        .header h1 {{
            font-size: 32px;
            font-weight: 700;
            margin-bottom: 10px;
            background: linear-gradient(135deg, {self.config.primary_color}, {self.config.secondary_color});
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
        }}
        
        .header .subtitle {{
            font-size: 16px;
            color: #94a3b8;
        }}
        
        .header .date {{
            font-size: 14px;
            color: #64748b;
            margin-top: 10px;
        }}
        
        .summary-grid {{
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 20px;
            margin-bottom: 40px;
        }}
        
        .summary-card {{
            background: rgba(255,255,255,0.05);
            border: 1px solid rgba(255,255,255,0.1);
            border-radius: 12px;
            padding: 20px;
            text-align: center;
        }}
        
        .summary-value {{
            font-size: 36px;
            font-weight: 700;
            color: {self.config.primary_color};
        }}
        
        .summary-label {{
            font-size: 14px;
            color: #94a3b8;
            margin-top: 5px;
        }}
        
        .section {{
            margin-bottom: 40px;
        }}
        
        .section-title {{
            font-size: 20px;
            font-weight: 600;
            margin-bottom: 20px;
            padding-bottom: 10px;
            border-bottom: 1px solid #334155;
        }}
        
        table {{
            width: 100%;
            border-collapse: collapse;
            background: rgba(255,255,255,0.02);
            border-radius: 8px;
            overflow: hidden;
        }}
        
        th {{
            background: rgba(255,255,255,0.05);
            padding: 15px 12px;
            text-align: left;
            font-weight: 600;
            font-size: 13px;
            color: #94a3b8;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }}
        
        .grid-2 {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
        }}
        
        .card {{
            background: rgba(255,255,255,0.03);
            border: 1px solid rgba(255,255,255,0.08);
            border-radius: 12px;
            padding: 20px;
        }}
        
        .card-title {{
            font-size: 16px;
            font-weight: 600;
            margin-bottom: 15px;
        }}
        
        .footer {{
            margin-top: 40px;
            padding-top: 20px;
            border-top: 1px solid #334155;
            text-align: center;
            font-size: 12px;
            color: #64748b;
        }}
        
        @media print {{
            body {{ 
                background: white; 
                color: #1e293b;
                padding: 20px;
            }}
            .summary-card, .card {{
                background: #f8fafc;
                border-color: #e2e8f0;
            }}
            .summary-value {{
                color: #0f172a;
            }}
            th {{
                background: #f1f5f9;
            }}
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>{self.config.title}</h1>
            <div class="subtitle">{self.config.subtitle}</div>
            <div class="date">Generated on {datetime.now().strftime("%B %d, %Y at %H:%M")}</div>
        </div>
        
        <div class="summary-grid">
            <div class="summary-card">
                <div class="summary-value">{total}</div>
                <div class="summary-label">Current Result Rows</div>
            </div>
            <div class="summary-card">
                <div class="summary-value" style="color: #22c55e;">{_speedup_label(best_speedup, 1)}</div>
                <div class="summary-label">Best Speedup Across Cohorts</div>
            </div>
            <div class="summary-card">
                <div class="summary-value">{_speedup_label(avg_speedup)}</div>
                <div class="summary-label">Average Speedup Across Cohorts</div>
            </div>
            <div class="summary-card">
                <div class="summary-value">{successful}/{len(qualified)}</div>
                <div class="summary-label">Optimized</div>
            </div>
            <div class="summary-card">
                <div class="summary-value">{unattributed_count}</div>
                <div class="summary-label">Unattributed History (All Rows)</div>
            </div>
            <div class="summary-card">
                <div class="summary-value">{len(incomplete_runs)}</div>
                <div class="summary-label">Incomplete Runs</div>
            </div>
            <div class="summary-card">
                <div class="summary-value">{len(hardware_unknown_failures)}</div>
                <div class="summary-label">Current Hardware-Unknown Failures</div>
            </div>
        </div>
        {cohort_summary}
        
        <div class="section">
            <h2 class="section-title">📊 Qualified Benchmark Results</h2>
            <table>
                <thead>
                    <tr>
                        <th>Benchmark</th>
                        <th>Chapter</th>
                        <th style="text-align: right;">Baseline (ms)</th>
                        <th style="text-align: right;">Optimized (ms)</th>
                        <th style="text-align: right;">Speedup</th>
                        <th>Techniques</th>
                        <th>Hardware Key / Validity Profile</th>
                    </tr>
                </thead>
                <tbody>
                    {benchmark_rows}
                </tbody>
            </table>
        </div>
        
        <div class="section">
            <div class="grid-2">
                <div class="card">
                    <div class="card-title">🏆 Top Performers</div>
                    {top_performers}
                </div>
                <div class="card">
                    <div class="card-title">📁 By Chapter and Cohort</div>
                    {chapter_summary}
                </div>
            </div>
        </div>
        
        {incomplete_section}
        {hardware_unknown_section}
        {diagnostics_section}

        <div class="footer">
            <p>{self.config.author} • Generated with AI Performance Engineering Tools</p>
        </div>
    </div>
</body>
</html>"""
        
        return html
    
    def _generate_pdf_weasyprint(self, html_content: str, output_path: Path):
        """Generate PDF using WeasyPrint."""
        html = HTML(string=html_content)
        html.write_pdf(str(output_path))
    
    def _generate_pdf_wkhtmltopdf(self, html_content: str, output_path: Path):
        """Generate PDF using wkhtmltopdf."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.html', delete=False) as f:
            f.write(html_content)
            html_path = f.name
        
        try:
            subprocess.run(
                ["wkhtmltopdf", "--enable-local-file-access", html_path, str(output_path)],
                capture_output=True,
                check=True,
            )
        finally:
            Path(html_path).unlink()
    
    def _generate_pdf_reportlab(
        self,
        benchmarks: List[BenchmarkData],
        output_path: Path,
        *,
        ingest_errors: Optional[List[dict]] = None,
        incomplete_runs: Optional[List[dict]] = None,
        hardware_unknown_failures: Optional[List[dict]] = None,
        unattributed_history_count: int = 0,
    ):
        """Generate PDF using ReportLab."""
        
        incomplete_runs = incomplete_runs or []
        hardware_unknown_failures = hardware_unknown_failures or []
        page_size = A4 if self.config.page_size == "A4" else letter
        doc = SimpleDocTemplate(str(output_path), pagesize=page_size)
        styles = getSampleStyleSheet()
        
        # Custom styles
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontSize=24,
            spaceAfter=20,
            textColor=colors.HexColor("#0f172a"),
        )
        
        subtitle_style = ParagraphStyle(
            'CustomSubtitle',
            parent=styles['Normal'],
            fontSize=12,
            textColor=colors.HexColor("#64748b"),
            spaceAfter=30,
        )
        
        heading_style = ParagraphStyle(
            'CustomHeading',
            parent=styles['Heading2'],
            fontSize=16,
            spaceBefore=20,
            spaceAfter=10,
            textColor=colors.HexColor("#1e293b"),
        )
        
        story = []
        
        # Title
        story.append(Paragraph(self.config.title, title_style))
        story.append(Paragraph(
            f"{self.config.subtitle}<br/>Generated on {datetime.now().strftime('%B %d, %Y')}",
            subtitle_style
        ))
        
        # Summary stats
        total = sum(b.status != "superseded" and not b.unattributed for b in benchmarks)
        unattributed_count = unattributed_history_count or sum(b.unattributed for b in benchmarks)
        qualified, diagnostics, avg_speedup, best_speedup, successful = _report_summary(benchmarks)
        
        summary_data = [
            ['Current Result Rows', 'Best Speedup*', 'Average Speedup*', 'Optimized'],
            [str(total), f'{_speedup_label(best_speedup, 1)}', f'{_speedup_label(avg_speedup)}', f'{successful}/{len(qualified)}'],
        ]
        
        summary_table = Table(summary_data, colWidths=[120, 100, 100, 100])
        summary_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#f1f5f9")),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.HexColor("#64748b")),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 10),
            ('FONTSIZE', (0, 1), (-1, 1), 14),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('TOPPADDING', (0, 1), (-1, 1), 12),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
        ]))
        
        story.append(summary_table)
        story.append(Paragraph(
            f"*Across all attributed cohorts. {unattributed_count} unattributed history rows, "
            "including retired comparisons.",
            styles["Normal"],
        ))
        story.append(Paragraph(
            f"Current incomplete runs: {len(incomplete_runs)}. Current hardware-unknown "
            f"failures: {len(hardware_unknown_failures)}.",
            styles["Normal"],
        ))
        if cohorts := _qualified_cohort_summary(qualified):
            story.append(Paragraph("Results by Cohort", heading_style))
            for label, count, average, best in cohorts:
                story.append(Paragraph(
                    escape(f"{label} | {count} qualified | Average {average:.2f}x | Best {best:.2f}x"),
                    styles["Normal"],
                ))
        story.append(Spacer(1, 30))
        
        # Benchmark table
        story.append(Paragraph("Qualified Benchmark Results", heading_style))
        
        table_data = [['Benchmark', 'Baseline (ms)', 'Optimized (ms)', 'Speedup', 'Hardware / Profile']]
        
        for b in qualified[:30]:
            display_name = b.name
            if b.pair_role == "comparison" and b.chapter_alignment == "supplementary":
                display_name = f"{display_name} [supplementary comparison]"
            table_data.append([
                display_name[:56],
                _time_label(b.baseline_time_ms),
                _time_label(b.optimized_time_ms),
                _speedup_label(b.speedup),
                Paragraph(escape(b.cohort_label), styles["Normal"]),
            ])
        
        bench_table = Table(table_data, colWidths=[170, 65, 65, 45, 95])
        bench_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#1e293b")),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('ALIGN', (1, 0), (-1, -1), 'RIGHT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 9),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 10),
            ('TOPPADDING', (0, 0), (-1, 0), 10),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ]))
        
        story.append(bench_table)

        if incomplete_runs:
            recorded_runs = [run for run in incomplete_runs if _has_recorded_incomplete_cohort(run)]
            unrecorded_runs = [
                run for run in incomplete_runs if not _has_recorded_incomplete_cohort(run)
            ]
            for title, runs in (
                ("Incomplete Runs", recorded_runs),
                ("Incomplete Runs Without Recorded Cohort", unrecorded_runs),
            ):
                if not runs:
                    continue
                story.append(Spacer(1, 20))
                story.append(Paragraph(title, heading_style))
                story.append(Paragraph(
                    "Run | Status | Timestamp | Incomplete Scope | Retirement Policy | Recorded Cohort",
                    styles["Normal"],
                ))
                for line in _incomplete_run_pdf_lines(runs):
                    story.append(Paragraph(escape(line), styles["Normal"]))

        if hardware_unknown_failures:
            story.append(Spacer(1, 20))
            story.append(Paragraph("Current Hardware-Unknown Failures", heading_style))
            story.append(Paragraph(
                "Benchmark | Status | Requested Size | Source | Retirement Policy | Error",
                styles["Normal"],
            ))
            for line in _hardware_unknown_failure_pdf_lines(hardware_unknown_failures):
                story.append(Paragraph(escape(line), styles["Normal"]))
        
        if diagnostics:
            story.append(Spacer(1, 20))
            story.append(Paragraph("Run Diagnostics", heading_style))
            for b in diagnostics:
                details = " | ".join(part for part in (b.notes, b.run_id, b.source_file) if part)
                story.append(Paragraph(
                    escape(
                        f"{b.chapter}:{b.name} | {b.cohort_label} | {b.status} | "
                        f"Recorded speedup {_speedup_label(b.speedup)} | {details}"
                    ),
                    styles["Normal"],
                ))

        notes = [b for b in qualified if b.notes]
        if notes:
            story.append(Paragraph("Result Notes", heading_style))
            for b in notes:
                story.append(Paragraph(escape(f"{b.chapter}:{b.name} | {b.notes}"), styles["Normal"]))
        if ingest_errors:
            story.append(Paragraph("Input Errors", heading_style))
            for item in ingest_errors:
                story.append(Paragraph(escape(item["error"]), styles["Normal"]))

        # Build PDF
        doc.build(story)


def generate_report(
    data: Union[Dict, str, Path],
    output_path: Union[str, Path],
    format: str = "pdf",
    config: Optional[ReportConfig] = None,
) -> Path:
    """
    Convenience function to generate a report.
    
    Args:
        data: Benchmark data (dict or JSON file path)
        output_path: Output file path
        format: "pdf" or "html"
        config: Report configuration
        
    Returns:
        Path to generated report
    """
    generator = ReportGenerator(config=config)
    
    if isinstance(data, (str, Path)):
        data_path = Path(data)
        data = read_benchmark_json(data_path)
        if "results" in data and "benchmarks" not in data:
            data = load_benchmark_data(data_file=data_path)
        if not isinstance(data.get("benchmarks"), list):
            raise ValueError(f"Expected 'benchmarks' list in report input {data_path}")

    if format == "pdf":
        return generator.generate_pdf(data, output_path)
    else:
        return generator.generate_html(data, output_path)


# CLI support
def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate PDF/HTML reports from benchmark data")
    parser.add_argument("input", help="Input data (JSON file)")
    parser.add_argument("-o", "--output", default="report.pdf", help="Output file path")
    parser.add_argument("-f", "--format", choices=["pdf", "html"], default="pdf", help="Output format")
    parser.add_argument("--title", default="GPU Performance Report", help="Report title")
    parser.add_argument("--author", default="AI Performance Engineering", help="Report author")
    
    args = parser.parse_args()
    
    config = ReportConfig(title=args.title, author=args.author)
    
    output_path = generate_report(
        args.input,
        args.output,
        format=args.format,
        config=config,
    )
    
    print(f"✅ Report generated: {output_path}")


if __name__ == "__main__":
    main()
