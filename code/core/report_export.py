"""
Shared HTML report generator for performance summaries.
"""

from __future__ import annotations

from datetime import datetime
from html import escape
from typing import Any, Dict

from core.profile_artifacts import benchmark_export_rows, newer_benchmark_result_label


def _cohort_cells(row: dict[str, Any]) -> str:
    hardware = escape(str(row.get("hardware_key") or "Unrecorded"))
    validity = escape(str(row.get("validity_profile") or "Unrecorded"))
    return f"<td>{hardware}</td><td>{validity}</td>"


def _benchmark_table(title: str, rows: list[dict[str, Any]], *, historical: bool = False) -> list[str]:
    parts = [
        f"<div class='card'><h2>{title}</h2><table><thead><tr>"
        "<th>Benchmark</th><th>Baseline</th><th>Optimized</th><th>Speedup</th>"
        "<th>Hardware Key</th><th>Validity Profile</th></tr></thead><tbody>"
    ]
    for row in rows:
        speedup = row.get("speedup", 1.0)
        badge = "success" if speedup >= 1.5 else "warning" if speedup >= 1.1 else "danger"
        baseline = row.get("baseline_time_ms")
        optimized = row.get("optimized_time_ms")
        baseline_label = f"{baseline:.2f} ms" if baseline is not None else "n/a"
        optimized_label = f"{optimized:.2f} ms" if optimized is not None else "n/a"
        name = escape(str(row.get("name", "Unknown"))[:40])
        if historical:
            badge = "warning"
        newer = newer_benchmark_result_label(row)
        if newer:
            name += f"<br><small>Newer result: {escape(newer)}</small>"
        parts.append(
            f"<tr><td>{name}</td><td>{baseline_label}</td>"
            f"<td>{optimized_label}</td><td><span class='badge badge-{badge}'>{speedup:.2f}x</span></td>"
            f"{_cohort_cells(row)}</tr>"
        )
    parts.append("</tbody></table></div>")
    return parts


def generate_html_report(
    benchmarks: Dict[str, Any],
    hw_caps: Dict[str, Any],
    bottlenecks: Dict[str, Any],
    score: Dict[str, Any],
    cost: Dict[str, Any],
    efficiency: Dict[str, Any],
) -> str:
    """Generate a lightweight HTML report summarizing performance data."""
    gpu_name = escape(str(hw_caps.get("gpu", {}).get("name") or ""))
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    rows = benchmark_export_rows(benchmarks)
    current = [row for scope, row in rows if scope == "current"]
    historical = [row for scope, row in rows if scope == "historical"]
    summary = benchmarks.get("summary", {})
    incomplete_run_count = len(benchmarks.get("incomplete_runs", []))
    hardware_unknown_failure_count = summary.get("unattributed_failure_count")
    if hardware_unknown_failure_count is None:
        hardware_unknown_failure_count = len(benchmarks.get("unattributed_failures", []))

    html_parts = [
        "<!DOCTYPE html>",
        "<html lang='en'><head><meta charset='UTF-8'><meta name='viewport' content='width=device-width, initial-scale=1.0'>",
        "<title>GPU Performance Report</title>",
        "<style>",
        ":root{--bg:#0f0f14;--card:#1a1a24;--text:#fff;--muted:#a0a0b0;--success:#22c55e;--warn:#f59e0b;--danger:#ef4444;--primary:#8854d0;}",
        "*{margin:0;padding:0;box-sizing:border-box;} body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;background:var(--bg);color:var(--text);padding:2rem;line-height:1.6;}",
        ".container{max-width:1200px;margin:0 auto;} .header{text-align:center;margin-bottom:2rem;padding:2rem;background:linear-gradient(135deg,rgba(136,84,208,.2),rgba(59,130,246,.2));border-radius:16px;}",
        ".header h1{font-size:2.5rem;margin-bottom:.5rem;} .header .subtitle{color:var(--muted);} .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:1rem;margin-bottom:2rem;}",
        ".card{background:var(--card);padding:1.25rem;border-radius:12px;margin-bottom:1rem;} .stat{font-size:2rem;font-weight:700;color:var(--success);} .label{color:var(--muted);font-size:.9rem;}",
        "table{width:100%;border-collapse:collapse;} th,td{padding:.75rem;text-align:left;border-bottom:1px solid rgba(255,255,255,.1);} th{color:var(--muted);font-weight:500;}",
        ".badge{display:inline-block;padding:.25rem .75rem;border-radius:4px;font-size:.85rem;font-weight:600;} .badge-success{background:rgba(34,197,94,.2);color:var(--success);} .badge-warning{background:rgba(245,158,11,.2);color:var(--warn);} .badge-danger{background:rgba(239,68,68,.2);color:var(--danger);}",
        ".footer{text-align:center;color:var(--muted);margin-top:3rem;padding-top:2rem;border-top:1px solid rgba(255,255,255,.1);font-size:.9rem;}",
        "</style></head><body><div class='container'>",
        "<div class='header'>",
        "<h1>🚀 GPU Performance Report</h1>",
        f"<p class='subtitle'>Generated {timestamp}</p>",
        "</div>",
        "<div class='grid'>",
        f"<div class='card'><div class='stat'>{len(current)}</div><div class='label'>Current Benchmarks</div></div>",
        f"<div class='card'><div class='stat'>{incomplete_run_count}</div><div class='label'>Incomplete Runs</div></div>",
        f"<div class='card'><div class='stat'>{hardware_unknown_failure_count}</div>"
        "<div class='label'>Hardware-Unknown Failures</div></div>",
    ]

    if unattributed_count := summary.get("unattributed_history_count"):
        html_parts.append(
            f"<div class='card'><div class='stat'>{unattributed_count}</div>"
            "<div class='label'>Unattributed History</div></div>"
        )
    if (optimization_score := score.get("score")) is not None:
        html_parts.append(
            f"<div class='card'><div class='stat'>{optimization_score}/100</div>"
            "<div class='label'>Optimization Score</div></div>"
        )
    if (average_efficiency := efficiency.get("overall", {}).get("avg_flops_efficiency")) is not None:
        html_parts.append(
            f"<div class='card'><div class='stat'>{average_efficiency:.0f}%</div>"
            "<div class='label'>Avg FLOPS Efficiency</div></div>"
        )
    if (savings := cost.get("summary", {}).get("total_savings")) is not None:
        html_parts.append(
            f"<div class='card'><div class='stat'>${savings:.2f}</div>"
            "<div class='label'>Cost Savings/M ops</div></div>"
        )

    html_parts.append("</div>")
    if cohorts := summary.get("by_cohort"):
        html_parts.append(
            "<div class='card'><h2>Results by Cohort</h2><table><thead><tr>"
            "<th>Hardware Key</th><th>Validity Profile</th><th>Current Outcomes</th>"
            "<th>Qualified</th><th>Average Speedup</th></tr></thead><tbody>"
        )
        for row in cohorts:
            average = f"{row['avg_speedup']:.2f}x" if row["qualified"] else "n/a"
            html_parts.append(
                f"<tr>{_cohort_cells(row)}<td>{row['total_benchmarks']}</td><td>{row['qualified']}</td>"
                f"<td>{average}</td></tr>"
            )
        html_parts.append("</tbody></table></div>")
    html_parts.extend(_benchmark_table("📊 Top Benchmarks", current[:10]))
    if historical:
        html_parts.extend(_benchmark_table("Historical Measurements", historical, historical=True))

    if findings := bottlenecks.get("bottlenecks", []):
        html_parts.append("<div class='card'><h2>🚨 Detected Bottlenecks</h2>")
        for bn in findings[:5]:
            severity_class = "danger" if bn.get("severity") == "high" else "warning"
            kind = escape(str(bn.get("type", "")).replace("_", " ").title())
            description = escape(str(bn.get("description", "")))
            html_parts.append(
                "<div style='margin-bottom:.75rem;'><div style='display:flex;justify-content:space-between;"
                "align-items:center;margin-bottom:.35rem;'>"
                f"<strong>{kind}</strong>"
                f"<span class='badge badge-{severity_class}'>{bn.get('percentage',0):.1f}%</span></div>"
                f"<p style='color:var(--muted);'>{description}</p></div>"
            )
        html_parts.append("</div>")

    html_parts.append("<div class='footer'><p>Generated by GPU Performance Lab</p>")
    if gpu_name:
        architecture = escape(str(hw_caps.get("architecture", "unknown")))
        html_parts.append(f"<p style='margin-top:.5rem;'>Report host {gpu_name} · {architecture}</p>")
    html_parts.append("</div>")

    html_parts.append("</div></body></html>")
    return "\n".join(html_parts)

