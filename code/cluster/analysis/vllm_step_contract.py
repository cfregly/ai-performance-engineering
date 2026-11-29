from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, Optional


def _finite_metric(
    value: Any,
    label: str,
    *,
    allow_numeric_string: bool = True,
) -> float:
    if isinstance(value, bool) or (not allow_numeric_string and isinstance(value, str)):
        raise ValueError(f"{label} must be a finite JSON number")
    try:
        metric = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{label} must be a finite number") from None
    if not math.isfinite(metric):
        raise ValueError(f"{label} must be a finite number")
    return metric


def _json_number(value: Any, label: str) -> float:
    return _finite_metric(value, label, allow_numeric_string=False)


def _positive_json_integer(value: Any, label: str) -> int:
    number = _json_number(value, label)
    if number <= 0 or not number.is_integer():
        raise ValueError(f"{label} must be a positive integer")
    return int(number)


def _json_boolean(value: Any, label: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{label} must be a JSON boolean")
    return value


def _csv_nonnegative_integer(value: Any, label: str) -> int:
    if not isinstance(value, str) or not value.isascii() or not value.isdigit():
        raise ValueError(f"{label} must be a complete nonnegative integer")
    return int(value)


def _load_complete_csv_rows(csv_path: Path, label: str) -> list[Dict[str, Any]]:
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        missing = sorted(
            {"completed", "failed", "total_token_throughput"}.difference(fieldnames)
        )
        if missing:
            raise ValueError(f"{label} csv is missing required columns: {', '.join(missing)}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"{label} csv has no rows")
    for idx, row in enumerate(rows, start=1):
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f"{label} row {idx} is not a complete csv row")
    return rows


def _load_json(path: Path) -> Dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return payload


def _load_latest_suite_step(suite_steps_path: Path, step_name: str) -> Optional[Dict[str, Any]]:
    if not suite_steps_path.exists():
        raise FileNotFoundError(f"suite step ledger is missing: {suite_steps_path}")
    payload = json.loads(suite_steps_path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"suite step ledger must contain a JSON list: {suite_steps_path}")
    latest: Optional[Dict[str, Any]] = None
    for index, row in enumerate(payload, start=1):
        if not isinstance(row, dict):
            raise ValueError(
                f"suite step ledger row {index} must contain a JSON object: {suite_steps_path}"
            )
        if str(row.get("name") or "").strip() != step_name:
            continue
        latest = row
    return latest


def summarize_upstream_failure(
    suite_steps_path: Path,
    step_name: str,
    startup_artifact_path: Optional[Path] = None,
) -> Dict[str, Any]:
    startup_payload: Dict[str, Any] = {}
    if startup_artifact_path is not None and startup_artifact_path.exists():
        startup_payload = _load_json(startup_artifact_path)

    step_row = _load_latest_suite_step(suite_steps_path, step_name)
    step_rc: Optional[int] = None
    step_log_path: Optional[str] = None
    if step_row is not None:
        raw_rc = step_row.get("exit_code")
        if raw_rc is not None:
            step_rc = int(raw_rc)
        raw_log = str(step_row.get("log_path") or "").strip()
        if raw_log:
            step_log_path = raw_log

    status = str(startup_payload.get("status") or "").strip()
    ready = bool(startup_payload.get("ready"))
    elapsed = startup_payload.get("elapsed_seconds")
    detail = str(startup_payload.get("detail") or "").strip()
    server_log_path = str(startup_payload.get("server_log_path") or "").strip() or None

    if step_rc in (None, 0) and status in {"", "ok"}:
        return {
            "has_failure": False,
            "step_name": step_name,
            "step_exit_code": step_rc,
            "startup_status": status or None,
            "ready": ready,
            "elapsed_seconds": elapsed,
            "server_log_path": server_log_path,
            "detail": detail or None,
            "message": None,
        }

    if status in {"startup_timeout", "startup_error", "benchmark_failed_after_ready"}:
        detail_suffix = f"; detail={detail}" if detail else ""
        elapsed_suffix = f"; elapsed_seconds={elapsed}" if elapsed is not None else ""
        log_suffix = f"; server_log_path={server_log_path}" if server_log_path else ""
        return {
            "has_failure": True,
            "step_name": step_name,
            "step_exit_code": step_rc,
            "startup_status": status,
            "ready": ready,
            "elapsed_seconds": elapsed,
            "server_log_path": server_log_path,
            "detail": detail or None,
            "message": (
                f"{step_name} failed upstream with status={status}; ready={ready}"
                f"{elapsed_suffix}{log_suffix}{detail_suffix}"
            ),
        }

    if step_rc not in (None, 0):
        detail_suffix = f"; detail={detail}" if detail else ""
        server_log_suffix = f"; server_log_path={server_log_path}" if server_log_path else ""
        log_suffix = f"; suite_log_path={step_log_path}" if step_log_path else ""
        return {
            "has_failure": True,
            "step_name": step_name,
            "step_exit_code": step_rc,
            "startup_status": status or None,
            "ready": ready,
            "elapsed_seconds": elapsed,
            "server_log_path": server_log_path,
            "detail": detail or None,
            "message": (
                f"{step_name} failed upstream with exit_code={step_rc}"
                f"{log_suffix}{server_log_suffix}{detail_suffix}"
            ),
        }

    return {
        "has_failure": False,
        "step_name": step_name,
        "step_exit_code": step_rc,
        "startup_status": status or None,
        "ready": ready,
        "elapsed_seconds": elapsed,
        "server_log_path": server_log_path,
        "detail": detail or None,
        "message": None,
    }


def validate_vllm_serve_csv(csv_path: Path) -> None:
    rows = _load_complete_csv_rows(csv_path, "vLLM serve sweep")
    for idx, row in enumerate(rows, start=1):
        completed = _csv_nonnegative_integer(
            row.get("completed"),
            f"vLLM serve sweep row {idx} completed",
        )
        failed = _csv_nonnegative_integer(
            row.get("failed"),
            f"vLLM serve sweep row {idx} failed",
        )
        total_tok = _finite_metric(
            row.get("total_token_throughput") or 0.0,
            f"vLLM serve sweep row {idx} total_token_throughput",
        )
        if completed <= 0:
            raise ValueError(f"vLLM serve sweep row {idx} has completed={completed} (must be > 0)")
        if failed > 0:
            raise ValueError(f"vLLM serve sweep row {idx} has failed={failed} (must be 0)")
        if total_tok <= 0.0:
            raise ValueError(
                f"vLLM serve sweep row {idx} has total_token_throughput={total_tok} (must be > 0)"
            )


def validate_vllm_request_rate_csv(csv_path: Path) -> None:
    rows = _load_complete_csv_rows(csv_path, "request-rate sweep")
    for idx, row in enumerate(rows, start=1):
        completed = _csv_nonnegative_integer(
            row.get("completed"),
            f"request-rate sweep row {idx} completed",
        )
        failed = _csv_nonnegative_integer(
            row.get("failed"),
            f"request-rate sweep row {idx} failed",
        )
        total_tok = _finite_metric(
            row.get("total_token_throughput") or 0.0,
            f"request-rate sweep row {idx} total_token_throughput",
        )
        if completed <= 0:
            raise ValueError(f"request-rate sweep row {idx} has completed={completed} (must be > 0)")
        if failed > 0:
            raise ValueError(f"request-rate sweep row {idx} has failed={failed} (must be 0)")
        if total_tok <= 0.0:
            raise ValueError(
                f"request-rate sweep row {idx} has total_token_throughput={total_tok} (must be > 0)"
            )


def validate_vllm_stability_summary(stability_path: Path, *, threshold: Optional[float] = None, label: str) -> None:
    payload = _load_json(stability_path)
    summary = payload.get("summary") or {}
    _positive_json_integer(summary.get("points"), f"{label} points")
    value = summary.get("total_token_throughput_cv_pct_p95")
    if value is None:
        raise ValueError(f"{label} missing total_token_throughput_cv_pct_p95")
    cv = _finite_metric(
        value,
        f"{label} CV",
        allow_numeric_string=False,
    )
    if cv < 0:
        raise ValueError(f"{label} CV is negative")
    finite_threshold = None
    if threshold is not None:
        finite_threshold = _finite_metric(threshold, f"{label} threshold")
    if finite_threshold is not None and cv > finite_threshold:
        raise ValueError(f"{label} CV p95={cv} exceeds threshold {finite_threshold}")


def validate_vllm_slo_goodput_summary(slo_path: Path, *, request_rate: bool = False) -> None:
    payload = _load_json(slo_path)
    status = payload.get("status")
    if status != "ok":
        raise ValueError(f"SLO goodput status is not ok: {status}")
    summary = payload.get("summary")
    if not isinstance(summary, dict):
        raise ValueError("SLO goodput summary must contain a JSON object")

    label = "request-rate SLO goodput" if request_rate else "vLLM SLO goodput"
    count_key = "request_rate_points" if request_rate else "concurrency_points"
    axis_key = "request_rate" if request_rate else "concurrency"
    point_count = _positive_json_integer(summary.get(count_key), f"{label} {count_key}")

    points = payload.get("points")
    if not isinstance(points, list) or not points:
        raise ValueError(f"{label} points must contain a non-empty JSON list")
    if len(points) != point_count:
        raise ValueError(
            f"{label} {count_key}={point_count} does not match {len(points)} retained points"
        )

    thresholds = payload.get("slo_thresholds_ms")
    if not isinstance(thresholds, dict):
        raise ValueError(f"{label} slo_thresholds_ms must contain a JSON object")
    ttft_threshold = _json_number(
        thresholds.get("p99_ttft_ms"),
        f"{label} p99_ttft_ms threshold",
    )
    tpot_threshold = _json_number(
        thresholds.get("p99_tpot_ms"),
        f"{label} p99_tpot_ms threshold",
    )
    if ttft_threshold < 0 or tpot_threshold < 0:
        raise ValueError(f"{label} thresholds must be nonnegative")

    axis_values = []
    normalized_points = []
    for index, point in enumerate(points, start=1):
        if not isinstance(point, dict):
            raise ValueError(f"{label} point {index} must contain a JSON object")
        point_label = f"{label} point {index}"
        axis_value = _json_number(point.get(axis_key), f"{point_label} {axis_key}")
        if axis_value <= 0:
            raise ValueError(f"{point_label} {axis_key} must be positive")
        if not request_rate and not axis_value.is_integer():
            raise ValueError(f"{point_label} concurrency must be an integer")

        request_throughput = _json_number(
            point.get("request_throughput"),
            f"{point_label} request_throughput",
        )
        total_token_throughput = _json_number(
            point.get("total_token_throughput"),
            f"{point_label} total_token_throughput",
        )
        p99_ttft_ms = _json_number(
            point.get("p99_ttft_ms"),
            f"{point_label} p99_ttft_ms",
        )
        p99_tpot_ms = _json_number(
            point.get("p99_tpot_ms"),
            f"{point_label} p99_tpot_ms",
        )
        goodput_req_s = _json_number(
            point.get("goodput_req_s"),
            f"{point_label} goodput_req_s",
        )
        goodput_tok_s = _json_number(
            point.get("goodput_tok_s"),
            f"{point_label} goodput_tok_s",
        )
        slo_pass = _json_boolean(point.get("slo_pass"), f"{point_label} slo_pass")

        if request_throughput < 0 or total_token_throughput <= 0:
            raise ValueError(f"{point_label} throughput values are invalid")
        if p99_ttft_ms < 0 or p99_tpot_ms < 0:
            raise ValueError(f"{point_label} latency values are negative")
        if goodput_req_s < 0 or goodput_tok_s < 0:
            raise ValueError(f"{point_label} goodput values are negative")

        expected_slo_pass = (ttft_threshold <= 0 or 0 < p99_ttft_ms <= ttft_threshold) and (
            tpot_threshold <= 0 or 0 < p99_tpot_ms <= tpot_threshold
        )
        if slo_pass != expected_slo_pass:
            raise ValueError(f"{point_label} slo_pass disagrees with its thresholds")
        expected_goodput_req_s = request_throughput if slo_pass else 0.0
        expected_goodput_tok_s = total_token_throughput if slo_pass else 0.0
        if goodput_req_s != expected_goodput_req_s or goodput_tok_s != expected_goodput_tok_s:
            raise ValueError(f"{point_label} goodput disagrees with slo_pass")

        axis_values.append(axis_value)
        normalized_points.append(
            {
                "request_throughput": request_throughput,
                "total_token_throughput": total_token_throughput,
                "goodput_req_s": goodput_req_s,
                "goodput_tok_s": goodput_tok_s,
                "slo_pass": slo_pass,
            }
        )

    if axis_values != sorted(axis_values) or len(axis_values) != len(set(axis_values)):
        raise ValueError(f"{label} points must have unique ascending {axis_key} values")

    expected_summary = {
        "peak_total_tok_s": max(point["total_token_throughput"] for point in normalized_points),
        "peak_total_req_s": max(point["request_throughput"] for point in normalized_points),
        "max_goodput_tok_s": max(point["goodput_tok_s"] for point in normalized_points),
        "max_goodput_req_s": max(point["goodput_req_s"] for point in normalized_points),
    }
    for key, expected in expected_summary.items():
        actual = _json_number(summary.get(key), f"{label} {key}")
        if actual != expected:
            raise ValueError(f"{label} {key}={actual} does not match retained points")

    slo_results = [bool(point["slo_pass"]) for point in normalized_points]
    expected_boolean_summary = {
        "any_point_meets_slo": any(slo_results),
        "all_points_meet_slo": all(slo_results),
    }
    for key, expected in expected_boolean_summary.items():
        actual = _json_boolean(summary.get(key), f"{label} {key}")
        if actual != expected:
            raise ValueError(f"{label} {key} disagrees with retained points")
