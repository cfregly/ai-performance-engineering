from __future__ import annotations

import json
import time
from collections import defaultdict
from datetime import datetime
from math import isfinite
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional

# Find the repo root
CODE_ROOT = Path(__file__).parent.parent.parent
from core.benchmark.expectations import (
    COMPARISON_VERIFICATION_VERSION,
    SPEEDUP_TOLERANCE,
    _slugify,
    comparison_summary_evidence,
    has_transfer_device_receipts,
    has_verified_comparison,
    has_verified_comparison_summary,
    is_torchrun_result,
    verified_torchrun_hardware_cohort,
    verified_transfer_hardware_cohort,
)
from core.benchmark.target_overrides import normalize_target_label
from core.discovery import get_bench_roots


def read_benchmark_json(path: Path) -> dict:
    """Read an explicitly selected local benchmark artifact."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Benchmark JSON file not found: {path}") from exc
    except (OSError, ValueError) as exc:
        raise ValueError(f"Failed to read benchmark results {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in benchmark results {path}")
    return data


def iter_benchmark_rows(
    data: dict, source: Path, *, errors: Optional[List[dict]] = None
) -> Iterator[tuple[str, dict]]:
    """Validate raw chapter records, retaining valid siblings when scanning."""
    def invalid(message: str) -> None:
        if errors is None:
            raise ValueError(message)
        errors.append({"source_file": str(source), "error": message})

    results = data.get("results")
    if not isinstance(results, list):
        raise ValueError(f"Expected 'results' list in benchmark results {source}")
    for index, chapter in enumerate(results):
        if not isinstance(chapter, dict) or not isinstance(chapter.get("chapter"), str) or not chapter["chapter"].strip():
            invalid(f"Invalid chapter at results[{index}] in {source}")
            continue
        benchmarks = chapter.get("benchmarks")
        if not isinstance(benchmarks, list):
            invalid(f"Expected 'benchmarks' list for {chapter['chapter']} in {source}")
            continue
        for row_index, bench in enumerate(benchmarks):
            if (
                isinstance(bench, dict)
                and "example" not in bench
                and isinstance(bench.get("name"), str)
                and data.get("run_id") is None
                and not requires_variant_evidence(bench)
            ):
                bench = {**bench, "example": bench["name"]}
            if not isinstance(bench, dict) or not isinstance(bench.get("example"), str) or not bench["example"].strip():
                invalid(f"Invalid benchmark at results[{index}].benchmarks[{row_index}] in {source}")
                continue
            if (
                chapter.get("status") == "failed_preflight"
                and bench.get("status") == "failed_error"
                and "attempt_state" not in bench
            ):
                bench = {**bench, "attempt_state": "not_launched"}
            yield chapter["chapter"], bench


def is_finite_measurement(value: Any) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return isfinite(value)
    except OverflowError:
        return False


def has_success_status(status: Any) -> bool:
    return isinstance(status, str) and status.strip().lower() in {"succeeded", "success", "ok"}


def _positive_measurement(value: Any) -> bool:
    return is_finite_measurement(value) and value > 0


def measured_optimizations(bench: dict) -> List[dict]:
    """Return successful variants whose recorded speedup agrees with measured timings."""
    baseline_time = bench.get("baseline_time_ms")
    optimizations = bench.get("optimizations")
    if not isinstance(optimizations, list) or not _positive_measurement(baseline_time):
        return []

    legacy_normalized = (
        "name" in bench
        and "example" not in bench
        and not requires_variant_evidence(bench)
        and has_success_status(bench.get("status"))
    )
    measured = []
    for opt in optimizations:
        if not isinstance(opt, dict) or not has_verified_comparison(opt):
            continue
        if not has_success_status(opt.get("status")) and not (legacy_normalized and "status" not in opt):
            continue
        time_ms = opt.get("time_ms")
        speedup = opt.get("speedup")
        if not _positive_measurement(time_ms) or not _positive_measurement(speedup):
            continue
        if abs(speedup - baseline_time / time_ms) <= SPEEDUP_TOLERANCE:
            measured.append(opt)
    return measured


def requires_variant_evidence(bench: dict) -> bool:
    """Identify current results with a run ID or a harness timing receipt."""
    return bench.get("run_id") is not None or "baseline_timing_configuration" in bench


def _recorded_speedup(bench: dict) -> Any:
    return bench.get("speedup", bench.get("best_speedup"))


def _benchmark_rejection_reason(bench: dict, measured: List[dict]) -> Optional[str]:
    if bench.get("newer_diagnostic"):
        return "A newer result superseded this measurement"
    current = requires_variant_evidence(bench)
    if current and "status" not in bench:
        return "Current benchmark result is missing its final status"
    if "status" in bench and not has_success_status(bench["status"]):
        return f"Benchmark status {bench['status']!r} is ineligible"
    if "status" not in bench and (bench.get("error") or bench.get("skip_reason")):
        return "Historical result has an error or skip reason"
    expectation = bench.get("expectation")
    if bench.get("required_profiler_failures") or (
        isinstance(expectation, dict) and expectation.get("required_profiler_failures")
    ):
        return "Required profiler captures failed"

    speedup = _recorded_speedup(bench)
    if not _positive_measurement(speedup):
        return "No positive measured speedup"
    if "optimizations" not in bench:
        if current:
            return "Current benchmark result is missing its optimization records"
        if not has_verified_comparison_summary(bench):
            return "No verified comparison origin"
        return None
    if not measured:
        return "No verified optimization with measured timings and speedup"
    best_observed = max(opt["speedup"] for opt in measured)
    if abs(speedup - best_observed) > SPEEDUP_TOLERANCE:
        return "Recorded best speedup disagrees with the best successful optimization"
    return None


def qualified_speedup(bench: dict) -> Optional[float]:
    """Return a supported speedup from a raw or normalized benchmark row."""
    measured = measured_optimizations(bench)
    if _benchmark_rejection_reason(bench, measured) is not None:
        return None
    return max((opt["speedup"] for opt in measured), default=_recorded_speedup(bench))


def is_qualified_benchmark(bench: dict) -> bool:
    return qualified_speedup(bench) is not None


def _story_note(story_metadata: Dict[str, Any]) -> str:
    """Build a concise audit/report note from structured story metadata."""
    if not story_metadata:
        return ""

    parts: List[str] = []
    pair_role = str(story_metadata.get("pair_role") or "").strip().lower()
    chapter_alignment = str(story_metadata.get("chapter_alignment") or "").strip().lower()
    comparison_reason = str(story_metadata.get("comparison_reason") or "").strip()
    chapter_native_targets = story_metadata.get("chapter_native_targets") or []

    if pair_role == "comparison" and chapter_alignment == "supplementary":
        parts.append("Supplementary comparison pair.")
    elif pair_role:
        parts.append(f"{pair_role.title()} pair.")

    if comparison_reason:
        parts.append(comparison_reason.rstrip(".") + ".")

    if isinstance(chapter_native_targets, list):
        targets = [str(target).strip() for target in chapter_native_targets if str(target).strip()]
        if targets:
            parts.append(f"Chapter-native targets: {', '.join(targets)}.")

    return " ".join(part for part in parts if part).strip()


def _requested_attempt_size(bench: dict) -> dict:
    attempt = bench.get("torchrun_attempt")
    if isinstance(attempt, dict):
        local_world_size = attempt.get("requested_local_world_size")
        nodes = attempt.get("requested_nodes")
        details = {}
        if type(local_world_size) is int and local_world_size > 0:
            details["requested_local_world_size"] = local_world_size
        if isinstance(nodes, (str, int)) and not isinstance(nodes, bool) and str(nodes).strip():
            details["requested_nodes"] = nodes
        if (
            "requested_local_world_size" in details
            and str(nodes).isdigit()
            and int(nodes) > 0
        ):
            details["requested_world_size"] = local_world_size * int(nodes)
        return details

    python_attempt = bench.get("python_attempt")
    if not isinstance(python_attempt, dict):
        return {}
    requested_device_count = python_attempt.get("requested_device_count")
    if type(requested_device_count) is not int or requested_device_count <= 0:
        return {}
    return {
        "requested_local_world_size": requested_device_count,
        "requested_world_size": requested_device_count,
    }


def _measured_attempt_size(bench: dict) -> dict:
    receipt = bench.get("torchrun_hardware")
    if not isinstance(receipt, dict):
        return {}
    world_size = receipt.get("world_size")
    if type(world_size) is int and world_size > 0:
        return {"measured_world_size": world_size}
    return {}


def _normalize_benchmark(
    chapter: str, bench: dict, *, source: Path, run_id: Optional[str], timestamp: str
) -> dict:
    name = bench["example"]
    raw_type = bench.get("type")
    type_recorded = isinstance(raw_type, str) and bool(raw_type.strip())
    bench_type = raw_type or "python"
    if not isinstance(bench_type, str):
        raise ValueError(f"Invalid type for {chapter}:{name} in {source}")
    numbers = {
        key: bench.get(key)
        for key in ("baseline_time_ms", "best_speedup", "baseline_memory_mb", "best_memory_savings_pct")
    }
    for key, value in numbers.items():
        if value is not None and not is_finite_measurement(value):
            raise ValueError(f"Invalid {key} for {chapter}:{name} in {source}")

    optimizations = bench.get("optimizations", [])
    if not isinstance(optimizations, list) or any(not isinstance(opt, dict) for opt in optimizations):
        raise ValueError(f"Expected optimization objects for {chapter}:{name} in {source}")
    for opt in optimizations:
        for key in ("speedup", "time_ms", "memory_mb"):
            value = opt.get(key)
            if value is not None and not is_finite_measurement(value):
                raise ValueError(f"Invalid optimization {key} for {chapter}:{name} in {source}")

    baseline_time = numbers["baseline_time_ms"]
    speedup = _recorded_speedup(bench)
    baseline_memory = numbers["baseline_memory_mb"]
    eligible_optimizations = measured_optimizations(bench)
    best_optimization = max(eligible_optimizations, key=lambda opt: opt["speedup"], default={})
    optimized_memory = min(
        (opt["memory_mb"] for opt in eligible_optimizations if _positive_measurement(opt.get("memory_mb"))),
        default=None,
    )
    memory_savings = None
    if optimized_memory is not None and _positive_measurement(baseline_memory):
        memory_savings = (baseline_memory - optimized_memory) / baseline_memory * 100
    summary_evidence = comparison_summary_evidence(best_optimization)
    if not best_optimization and has_verified_comparison_summary(bench):
        summary_evidence = {
            name: bench[name]
            for name in ("comparison_verified", "comparison_verification_version", "comparison_origin")
        }

    baseline_story = bench.get("baseline_story_metadata")
    if not isinstance(baseline_story, dict):
        baseline_story = {}
    optimized_story = best_optimization.get("story_metadata")
    if not isinstance(optimized_story, dict):
        optimized_story = {}
    pair_story = {**{k: v for k, v in optimized_story.items() if v is not None}, **baseline_story}
    gpu_metrics = bench.get("baseline_gpu_metrics") or {}
    if not isinstance(gpu_metrics, dict):
        raise ValueError(f"Invalid baseline_gpu_metrics for {chapter}:{name} in {source}")
    attempt_state = bench.get("attempt_state")
    if attempt_state not in (None, "not_launched"):
        raise ValueError(f"Invalid attempt_state for {chapter}:{name} in {source}")
    baseline_device = bench.get("baseline_device")
    if not isinstance(baseline_device, str) or not baseline_device.strip():
        baseline_device = None
    comparison_unavailable_reason = bench.get("comparison_unavailable_reason")
    if (
        not isinstance(comparison_unavailable_reason, str)
        or not comparison_unavailable_reason.strip()
    ):
        raw_error = bench.get("error")
        comparison_unavailable_reason = (
            raw_error
            if bench.get("status") == "comparison_unavailable"
            and isinstance(raw_error, str)
            and raw_error.strip()
            else None
        )

    row = {
        "name": name,
        "chapter": chapter,
        "type": bench_type,
        "baseline_time_ms": baseline_time,
        "optimized_time_ms": None,
        "speedup": speedup,
        "baseline_memory_mb": baseline_memory,
        "optimized_memory_mb": optimized_memory,
        "memory_savings_pct": memory_savings,
        "optimization_goal": bench.get("optimization_goal", "speed"),
        "gpu_temp": gpu_metrics.get("temperature_gpu_c"),
        "gpu_power": gpu_metrics.get("power_draw_w"),
        "gpu_util": gpu_metrics.get("utilization_gpu_pct"),
        "error": bench.get("error"),
        **(
            {"skip_reason": bench["skip_reason"]}
            if isinstance(bench.get("skip_reason"), str) and bench["skip_reason"].strip()
            else {}
        ),
        "p75_ms": bench.get("baseline_p75_ms"),
        "baseline_story_metadata": baseline_story,
        "best_optimization_story_metadata": optimized_story,
        "story_metadata": pair_story,
        "pair_role": pair_story.get("pair_role"),
        "chapter_alignment": pair_story.get("chapter_alignment"),
        "chapter_native_exemplar": pair_story.get("chapter_native_exemplar"),
        "comparison_reason": pair_story.get("comparison_reason"),
        "chapter_native_targets": pair_story.get("chapter_native_targets"),
        "story_note": _story_note(pair_story),
        "source_file": str(source),
        "source_timestamp": timestamp,
        "run_id": run_id,
        **({"attempt_state": attempt_state} if attempt_state is not None else {}),
        **({"baseline_device": baseline_device.strip()} if baseline_device is not None else {}),
        **(
            {"comparison_unavailable_reason": comparison_unavailable_reason.strip()}
            if comparison_unavailable_reason is not None
            else {}
        ),
        **({"informational": True} if bench.get("informational") is True else {}),
        **(
            {"type_recorded": False}
            if not type_recorded and attempt_state == "not_launched"
            else {}
        ),
        **_requested_attempt_size(bench),
        **_measured_attempt_size(bench),
        **summary_evidence,
    }
    if "status" in bench:
        if not isinstance(bench["status"], str):
            raise ValueError(f"Invalid status for {chapter}:{name} in {source}")
        row["status"] = bench["status"].strip().lower()
    reason = _benchmark_rejection_reason({**bench, **row}, eligible_optimizations)
    if reason is None:
        if "status" not in row:
            row["status_source"] = "legacy_unrecorded"
        if not best_optimization:
            row["measurement_source"] = "verified_comparison_summary"
        row["status"] = "succeeded"
        row["speedup"] = best_optimization.get("speedup", speedup)
        row["optimized_time_ms"] = row["comparison_origin"]["time_ms"]
    else:
        if not row["comparison_verified"]:
            row["speedup"] = None
        row["status"] = row.get("status") or "unknown"
        if has_success_status(row["status"]):
            row["status"] = "unqualified"
        row["error"] = row["error"] or reason

    if "optimizations" in bench:
        row["optimizations"] = []
        for opt in optimizations:
            opt_story = opt.get("story_metadata")
            if not isinstance(opt_story, dict):
                opt_story = {}
            row["optimizations"].append({
                "technique": opt.get("technique", ""),
                "speedup": opt.get("speedup"),
                "time_ms": opt.get("time_ms"),
                "file": opt.get("file", ""),
                "status": opt.get("status"),
                "comparison_verified": has_verified_comparison(opt),
                "comparison_verification_version": opt.get("comparison_verification_version"),
                "input_verification": opt.get("input_verification"),
                "verification": opt.get("verification"),
                "memory_mb": opt.get("memory_mb"),
                "story_metadata": opt_story,
                "story_note": _story_note(opt_story),
            })
    return row


def _comparison_history_reason(
    bench: dict,
    optimizations: list[dict],
    row: dict,
    *,
    target_hardware_supported: bool,
    attribution_error: Optional[str],
) -> Optional[str]:
    if row["comparison_verified"]:
        return None
    versions = [record.get("comparison_verification_version") for record in (bench, *optimizations)]
    if any(
        type(version) is int and version == COMPARISON_VERIFICATION_VERSION
        for version in versions
    ):
        return None
    earlier_versions = sorted({
        version
        for version in versions
        if type(version) is int and 0 < version < COMPARISON_VERIFICATION_VERSION
    })
    if earlier_versions:
        return (
            "Historical comparison uses earlier verification contract version "
            f"{earlier_versions[-1]}"
        )
    if any(version is not None for version in versions):
        return "Historical comparison uses an unsupported verification contract version"
    if has_success_status(bench.get("status")):
        return "Historical comparison has no current verification contract version"
    raw_status = str(bench.get("status") or "").strip().lower()
    if raw_status.startswith("failed") or raw_status == "error":
        subject = "Failure"
    elif raw_status.startswith("skipped") or raw_status == "skip":
        subject = "Skipped result"
    elif not raw_status:
        subject = "Statusless inventory row"
    else:
        subject = "Unqualified result"
    if attribution_error:
        return (
            f"{subject} has inconsistent or incomplete target-specific hardware attribution: "
            f"{attribution_error}"
        )
    if not target_hardware_supported:
        if subject == "Statusless inventory row":
            return (
                "Statusless inventory row has no measured comparison or target-specific "
                "hardware attribution evidence"
            )
        return f"{subject} has no target-specific hardware attribution evidence"
    return None


def _is_failed_status(status: object) -> bool:
    normalized = str(status or "").strip().lower()
    return normalized.startswith("failed") or normalized == "error"


def _is_unattributed_attempt(row: dict, *, qualified: bool) -> bool:
    """Separate a real execution event from retired comparisons and static holds."""
    reason = str(row.get("history_reason") or "")
    if reason.startswith("Historical comparison"):
        return False
    return qualified or _is_failed_status(row.get("reported_status", row.get("status")))


def _attempt_type_scope(row: dict) -> Optional[str]:
    """Treat only an explicitly untyped no-launch receipt as type-neutral."""
    if row.get("type_recorded") is False and row.get("attempt_state") == "not_launched":
        return None
    return row["type"]


def _intended_workload(row: dict) -> tuple[Optional[int], Optional[int], Optional[str]]:
    world_size = row.get("requested_world_size")
    if world_size is None:
        world_size = row.get("measured_world_size")
    local_world_size = row.get("requested_local_world_size")
    requested_nodes = row.get("requested_nodes")
    nodes = str(requested_nodes).strip() if requested_nodes is not None else None
    return world_size, local_world_size, nodes


def _same_intended_workload(left: dict, right: dict) -> bool:
    left_world, left_local, left_nodes = _intended_workload(left)
    right_world, right_local, right_nodes = _intended_workload(right)
    if (left_world is None) != (right_world is None):
        unsized = left if left_world is None else right
        return unsized.get("attempt_state") == "not_launched"
    if left_world is not None and left_world != right_world:
        return False
    if left_local is not None and right_local is not None and left_local != right_local:
        return False
    if left_nodes is not None and right_nodes is not None and left_nodes != right_nodes:
        return False
    return True


def _attributed_outcome_detail(row: dict) -> dict:
    fields = (
        "run_id",
        "source_file",
        "source_timestamp",
        "hardware_key",
        "validity_profile",
        "skip_reason",
        "requested_local_world_size",
        "requested_nodes",
        "requested_world_size",
        "measured_world_size",
        "run_hardware_inventory",
        "execution_filters",
        "baseline_device",
        "comparison_unavailable_reason",
        "informational",
    )
    return {
        "status": row.get("reported_status", row.get("status", "unknown")),
        **{field: row[field] for field in fields if row.get(field) is not None},
    }


def _source_timestamp(data: dict, path: Path, *, attempt: bool = False) -> tuple[float, str]:
    field = "attempt_timestamp" if attempt else "timestamp"
    timestamp = data.get(field)
    if not attempt and (timestamp is None or timestamp == ""):
        modified = path.stat().st_mtime
        return modified, datetime.fromtimestamp(modified).isoformat()
    if not isinstance(timestamp, str):
        raise ValueError(f"Invalid {field} in benchmark results {path}")
    try:
        iso_timestamp = f"{timestamp[:-1]}+00:00" if timestamp.endswith("Z") else timestamp
        parsed = datetime.fromisoformat(iso_timestamp)
        if attempt and parsed.utcoffset() is None:
            raise ValueError("A benchmark attempt timestamp requires a UTC offset")
        return parsed.timestamp(), timestamp
    except ValueError as exc:
        raise ValueError(f"Invalid {field} in benchmark results {path}: {timestamp!r}") from exc


def _object(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _recorded_validity_profile(value: Any) -> Optional[str]:
    profile = value.strip().lower() if isinstance(value, str) else None
    return profile if profile in {"strict", "portable"} else None


def _recorded_hardware_key(value: Any) -> Optional[str]:
    if not isinstance(value, str):
        return None
    key = _slugify(value).removeprefix("nvidia_")
    return key if key and key not in {"unknown", "unavailable"} else None


def _recorded_hardware_inventory(value: Any) -> Optional[dict]:
    """Retain visible hardware evidence without attributing it to the measured target."""
    inventory = _object(value)
    count = inventory.get("visible_cuda_device_count")
    models = inventory.get("visible_cuda_models")
    if type(count) is not int or count < 0 or not isinstance(models, list) or len(models) != count:
        return None
    return {
        "visible_cuda_device_count": count,
        "visible_cuda_models": [model if _recorded_hardware_key(model) is not None else None for model in models],
    }


def _recorded_execution_filters(value: Any) -> Optional[dict]:
    """Retain explicit Python and CUDA selection without inventing historic defaults."""
    filters = _object(value)
    only_cuda = filters.get("only_cuda")
    only_python = filters.get("only_python")
    if type(only_cuda) is not bool or type(only_python) is not bool:
        return None
    if only_cuda and only_python:
        return None
    return {"only_cuda": only_cuda, "only_python": only_python}


def _unattributed_attempt_scope(row: dict) -> tuple:
    inventory = row.get("hardware_inventory")
    models = None if inventory is None else tuple(sorted(
        _recorded_hardware_key(model) or "" for model in inventory["visible_cuda_models"]
    ))
    filters = _recorded_execution_filters(row.get("execution_filters"))
    filter_scope = None if filters is None else (filters["only_cuda"], filters["only_python"])
    return (*_intended_workload(row), models, filter_scope)


def _inventory_allows_outcome(attempt: dict, attributed: dict) -> bool:
    attempt_filters = attempt.get("execution_filters")
    if attempt_filters is not None and attempt_filters != attributed.get("execution_filters"):
        return False
    inventory = attempt.get("hardware_inventory")
    if inventory is None:
        return True
    attributed_inventory = attributed.get("run_hardware_inventory")
    if attributed_inventory is not None and attributed_inventory != inventory:
        return False
    if attempt.get("attempt_state") == "not_launched" and attributed_inventory is None:
        return False
    hardware_key = attributed["hardware_key"]
    models = inventory["visible_cuda_models"]
    if hardware_key == "cpu":
        return not models
    count, separator, model = hardware_key.partition("x_")
    if not separator or not count.isdigit():
        count, model = "1", hardware_key
    device_count = int(count)
    local_size = attempt.get("requested_local_world_size") or attributed.get("requested_local_world_size")
    required = min(local_size, device_count) if local_size is not None else device_count
    possible = sum(value is None or _recorded_hardware_key(value) == model for value in models)
    return possible >= required


def _run_start_profile(source: Path, run_dir: Path, run_id: Optional[str]) -> Optional[str]:
    if run_id is None:
        return None
    for path in (run_dir / "logs" / "benchmark_events.jsonl", source.parent / "benchmark_events.jsonl"):
        try:
            with path.open(encoding="utf-8") as events:
                for line in events:
                    try:
                        event = _object(json.loads(line))
                    except ValueError:
                        continue
                    if event.get("event_type") == "run_start" and event.get("run_id") == run_id:
                        return _recorded_validity_profile(event.get("validity_profile"))
        except (OSError, UnicodeError):
            continue
    return None


def _recorded_baseline_manifests(data: dict, run_dir: Path, run_id: Optional[str]) -> dict[str, list[dict]]:
    manifests: dict[str, list[dict]] = {}

    def add(entries: Any) -> None:
        if not isinstance(entries, list):
            return
        for entry in entries:
            entry = _object(entry)
            label = entry.get("target_label")
            if isinstance(label, str) and entry.get("variant") == "baseline":
                manifests.setdefault(label, []).append(entry)

    chapters = data.get("results")
    if isinstance(chapters, list):
        for chapter in chapters:
            add(_object(chapter).get("manifests"))
    if run_id is not None and not manifests:
        try:
            manifest = read_benchmark_json(run_dir / "manifest.json")
        except (OSError, ValueError):
            return manifests
        if manifest.get("run_id") == run_id:
            add(manifest.get("manifests"))
    return manifests


def _reported_cohort(
    data: dict, bench: dict, manifests: list[dict], run_start_profile: Optional[str]
) -> tuple[Optional[str], Optional[str], Optional[str], bool]:
    records = (data, bench)
    hardware_keys = {
        key for record in records
        if (key := _recorded_hardware_key(record.get("hardware_key"))) is not None
    }
    target_hardware_keys = set()
    if (key := _recorded_hardware_key(bench.get("hardware_key"))) is not None:
        target_hardware_keys.add(key)
    profiles = {
        profile for record in records
        if (profile := _recorded_validity_profile(record.get("validity_profile"))) is not None
    }
    if run_start_profile is not None:
        profiles.add(run_start_profile)

    baseline_file = bench.get("baseline_file")
    expected_suffix = ".cu" if bench.get("type") == "cuda" else ".py"
    model_keys = set()
    for entry in manifests:
        filename = entry.get("file")
        if isinstance(baseline_file, str) and baseline_file:
            if not isinstance(filename, str) or Path(filename).name != Path(baseline_file).name:
                continue
        elif isinstance(filename, str) and Path(filename).suffix in {".py", ".cu"}:
            if Path(filename).suffix != expected_suffix:
                continue
        measurement = _object(entry.get("manifest"))
        config = _object(measurement.get("config"))
        hardware = _object(measurement.get("hardware"))
        if (profile := _recorded_validity_profile(config.get("validity_profile"))) is not None:
            profiles.add(profile)
        if (key := _recorded_hardware_key(hardware.get("hardware_key"))) is not None:
            hardware_keys.add(key)
            target_hardware_keys.add(key)
        model = None
        single_gpu = not (
            config.get("multi_gpu_required")
            or (config.get("launch_via") == "torchrun" and config.get("nproc_per_node") != 1)
            or any(
                type(config.get(field)) is int and config[field] > 1
                for field in ("minimum_visible_gpus", "required_world_size", "nproc_per_node")
            )
        )
        if config.get("device") == "cpu":
            model = "cpu"
        elif single_gpu:
            model = _recorded_hardware_key(hardware.get("gpu_model"))
        if model is not None:
            model_keys.add(model)
            target_hardware_keys.add(model)

    keys = model_keys if "cpu" in model_keys else hardware_keys or model_keys
    hardware_key = next(iter(keys)) if len(keys) == 1 else None
    target_hardware_supported = hardware_key in target_hardware_keys
    if "hardware_key" in bench or isinstance(bench.get("baseline_device"), str):
        # A per-target hardware record can explicitly be unknown. The run
        # header or initial manifest can describe a different device.
        hardware_key = _recorded_hardware_key(bench.get("hardware_key"))
        target_hardware_supported = hardware_key is not None
    attribution_error = bench.get("hardware_attribution_error")
    optimizations = bench.get("optimizations", [])
    transfer = has_transfer_device_receipts(bench, optimizations)
    if transfer or is_torchrun_result(bench) or any(is_torchrun_result(opt) for opt in optimizations):
        succeeded = has_success_status(bench.get("status"))
        variants = measured_optimizations(bench) if succeeded else optimizations
        if transfer:
            if not succeeded:
                variants = [opt for opt in variants if "transfer_cuda_devices" in opt]
            observed, error = verified_transfer_hardware_cohort(bench, variants, require_optimizations=succeeded)
        else:
            observed, error, _ = verified_torchrun_hardware_cohort(bench, variants, require_optimizations=succeeded)
        if error or observed != hardware_key:
            hardware_key = None
            target_hardware_supported = False
            attribution_error = (
                attribution_error or error or "The benchmark hardware key disagrees with its measured devices"
            )
        elif observed is not None:
            target_hardware_supported = True
    validity_profile = next(iter(profiles)) if len(profiles) == 1 else None
    return hardware_key, validity_profile, attribution_error, target_hardware_supported


def _cohort_key(row: dict) -> tuple[Optional[str], Optional[str]]:
    return row.get("hardware_key"), row.get("validity_profile")


def _cohort_fields(row: dict) -> dict:
    return {
        field: row[field]
        for field in ("hardware_key", "validity_profile")
        if row.get(field) is not None
    }


def _summarize_outcomes(outcomes: list[dict], benchmarks: list[dict]) -> dict:
    speedups = [row["speedup"] for row in benchmarks]
    memory = [row for row in benchmarks if row["optimization_goal"] == "memory"]
    failed_regression = sum(row["status"] == "failed_regression" for row in outcomes)
    return {
        "total_benchmarks": len(outcomes),
        "avg_speedup": sum(speedups) / len(speedups) if speedups else 0,
        "max_speedup": max(speedups, default=0),
        "min_speedup": min(speedups, default=0),
        "successful": len(benchmarks),
        "failed": sum(row["status"].startswith("failed") for row in outcomes) - failed_regression,
        "failed_regression": failed_regression,
        "skipped": sum(row["status"].startswith("skipped") for row in outcomes),
        "qualified": len(benchmarks),
        "memory_optimizations": len(memory),
        "speed_optimizations": len(benchmarks) - len(memory),
        "best_memory_savings_pct": max(
            (row["memory_savings_pct"] for row in memory if row["memory_savings_pct"] is not None),
            default=0,
        ),
    }


def _newer_unattributed_attempt(row: dict) -> dict:
    fields = (
        "run_id",
        "source_file",
        "source_timestamp",
        "error",
        "hardware_attribution_error",
        "history_reason",
        "requested_local_world_size",
        "requested_nodes",
        "requested_world_size",
        "measured_world_size",
        "hardware_inventory",
        "attempt_state",
        "execution_filters",
    )
    detail = {
        "status": row.get("reported_status", row.get("status", "unknown")),
        "hardware_label": "hardware unknown",
        **{field: row[field] for field in fields if row.get(field) is not None},
    }
    if row.get("attempt_state") == "not_launched":
        detail["retirement_policy"] = "matching_attributed_outcome"
    elif _intended_workload(row)[0] is None:
        detail["retirement_policy"] = "requires_recorded_workload"
    else:
        detail["retirement_policy"] = "matching_recorded_workload"
    return detail


def _unattributed_attempt_detail(
    row: dict,
    *,
    recency: str,
    superseded_by: Optional[dict] = None,
    superseded_reason: Optional[str] = None,
) -> dict:
    detail = {
        "benchmark": f"{row['chapter']}:{row['name']}",
        "chapter": row["chapter"],
        "name": row["name"],
        "type": row["type"],
        "type_recorded": row.get("type_recorded", True),
        "recency": recency,
        **(
            {"validity_profile": row["validity_profile"]}
            if row.get("validity_profile") is not None
            else {}
        ),
        **_newer_unattributed_attempt(row),
    }
    if superseded_by is not None:
        detail["superseded_by"] = superseded_by
    if superseded_reason is not None:
        detail["superseded_reason"] = superseded_reason
    return detail


def benchmark_triage_fields(data: dict) -> dict:
    """Expose the same attempt history and incomplete runs across reporting entry points."""
    def format_attempt(attempt: dict, detail_field: str) -> dict:
        return {
            "benchmark": attempt["benchmark"],
            "hardware_key": None,
            "hardware_label": "hardware unknown",
            "validity_profile": attempt.get("validity_profile"),
            "recency": attempt.get("recency", "current"),
            detail_field: {
                key: value for key, value in attempt.items()
                if key not in {
                    "benchmark",
                    "chapter",
                    "name",
                    "type",
                    "type_recorded",
                    "validity_profile",
                    "recency",
                }
            },
        }

    current = data.get("unattributed_attempts", [])
    newer = data.get("newer_unattributed_attempts", [])
    return {
        "unattributed_attempts": current,
        "hardware_unknown_attempts": [format_attempt(row, "hardware_unknown_attempt") for row in current],
        "newer_unattributed_attempts": [format_attempt(row, "newer_unattributed_attempt") for row in newer],
        "unattributed_attempt_history": data.get("unattributed_attempt_history", []),
        "unattributed_history": [
            {
                "benchmark": f"{row['chapter']}:{row['name']}",
                **_newer_unattributed_attempt(row),
                **{
                    key: row[key] for key in ("validity_profile", "recorded_hardware_key")
                    if row.get(key) is not None
                },
            }
            for row in data.get("unattributed_history", [])
        ],
        "unattributed_failures": data.get("unattributed_failures", []),
        "incomplete_runs": data.get("incomplete_runs", []),
        "incomplete_run_history": data.get("incomplete_run_history", []),
    }


def _incomplete_run_scopes(run: dict) -> list[tuple[str, Optional[str]]]:
    """Read current and historical incomplete receipts into canonical target scopes."""
    receipt_key = "suite_timeout" if run.get("status") == "timed_out" else "suite_interruption"
    receipt = run.get(receipt_key)
    if not isinstance(receipt, dict):
        return []

    scopes: list[tuple[str, Optional[str]]] = []

    def add(chapter: object, example: object = None) -> None:
        if not isinstance(chapter, str) or not chapter.strip():
            return
        canonical_chapter = normalize_target_label(chapter.strip())
        normalized_example = example.strip() if isinstance(example, str) and example.strip() else None
        scope = (canonical_chapter, normalized_example)
        if scope not in scopes:
            scopes.append(scope)

    interrupted = receipt.get("interrupted")
    interrupted_chapter = None
    if isinstance(interrupted, dict):
        interrupted_chapter = interrupted.get("chapter")
        interrupted_example = interrupted.get("example")
        if isinstance(interrupted_example, str) and interrupted_example.strip():
            add(interrupted_chapter, interrupted_example)
        elif interrupted.get("scope") == "chapter":
            add(interrupted_chapter)

    not_run = receipt.get("not_run", [])
    if isinstance(not_run, list):
        for group in not_run:
            if not isinstance(group, dict):
                continue
            examples = group.get("examples")
            chapter_scope = group.get("scope") == "chapter" or examples is None or examples == []
            if chapter_scope:
                add(group.get("chapter"))
                continue
            if not isinstance(examples, list):
                continue
            for example in examples:
                add(group.get("chapter"), example)
    return scopes


def _incomplete_scope_label(scope: tuple[str, Optional[str]]) -> str:
    chapter, example = scope
    return f"{chapter}:{example}" if example is not None else f"{chapter}:*"


def _incomplete_run_detail(run: dict) -> dict:
    fields = (
        "validity_profile",
        "hardware_inventory",
        "execution_filters",
    )
    return {
        "status": run.get("status"),
        "run_id": run.get("run_id"),
        "source_file": run.get("source_file"),
        "source_timestamp": run.get("source_timestamp"),
        **{field: run[field] for field in fields if run.get(field) is not None},
    }


def _same_incomplete_run_cohort(left: dict, right: dict) -> bool:
    """Match only explicitly recorded run cohorts."""
    left_profile = left.get("validity_profile")
    right_profile = right.get("validity_profile")
    if left_profile is None or right_profile is None or left_profile != right_profile:
        return False
    left_inventory = left.get("hardware_inventory")
    right_inventory = right.get("hardware_inventory")
    if left_inventory is None or right_inventory is None or left_inventory != right_inventory:
        return False
    left_filters = left.get("execution_filters")
    right_filters = right.get("execution_filters")
    return left_filters is not None and left_filters == right_filters


def _has_recorded_incomplete_cohort(run: dict) -> bool:
    return all(
        run.get(field) is not None
        for field in ("validity_profile", "hardware_inventory", "execution_filters")
    )


def _incomplete_retirement_policy(
    run: dict,
    scopes: list[tuple[str, Optional[str]]],
) -> str:
    has_scope = bool(scopes)
    has_cohort = _has_recorded_incomplete_cohort(run)
    if has_scope and has_cohort:
        return "matching_recorded_cohort_outcome"
    if not has_scope and not has_cohort:
        return "manual_review_missing_scope_and_cohort"
    if not has_scope:
        return "manual_review_missing_scope"
    return "manual_review_missing_cohort"


def _is_terminal_skip_outcome(outcome: dict) -> bool:
    status = str(outcome.get("reported_status", outcome.get("status")) or "").strip().lower()
    if status.startswith("skipped_hardware"):
        return True
    skip_reason = outcome.get("skip_reason")
    return (
        (status == "skip" or status == "skipped")
        and isinstance(skip_reason, str)
        and bool(skip_reason.strip())
    )


def _is_terminal_comparison_unavailable(outcome: dict) -> bool:
    status = str(outcome.get("reported_status", outcome.get("status")) or "").strip().lower()
    reason = outcome.get("comparison_unavailable_reason")
    return (
        status == "comparison_unavailable"
        and isinstance(reason, str)
        and bool(reason.strip())
    )


def _is_terminal_executed_failure(outcome: dict) -> bool:
    """Accept only a failed attempt with an explicit pre-setup device binding."""
    status = outcome.get("reported_status", outcome.get("status"))
    if not _is_failed_status(status) or outcome.get("attempt_state") == "not_launched":
        return False
    baseline_device = outcome.get("baseline_device")
    return isinstance(baseline_device, str) and bool(baseline_device.strip())


def _incomplete_run_allows_outcome(incomplete_run: dict, outcome: dict) -> bool:
    """Require the recorded profile, inventory, and execution filters to match."""
    if incomplete_run.get("validity_profile") != outcome.get("validity_profile"):
        return False
    if incomplete_run.get("execution_filters") != outcome.get("execution_filters"):
        return False
    inventory = incomplete_run.get("hardware_inventory")
    if inventory is None or outcome.get("run_hardware_inventory") != inventory:
        return False
    if outcome.get("hardware_key") is None:
        return (
            _is_terminal_skip_outcome(outcome)
            or _is_terminal_comparison_unavailable(outcome)
            or _is_terminal_executed_failure(outcome)
        )
    return _inventory_allows_outcome(incomplete_run, outcome)


def load_benchmark_data(data_file: Optional[Path] = None, bench_roots: Optional[List[Path]] = None) -> dict:
    """Select current results by cohort and retain measurement history and diagnostics."""
    if data_file is not None:
        paths = [Path(data_file)]
    else:
        if bench_roots is None:
            bench_roots = get_bench_roots(repo_root=CODE_ROOT)
        paths = []
        for root in bench_roots:
            paths.extend(sorted((root / "artifacts").rglob("benchmark_test_results.json")))
            default_path = root / "benchmark_test_results.json"
            if default_path.exists():
                paths.append(default_path)

    selected: Dict[tuple, tuple[float, dict]] = {}
    latest_rejected: Dict[tuple, tuple[float, dict]] = {}
    unattributed_attempt_events: Dict[tuple, List[tuple[float, dict]]] = defaultdict(list)
    attributed_events: Dict[tuple, List[tuple[float, dict]]] = defaultdict(list)
    unattributed_outcomes = []
    diagnostics = []
    incomplete_run_events: list[tuple[float, dict]] = []
    result_events_by_target: Dict[tuple[str, str], List[tuple[float, dict]]] = defaultdict(list)
    chapter_completion_events: Dict[str, List[tuple[float, dict]]] = defaultdict(list)
    ingest_errors: List[dict] = []
    latest = (float("-inf"), "")
    for path in dict.fromkeys(paths):
        try:
            data = read_benchmark_json(path)
            timestamp = _source_timestamp(data, path)
            hardware_inventory = _recorded_hardware_inventory(data.get("hardware_inventory"))
            validity_profile = _recorded_validity_profile(data.get("validity_profile"))
            execution_filters = _recorded_execution_filters(data.get("execution_filters"))
            run_id = data.get("run_id")
            if run_id is not None and (not isinstance(run_id, str) or not run_id.strip()):
                raise ValueError(f"Invalid run_id in benchmark results {path}")
            status = data.get("status")
            if status in ("timed_out", "interrupted"):
                receipt_key = "suite_timeout" if status == "timed_out" else "suite_interruption"
                incomplete_run_events.append((timestamp[0], {
                    "run_id": run_id,
                    "source_file": str(path),
                    "source_timestamp": timestamp[1],
                    "status": status,
                    receipt_key: _object(data.get(receipt_key)),
                    **(
                        {"validity_profile": validity_profile}
                        if validity_profile is not None
                        else {}
                    ),
                    **(
                        {"hardware_inventory": hardware_inventory}
                        if hardware_inventory is not None
                        else {}
                    ),
                    **(
                        {"execution_filters": execution_filters}
                        if execution_filters is not None
                        else {}
                    ),
                }))
            for chapter_result in data.get("results", []):
                if not isinstance(chapter_result, dict):
                    continue
                chapter_name = chapter_result.get("chapter")
                execution_scope = chapter_result.get("execution_scope")
                if (
                    chapter_result.get("status") != "completed"
                    or not isinstance(chapter_name, str)
                    or not isinstance(execution_scope, dict)
                    or execution_scope.get("scope") != "chapter"
                ):
                    continue
                chapter_completion_events[normalize_target_label(chapter_name)].append((
                    timestamp[0],
                    {
                        "status": "completed",
                        "run_id": run_id,
                        "source_file": str(path),
                        "source_timestamp": timestamp[1],
                        "scope": "chapter",
                        **(
                            {"validity_profile": validity_profile}
                            if validity_profile is not None
                            else {}
                        ),
                        **(
                            {"hardware_inventory": hardware_inventory}
                            if hardware_inventory is not None
                            else {}
                        ),
                        **(
                            {"execution_filters": execution_filters}
                            if execution_filters is not None
                            else {}
                        ),
                    },
                ))
            run_dir = path.parent.parent if path.parent.name == "results" else path.parent
            manifests = _recorded_baseline_manifests(data, run_dir, run_id)
            run_start_profile = _run_start_profile(path, run_dir, run_id)
            for chapter, bench in iter_benchmark_rows(
                data, path, errors=ingest_errors if data_file is None else None
            ):
                try:
                    attempt_timestamp = (
                        _source_timestamp(bench, path, attempt=True) if "attempt_timestamp" in bench else timestamp
                    )
                    canonical_chapter = normalize_target_label(chapter)
                    row = _normalize_benchmark(
                        canonical_chapter,
                        bench,
                        source=path,
                        run_id=run_id,
                        timestamp=attempt_timestamp[1],
                    )
                    if execution_filters is not None:
                        row["execution_filters"] = execution_filters
                    if hardware_inventory is not None:
                        row["run_hardware_inventory"] = hardware_inventory
                except ValueError as exc:
                    if data_file is not None:
                        raise
                    ingest_errors.append({"source_file": str(path), "error": str(exc)})
                    continue

                manifest_entries = list(
                    manifests.get(f"{canonical_chapter}:{row['name']}", [])
                )
                if canonical_chapter != chapter:
                    manifest_entries.extend(manifests.get(f"{chapter}:{row['name']}", []))
                (
                    hardware_key,
                    validity_profile,
                    attribution_error,
                    target_hardware_supported,
                ) = _reported_cohort(
                    data,
                    bench,
                    manifest_entries,
                    run_start_profile,
                )
                history_reason = _comparison_history_reason(
                    bench,
                    bench.get("optimizations", []),
                    row,
                    target_hardware_supported=target_hardware_supported,
                    attribution_error=attribution_error,
                )
                if history_reason is not None:
                    row["evidence_scope"] = "unattributed_history"
                    row["history_reason"] = history_reason
                    if history_reason.startswith("Historical comparison"):
                        recorded_hardware_key = _recorded_hardware_key(
                            bench.get("hardware_key")
                        )
                        if recorded_hardware_key is not None:
                            row["recorded_hardware_key"] = recorded_hardware_key
                    if isinstance(bench.get("status"), str):
                        row["reported_status"] = bench["status"].strip().lower()
                    row["error"] = bench.get("error") or row.get("error") or history_reason
                if row.get("evidence_scope") == "unattributed_history":
                    hardware_key = None
                if hardware_key is not None:
                    row["hardware_key"] = hardware_key
                    scope = bench.get("hardware_attribution_scope")
                    if scope in ("measured_baseline", "selected_baseline"):
                        row["hardware_attribution_scope"] = scope
                if validity_profile is not None:
                    row["validity_profile"] = validity_profile
                result_event = (attempt_timestamp[0], row)
                result_events_by_target[(row["chapter"], row["name"])].append(result_event)
                qualified = is_qualified_benchmark(row)
                if (
                    hardware_key is not None
                    and validity_profile is not None
                    and (qualified or _is_failed_status(row.get("status")))
                ):
                    event_key = (
                        row["chapter"],
                        row["name"],
                        row["type"],
                        validity_profile,
                    )
                    attributed_events[event_key].append((attempt_timestamp[0], row))
                if hardware_key is None or validity_profile is None:
                    row["evidence_scope"] = "unattributed_history"
                    if hardware_inventory is not None:
                        row["hardware_inventory"] = hardware_inventory
                    if isinstance(attribution_error, str) and attribution_error:
                        row["hardware_attribution_error"] = attribution_error
                    if qualified:
                        row["reported_status"] = row["status"]
                        row["status"] = "unattributed"
                        reason = "Verified measurement lacks a complete hardware and validity cohort"
                        details = [reason, row.get("error"), attribution_error]
                        row["error"] = ". ".join(detail for detail in details if isinstance(detail, str) and detail)
                    diagnostics.append(row)
                    unattributed_outcomes.append(row)
                    if _is_unattributed_attempt(row, qualified=qualified):
                        target_key = (
                            row["chapter"], row["name"], _attempt_type_scope(row), validity_profile,
                        )
                        unattributed_attempt_events[target_key].append((attempt_timestamp[0], row))
                    continue
                key = (row["chapter"], row["name"], row["type"], hardware_key, validity_profile)
                if qualified:
                    destination = selected
                else:
                    diagnostics.append(row)
                    destination = latest_rejected
                previous = destination.get(key)
                if previous is None or attempt_timestamp[0] >= previous[0]:
                    destination[key] = (attempt_timestamp[0], row)
        except (OSError, ValueError) as exc:
            if data_file is not None:
                raise
            ingest_errors.append({"source_file": str(path), "error": str(exc)})
            continue

        latest = max(latest, timestamp)

    incomplete_scope_events: Dict[
        tuple[str, Optional[str]], List[tuple[float, dict]]
    ] = defaultdict(list)
    for incomplete_timestamp, incomplete_run in incomplete_run_events:
        detail = _incomplete_run_detail(incomplete_run)
        for scope in _incomplete_run_scopes(incomplete_run):
            incomplete_scope_events[scope].append((incomplete_timestamp, detail))

    incomplete_runs = []
    incomplete_run_history = []

    def incomplete_event_order(event: tuple[float, dict]) -> tuple:
        return (
            event[0],
            str(event[1].get("run_id") or ""),
            str(event[1].get("source_file") or ""),
        )

    for incomplete_timestamp, incomplete_run in sorted(
        incomplete_run_events,
        key=lambda event: incomplete_event_order((event[0], _incomplete_run_detail(event[1]))),
    ):
        scopes = _incomplete_run_scopes(incomplete_run)
        remaining_scopes = []
        superseded_scopes = []
        superseding_events: list[tuple[float, dict]] = []
        for scope in scopes:
            chapter, example = scope
            if example is None:
                candidates = [
                    event
                    for event in chapter_completion_events.get(chapter, [])
                    if event[0] > incomplete_timestamp
                    and _same_incomplete_run_cohort(incomplete_run, event[1])
                ]
                candidates.extend(
                    event
                    for event in incomplete_scope_events.get((chapter, None), [])
                    if event[0] > incomplete_timestamp
                    and _same_incomplete_run_cohort(incomplete_run, event[1])
                )
            else:
                candidates = [
                    (event_timestamp, _attributed_outcome_detail(row))
                    for event_timestamp, row in result_events_by_target.get((chapter, example), [])
                    if event_timestamp > incomplete_timestamp
                    and _incomplete_run_allows_outcome(incomplete_run, row)
                ]
                candidates.extend(
                    event
                    for key in (scope, (chapter, None))
                    for event in incomplete_scope_events.get(key, [])
                    if event[0] > incomplete_timestamp
                    and _same_incomplete_run_cohort(incomplete_run, event[1])
                )
            if candidates:
                superseded_scopes.append(_incomplete_scope_label(scope))
                superseding_events.append(max(candidates, key=incomplete_event_order))
            else:
                remaining_scopes.append(_incomplete_scope_label(scope))

        superseded = bool(scopes) and not remaining_scopes
        history_entry = {
            **incomplete_run,
            "recency": "superseded" if superseded else "current",
            "target_scopes": [_incomplete_scope_label(scope) for scope in scopes],
            "remaining_targets": remaining_scopes,
            "superseded_targets": superseded_scopes,
            "retirement_policy": _incomplete_retirement_policy(incomplete_run, scopes),
        }
        if superseded:
            history_entry["superseded_by"] = max(
                superseding_events,
                key=incomplete_event_order,
            )[1]
        else:
            incomplete_runs.append(history_entry)
        incomplete_run_history.append(history_entry)

    latest_outcomes = {key: row for key, (_, row) in selected.items()}
    superseded_benchmarks = []
    for key, (timestamp, rejected) in latest_rejected.items():
        qualified = selected.get(key)
        if qualified is None:
            latest_outcomes[key] = rejected
        elif timestamp > qualified[0]:
            latest_outcomes[key] = rejected
            fields = ("status", "error", "run_id", "source_file", "source_timestamp", "hardware_attribution_scope")
            superseded_benchmarks.append({
                **qualified[1],
                "newer_diagnostic": {name: rejected[name] for name in fields if name in rejected},
            })

    unattributed_attempt_history = []
    current_unattributed_rows: Dict[tuple, List[tuple[float, dict]]] = defaultdict(list)
    current_attempt_details: Dict[int, dict] = {}

    def event_order(event: tuple[float, dict]) -> tuple:
        return (event[0], str(event[1].get("run_id") or ""), str(event[1].get("source_file") or ""))

    def attributed_target_events(target_key: tuple) -> list[tuple[float, dict]]:
        if target_key[2] is not None:
            return attributed_events.get(target_key, [])
        chapter, name, _, profile = target_key
        return [
            event
            for (event_chapter, event_name, _event_type, event_profile), events
            in attributed_events.items()
            if event_chapter == chapter and event_name == name and event_profile == profile
            for event in events
        ]

    for target_key, attempt_events in sorted(
        unattributed_attempt_events.items(),
        key=lambda item: (
            item[0][0],
            item[0][1],
            item[0][2] or "",
            item[0][3] or "",
        ),
    ):
        ordered_attempts = sorted(attempt_events, key=event_order)
        latest_by_scope = {
            _unattributed_attempt_scope(row): row for _, row in ordered_attempts
        }
        for attempt_timestamp, attempt_row in ordered_attempts:
            latest_attempt = latest_by_scope[_unattributed_attempt_scope(attempt_row)]
            if latest_attempt is not attempt_row:
                detail = _unattributed_attempt_detail(
                    attempt_row,
                    recency="superseded",
                    superseded_by=_newer_unattributed_attempt(latest_attempt),
                    superseded_reason="newer_hardware_unknown_attempt",
                )
            else:
                superseding = max(
                    (
                        event for event in attributed_target_events(target_key)
                        if event[0] > attempt_timestamp
                        and _same_intended_workload(attempt_row, event[1])
                        and _inventory_allows_outcome(attempt_row, event[1])
                    ),
                    key=event_order,
                    default=None,
                )
                if superseding is not None:
                    detail = _unattributed_attempt_detail(
                        attempt_row,
                        recency="superseded",
                        superseded_by=_attributed_outcome_detail(superseding[1]),
                        superseded_reason="newer_attributed_outcome",
                    )
                else:
                    detail = _unattributed_attempt_detail(attempt_row, recency="current")
                    current_unattributed_rows[target_key].append((attempt_timestamp, attempt_row))
                    current_attempt_details[id(attempt_row)] = {
                        key: value for key, value in detail.items() if key != "recency"
                    }
            unattributed_attempt_history.append(detail)

    attached_unattributed_rows = set()
    for key, (qualified_timestamp, qualified) in selected.items():
        if latest_outcomes.get(key) is not qualified:
            continue
        target_key = (key[0], key[1], key[2], key[4])
        wildcard_key = (key[0], key[1], None, key[4])
        attempt = max(
            (
                event
                for event in (
                    *current_unattributed_rows.get(target_key, []),
                    *current_unattributed_rows.get(wildcard_key, []),
                )
                if event[0] > qualified_timestamp
                and _same_intended_workload(event[1], qualified)
                and _inventory_allows_outcome(event[1], qualified)
            ),
            key=event_order,
            default=None,
        )
        if attempt is not None:
            attached_unattributed_rows.add(id(attempt[1]))
            latest_outcomes[key] = {
                **qualified,
                "newer_unattributed_attempt": _newer_unattributed_attempt(attempt[1]),
            }

    current_outcomes = list(latest_outcomes.values())
    unattributed_attempts = list(current_attempt_details.values())
    newer_unattributed_attempts = [
        attempt
        for identity, attempt in current_attempt_details.items()
        if identity in attached_unattributed_rows
    ]
    unattributed_failures = [
        attempt
        for attempt in unattributed_attempts
        if _is_failed_status(attempt["status"])
    ]
    unattributed_status_counts: Dict[str, int] = defaultdict(int)
    for attempt in unattributed_attempts:
        unattributed_status_counts[str(attempt["status"])] += 1
    benchmarks = sorted(
        (row for row in current_outcomes if is_qualified_benchmark(row)),
        key=lambda row: row["speedup"],
        reverse=True,
    )
    outcomes_by_cohort = defaultdict(list)
    qualified_by_cohort = defaultdict(list)
    for row in current_outcomes:
        outcomes_by_cohort[_cohort_key(row)].append(row)
    for row in benchmarks:
        qualified_by_cohort[_cohort_key(row)].append(row)
    summaries_by_cohort = [
        {
            "hardware_key": key[0],
            "validity_profile": key[1],
            **_summarize_outcomes(rows, qualified_by_cohort[key]),
        }
        for key, rows in sorted(outcomes_by_cohort.items())
    ]
    return {
        "timestamp": latest[1] or time.strftime("%Y-%m-%d %H:%M:%S"),
        "benchmarks": benchmarks,
        "superseded_benchmarks": superseded_benchmarks,
        "diagnostics": diagnostics,
        "latest_outcomes": [*current_outcomes, *unattributed_outcomes],
        "current_outcomes": current_outcomes,
        "unattributed_history": unattributed_outcomes,
        "unattributed_attempts": unattributed_attempts,
        "newer_unattributed_attempts": newer_unattributed_attempts,
        "unattributed_attempt_history": unattributed_attempt_history,
        "unattributed_failures": unattributed_failures,
        "incomplete_runs": incomplete_runs,
        "incomplete_run_history": incomplete_run_history,
        "ingest_errors": ingest_errors,
        "aggregated": True,
        "source_count": len(benchmarks),
        "summary": {
            **_summarize_outcomes(current_outcomes, benchmarks),
            "aggregate_scope": "all_attributed_cohorts",
            "by_cohort": summaries_by_cohort,
            "unattributed_history_count": len(unattributed_outcomes),
            "unattributed_attempt_count": len(unattributed_attempts),
            "unattributed_superseded_attempt_count": (
                len(unattributed_attempt_history) - len(unattributed_attempts)
            ),
            "unattributed_failure_count": len(unattributed_failures),
            "unattributed_status_counts": dict(sorted(unattributed_status_counts.items())),
            "incomplete_run_count": len(incomplete_runs),
            "incomplete_run_history_count": len(incomplete_run_history),
            "incomplete_superseded_run_count": (
                len(incomplete_run_history) - len(incomplete_runs)
            ),
            "diagnostic_rows": len(diagnostics),
        },
    }


class PerformanceAnalyzer:
    """Stateless benchmark analysis utilities shared by CLI and server."""

    def __init__(self, data_loader: Optional[Callable[[], dict]] = None):
        self._data_loader = data_loader or load_benchmark_data

    def _load_data(self) -> dict:
        return self._data_loader() or {}

    def _qualified_benchmarks(self) -> List[dict]:
        return [
            row for row in self._load_data().get("benchmarks", [])
            if not row.get("newer_diagnostic")
            and row.get("evidence_scope") != "unattributed_history"
            and is_qualified_benchmark(row)
        ]

    def get_categorized_leaderboards(self) -> dict:
        benchmarks = self._qualified_benchmarks()

        speed_benchmarks = [b for b in benchmarks if b.get("optimization_goal", "speed") == "speed"]
        memory_benchmarks = [b for b in benchmarks if b.get("optimization_goal") == "memory"]
        throughput_benchmarks = [b for b in benchmarks if b.get("optimization_goal") == "throughput"]

        speed_benchmarks.sort(key=lambda x: x.get("speedup", 0), reverse=True)
        memory_benchmarks.sort(key=lambda x: x.get("memory_savings_pct", 0) or 0, reverse=True)
        throughput_benchmarks.sort(key=lambda x: x.get("speedup", 0), reverse=True)

        def format_benchmark(b, category):
            cohort = _cohort_fields(b)
            if category == "memory":
                return {
                    "rank": 0,
                    "name": f"{b.get('chapter')}:{b.get('name')}",
                    "primary_metric": f"-{b.get('memory_savings_pct', 0):.0f}%",
                    "secondary_metric": f"{b.get('speedup', 1):.2f}x speed",
                    "value": b.get("memory_savings_pct", 0) or 0,
                    **cohort,
                }
            return {
                "rank": 0,
                "name": f"{b.get('chapter')}:{b.get('name')}",
                "primary_metric": f"{b.get('speedup', 1):.2f}x",
                "secondary_metric": f"{b.get('memory_savings_pct', 0):.0f}% mem" if b.get("memory_savings_pct") else "",
                "value": b.get("speedup", 1),
                **cohort,
            }

        def format_board(rows, category):
            board = []
            cohort_counts = defaultdict(int)
            for rank, row in enumerate(rows[:10], start=1):
                entry = format_benchmark(row, category)
                entry["rank"] = rank
                key = _cohort_key(row)
                if None not in key:
                    cohort_counts[key] += 1
                    entry["cohort_rank"] = cohort_counts[key]
                board.append(entry)
            return board

        return {
            "leaderboards": {
                "speed": {
                    "title": "🚀 Speed Champions",
                    "metric_label": "Speedup",
                    "entries": format_board(speed_benchmarks, "speed"),
                    "count": len(speed_benchmarks),
                },
                "memory": {
                    "title": "💾 Memory Champions",
                    "metric_label": "Memory Saved",
                    "entries": format_board(memory_benchmarks, "memory"),
                    "count": len(memory_benchmarks),
                },
                "throughput": {
                    "title": "📈 Throughput Champions",
                    "metric_label": "Throughput",
                    "entries": format_board(throughput_benchmarks, "throughput"),
                    "count": len(throughput_benchmarks),
                },
            },
            "summary": {
                "speed_count": len(speed_benchmarks),
                "memory_count": len(memory_benchmarks),
                "throughput_count": len(throughput_benchmarks),
            },
        }

    def get_pareto_frontier(self) -> dict:
        benchmarks = self._qualified_benchmarks()

        points = []
        for b in benchmarks:
            speedup = b.get("speedup", 1.0)
            memory_savings = b.get("memory_savings_pct", 0) or 0
            points.append(
                {
                    "name": f"{b.get('chapter')}:{b.get('name')}",
                    "speedup": speedup,
                    "memory_savings": memory_savings,
                    "goal": b.get("optimization_goal", "speed"),
                    "is_pareto": False,
                    **_cohort_fields(b),
                }
            )

        points_by_cohort = defaultdict(list)
        for point in points:
            points_by_cohort[_cohort_key(point)].append(point)
        for cohort_points in points_by_cohort.values():
            for point in cohort_points:
                point["is_pareto"] = not any(
                    peer["speedup"] >= point["speedup"] and peer["memory_savings"] >= point["memory_savings"]
                    and (peer["speedup"] > point["speedup"] or peer["memory_savings"] > point["memory_savings"])
                    for peer in cohort_points
                )
        pareto_points = [point for point in points if point["is_pareto"]]

        return {
            "pareto_frontier": pareto_points,
            "all_points": points,
            "pareto_count": len(pareto_points),
            "total_count": len(points),
        }

    def get_tradeoff_analysis(self) -> dict:
        benchmarks = self._qualified_benchmarks()

        tradeoffs: List[Dict[str, Any]] = []
        for b in benchmarks:
            speedup = b.get("speedup", 1.0)
            memory_savings = b.get("memory_savings_pct", 0) or 0
            goal = b.get("optimization_goal", "speed")

            if goal == "memory" and memory_savings > 0:
                speed_cost = max(0, 1 - speedup)
                cost_per_percent = (speed_cost * 100) / memory_savings if memory_savings > 0 else 0
                efficiency = memory_savings / (speed_cost * 100 + 1)
                benefit_label = f"-{memory_savings:.0f}% memory"
                cost_label = f"{speed_cost*100:.0f}% slower" if speed_cost > 0 else "No speed loss"
            else:
                speed_gain = max(0, speedup - 1)
                memory_cost = max(0, -memory_savings) if memory_savings else 0
                efficiency = speedup / (memory_cost + 1)
                benefit_label = f"{speedup:.2f}x faster"
                cost_label = f"+{memory_cost:.0f}% memory" if memory_cost > 0 else "No memory increase"
                cost_per_percent = memory_cost / (speed_gain * 100 + 1) if speed_gain > 0 else 0

            tradeoffs.append(
                {
                    "name": f"{b.get('chapter')}:{b.get('name')}",
                    "goal": goal,
                    "speedup": speedup,
                    "memory_savings": memory_savings,
                    "efficiency_score": round(efficiency, 2),
                    "cost_per_percent": round(cost_per_percent, 3),
                    "benefit": benefit_label,
                    "cost": cost_label,
                    **_cohort_fields(b),
                }
            )

        tradeoffs.sort(key=lambda x: x["efficiency_score"], reverse=True)

        return {
            "tradeoffs": tradeoffs,
            "best_efficiency": tradeoffs[0] if tradeoffs else None,
            "memory_specialists": [t for t in tradeoffs if t["goal"] == "memory"][:5],
            "speed_specialists": [t for t in tradeoffs if t["goal"] == "speed"][:5],
        }

    def get_constraint_recommendations(self) -> dict:
        benchmarks = self._qualified_benchmarks()

        scenarios: List[Dict[str, Any]] = []

        memory_opts = sorted(
            [b for b in benchmarks if (b.get("memory_savings_pct") or 0) > 10],
            key=lambda x: x.get("memory_savings_pct", 0),
            reverse=True,
        )
        scenarios.append(
            {
                "name": "Memory Constrained",
                "description": "Need to fit larger models/batches in limited VRAM",
                "icon": "💾",
                "recommendations": [
                    {
                        "name": f"{b.get('chapter')}:{b.get('name')}",
                        "benefit": f"-{b.get('memory_savings_pct', 0):.0f}% memory",
                        "tradeoff": f"{b.get('speedup', 1):.2f}x speed",
                        **_cohort_fields(b),
                    }
                    for b in memory_opts[:3]
                ],
            }
        )

        speed_opts = sorted(
            [b for b in benchmarks if b.get("speedup", 1) > 1.5],
            key=lambda x: x.get("speedup", 1),
            reverse=True,
        )
        scenarios.append(
            {
                "name": "Latency Critical",
                "description": "Need lowest possible inference/training time",
                "icon": "⚡",
                "recommendations": [
                    {
                        "name": f"{b.get('chapter')}:{b.get('name')}",
                        "benefit": f"{b.get('speedup', 1):.2f}x faster",
                        "tradeoff": f"{b.get('memory_savings_pct', 0):.0f}% mem change"
                        if b.get("memory_savings_pct")
                        else "Minimal memory impact",
                        **_cohort_fields(b),
                    }
                    for b in speed_opts[:3]
                ],
            }
        )

        balanced = sorted(
            [b for b in benchmarks if b.get("speedup", 1) >= 1.0 and (b.get("memory_savings_pct", 0) or 0) >= 0],
            key=lambda x: x.get("speedup", 1) + (x.get("memory_savings_pct", 0) or 0) / 50,
            reverse=True,
        )
        scenarios.append(
            {
                "name": "Balanced",
                "description": "Want improvements without significant trade-offs",
                "icon": "⚖️",
                "recommendations": [
                    {
                        "name": f"{b.get('chapter')}:{b.get('name')}",
                        "benefit": f"{b.get('speedup', 1):.2f}x speed",
                        "tradeoff": f"{b.get('memory_savings_pct', 0):.0f}% mem"
                        if b.get("memory_savings_pct")
                        else "Neutral",
                        **_cohort_fields(b),
                    }
                    for b in balanced[:3]
                ],
            }
        )

        training_opts = [b for b in benchmarks if "training" in b.get("name", "").lower()]
        if training_opts:
            scenarios.append(
                {
                    "name": "Large Model Training",
                    "description": "Training models that barely fit in memory",
                    "icon": "🏋️",
                    "recommendations": [
                        {
                            "name": f"{b.get('chapter')}:{b.get('name')}",
                            "benefit": f"-{b.get('memory_savings_pct', 0):.0f}% memory"
                            if b.get("memory_savings_pct", 0) > 0
                            else f"{b.get('speedup', 1):.2f}x speed",
                            "tradeoff": b.get("optimization_goal", "speed"),
                            **_cohort_fields(b),
                        }
                        for b in training_opts[:3]
                    ],
                }
            )

        return {"scenarios": scenarios, "total_benchmarks": len(benchmarks)}

    def get_whatif_recommendations(self, params: dict) -> dict:
        benchmarks = self._qualified_benchmarks()

        max_vram_gb = float(params.get("vram", [999999])[0])
        max_latency_ms = float(params.get("latency", [999999])[0])
        min_throughput = float(params.get("throughput", [0])[0])
        max_memory_gb = float(params.get("memory_budget", [999999])[0])

        matching: List[Dict[str, Any]] = []
        for b in benchmarks:
            opt_mem_gb = (b.get("optimized_memory_mb") or b.get("baseline_memory_mb") or 0) / 1024
            if opt_mem_gb > max_memory_gb or opt_mem_gb > max_vram_gb:
                continue

            opt_latency_ms = b.get("optimized_time_ms")
            if max_latency_ms < 999999 and (
                not _positive_measurement(opt_latency_ms) or opt_latency_ms > max_latency_ms
            ):
                continue

            opt_throughput = (b.get("throughput") or b.get("speedup", 1)) * 1000
            if opt_throughput < min_throughput:
                continue

            matching.append(
                {
                    "name": f"{b.get('chapter')}:{b.get('name')}",
                    "speedup": b.get("speedup", 1.0),
                    "memory_savings_pct": b.get("memory_savings_pct", 0),
                    "latency_ms": opt_latency_ms,
                    "throughput": opt_throughput,
                    **_cohort_fields(b),
                }
            )

        matching.sort(key=lambda x: (x["speedup"], x["memory_savings_pct"]), reverse=True)

        best_for_speed = matching[0] if matching else None
        best_for_memory = (
            max(matching, key=lambda x: x["memory_savings_pct"])
            if matching and any(m.get("memory_savings_pct") for m in matching)
            else None
        )

        return {
            "recommendations": matching[:10],
            "matching_count": len(matching),
            "total_benchmarks": len(benchmarks),
            "constraints": {
                "vram_gb": max_vram_gb if max_vram_gb < 999999 else None,
                "latency_ms": max_latency_ms if max_latency_ms < 999999 else None,
                "min_throughput": min_throughput if min_throughput > 0 else None,
                "memory_budget_gb": max_memory_gb if max_memory_gb < 999999 else None,
            },
            "best_for_speed": best_for_speed,
            "best_for_memory": best_for_memory,
        }

    def get_optimization_stacking(self) -> dict:
        optimization_categories = {
            "memory_format": ["quantization", "fp8", "fp4", "int8", "bf16"],
            "attention": ["flash_attention", "flex_attention", "sdpa", "paged_attention"],
            "parallelism": ["tensor_parallel", "pipeline_parallel", "data_parallel", "fsdp"],
            "caching": ["kv_cache", "cuda_graphs", "compile"],
            "memory_saving": ["checkpointing", "activation_checkpoint", "gradient_checkpoint"],
            "communication": ["nccl", "nvlink", "nvshmem"],
        }

        compatible_pairs = [
            ("flash_attention", "quantization", "High", "5-10x speed + 2-4x memory reduction"),
            ("cuda_graphs", "tensor_cores", "High", "Reduced launch overhead + fast math"),
            ("kv_cache", "quantization", "High", "Compressed cache for longer sequences"),
            ("flash_attention", "tensor_parallel", "High", "Scale attention across GPUs"),
            ("compile", "cuda_graphs", "Medium", "Compiled graphs for best performance"),
            ("fsdp", "bf16", "High", "Sharded training with mixed precision"),
            ("checkpointing", "flash_attention", "Medium", "Memory savings stack"),
        ]

        incompatible_pairs = [
            ("cuda_graphs", "dynamic_shapes", "Graphs require static shapes"),
            ("checkpointing", "cuda_graphs", "Checkpointing needs dynamic execution"),
            ("eager_mode", "compile", "Mutually exclusive execution modes"),
        ]

        return {
            "categories": optimization_categories,
            "compatible_combinations": [
                {"opt1": p[0], "opt2": p[1], "synergy": p[2], "benefit": p[3]} for p in compatible_pairs
            ],
            "incompatible_combinations": [{"opt1": p[0], "opt2": p[1], "reason": p[2]} for p in incompatible_pairs],
            "recommended_stacks": [
                {
                    "name": "Maximum Speed (Inference)",
                    "stack": ["flash_attention", "cuda_graphs", "fp8_quantization", "tensor_cores"],
                    "expected_benefit": "10-50x speedup",
                },
                {
                    "name": "Memory Efficient Training",
                    "stack": ["gradient_checkpointing", "fsdp", "bf16", "flash_attention"],
                    "expected_benefit": "2-4x larger models",
                },
                {
                    "name": "Balanced (Speed + Memory)",
                    "stack": ["flash_attention", "kv_cache_quantization", "compile"],
                    "expected_benefit": "3-5x speed, 30-50% memory reduction",
                },
            ],
        }

    def get_power_efficiency(self) -> dict:
        benchmarks = self._qualified_benchmarks()

        efficiency_data: List[Dict[str, Any]] = []
        for b in benchmarks:
            power_w = b.get("gpu_power") or 0
            speedup = b.get("speedup", 1)
            time_ms = b.get("optimized_time_ms")

            if power_w > 0 and _positive_measurement(time_ms):
                ops_per_watt = speedup / (power_w * time_ms / 1000)
                efficiency_data.append(
                    {
                        "name": f"{b.get('chapter')}:{b.get('name')}",
                        "speedup": speedup,
                        "power_w": power_w,
                        "time_ms": time_ms,
                        "ops_per_watt": round(ops_per_watt, 4),
                        "energy_j": round(power_w * time_ms / 1000, 2),
                        **_cohort_fields(b),
                    }
                )

        efficiency_data.sort(key=lambda x: x["ops_per_watt"], reverse=True)

        return {
            "efficiency_rankings": efficiency_data[:15],
            "most_efficient": efficiency_data[0] if efficiency_data else None,
            "least_efficient": efficiency_data[-1] if efficiency_data else None,
            "avg_power_w": sum(e["power_w"] for e in efficiency_data) / len(efficiency_data) if efficiency_data else 0,
            "total_benchmarks_with_power": len(efficiency_data),
        }

    def get_scaling_analysis(self) -> dict:
        benchmarks = self._qualified_benchmarks()

        scaling_insights = []
        categories: Dict[str, List[Dict[str, Any]]] = {
            "attention": [],
            "matmul": [],
            "memory": [],
            "training": [],
        }

        for b in benchmarks:
            name = b.get("name", "").lower()
            entry = {
                "name": f"{b.get('chapter')}:{b.get('name')}",
                "speedup": b.get("speedup", 1),
                **_cohort_fields(b),
            }

            if "attention" in name or "flash" in name or "sdpa" in name:
                categories["attention"].append(entry)
            if "matmul" in name or "gemm" in name:
                categories["matmul"].append(entry)
            if "memory" in name or "kv" in name or "cache" in name:
                categories["memory"].append(entry)
            if "training" in name or "grad" in name:
                categories["training"].append(entry)

        scaling_recommendations = [
            {
                "factor": "Sequence Length",
                "insight": "Flash Attention scales O(n) vs O(n²) - critical for long sequences",
                "recommendation": "Use Flash Attention for seq_len > 512",
            },
            {
                "factor": "Batch Size",
                "insight": "CUDA Graphs amortize launch overhead - better at larger batches",
                "recommendation": "Use CUDA Graphs for batch_size > 8",
            },
            {
                "factor": "Model Size",
                "insight": "Tensor Parallelism scales linearly with GPU count",
                "recommendation": "Use TP for models > single GPU memory",
            },
            {
                "factor": "Hidden Dimension",
                "insight": "Tensor Cores are most efficient at multiples of 8/16",
                "recommendation": "Pad dimensions to multiples of 16 for Tensor Core utilization",
            },
        ]

        return {
            "categories": {k: sorted(v, key=lambda x: x["speedup"], reverse=True)[:5] for k, v in categories.items()},
            "scaling_recommendations": scaling_recommendations,
            "key_insight": "Optimization impact increases with workload size - small benchmarks may underestimate real-world gains",
        }

    def get_cost_analysis(self, gpu: str = None, custom_rate: float = None) -> dict:
        benchmarks = self._qualified_benchmarks()

        gpu_pricing = {
            "B200": {"hourly": 5.00, "name": "NVIDIA B200", "tflops": 2250},
            "H100": {"hourly": 3.50, "name": "NVIDIA H100", "tflops": 1979},
            "A100": {"hourly": 2.00, "name": "NVIDIA A100", "tflops": 312},
            "L40S": {"hourly": 1.50, "name": "NVIDIA L40S", "tflops": 362},
            "A10G": {"hourly": 1.00, "name": "NVIDIA A10G", "tflops": 125},
            "T4": {"hourly": 0.50, "name": "NVIDIA T4", "tflops": 65},
        }

        selected_gpu = gpu or "B200"
        if custom_rate is not None:
            hourly_rate = custom_rate
        elif selected_gpu in gpu_pricing:
            hourly_rate = gpu_pricing[selected_gpu]["hourly"]
        else:
            hourly_rate = gpu_pricing["B200"]["hourly"]

        cost_analysis: List[Dict[str, Any]] = []
        for b in benchmarks:
            speedup = b.get("speedup", 1)
            if speedup <= 1:
                continue

            baseline_time_ms = b.get("baseline_time_ms")
            optimized_time_ms = b.get("optimized_time_ms")
            if not _positive_measurement(baseline_time_ms) or not _positive_measurement(optimized_time_ms):
                continue

            baseline_ops_per_hour = 3600 * 1000 / baseline_time_ms
            optimized_ops_per_hour = 3600 * 1000 / optimized_time_ms

            baseline_cost_per_m = (hourly_rate / baseline_ops_per_hour) * 1_000_000
            optimized_cost_per_m = (hourly_rate / optimized_ops_per_hour) * 1_000_000
            savings_per_m = baseline_cost_per_m - optimized_cost_per_m
            savings_pct = (savings_per_m / baseline_cost_per_m) * 100 if baseline_cost_per_m > 0 else 0

            cost_analysis.append(
                {
                    "name": f"{b.get('chapter')}:{b.get('name')}",
                    "speedup": speedup,
                    "baseline_cost_per_m": round(baseline_cost_per_m, 4),
                    "optimized_cost_per_m": round(optimized_cost_per_m, 4),
                    "savings_per_m": round(savings_per_m, 4),
                    "savings_pct": round(savings_pct, 1),
                    **_cohort_fields(b),
                }
            )

        cost_analysis.sort(key=lambda x: x["savings_pct"], reverse=True)

        return {
            "gpu_pricing": gpu_pricing,
            "assumed_gpu": selected_gpu,
            "hourly_rate": hourly_rate,
            "available_gpus": list(gpu_pricing.keys()),
            "cost_rankings": cost_analysis[:15],
            "highest_savings": cost_analysis[0] if cost_analysis else None,
            "total_potential_savings": f"Up to {cost_analysis[0]['savings_pct']:.0f}% cost reduction"
            if cost_analysis
            else "N/A",
        }
