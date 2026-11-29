"""Read and validate the cluster evaluation suite artifacts."""

import fcntl
import json
import math
import os
import sys
import tempfile
from pathlib import Path


def _finite_metric(value: object, label: str, *, allow_numeric_string: bool = True) -> float:
    if isinstance(value, bool) or (not allow_numeric_string and isinstance(value, str)):
        raise SystemExit(f"{label} must be a finite JSON number")
    try:
        metric = float(value)
    except (TypeError, ValueError, OverflowError):
        raise SystemExit(f"{label} must be a finite number") from None
    if not math.isfinite(metric):
        raise SystemExit(f"{label} must be a finite number")
    return metric


def _json_integer(value: object, label: str) -> int:
    metric = _finite_metric(value, label, allow_numeric_string=False)
    if not metric.is_integer():
        raise SystemExit(f"{label} must be a JSON integer")
    return int(metric)


def _atomic_write_json(path: Path, payload: object, directory_descriptor: int) -> None:
    mode = (path.stat().st_mode & 0o777) if path.exists() else 0o644
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        try:
            os.fchmod(handle.fileno(), mode)
            json.dump(payload, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
            os.replace(temporary, path)
            os.fsync(directory_descriptor)
        finally:
            temporary.unlink(missing_ok=True)


def record_step(argv: list[str]) -> None:
    path_raw, name, start, end, rc, log_path, cmd = argv
    path = Path(path_raw)
    row = {
        "name": name,
        "start_time": start,
        "end_time": end,
        "exit_code": int(rc),
        "log_path": log_path,
        "command": cmd,
    }
    directory_descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        fcntl.flock(directory_descriptor, fcntl.LOCK_EX)
        if path.exists():
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise SystemExit(
                    f"refusing to replace unreadable suite step ledger {path}: {exc}"
                ) from None
        else:
            payload = []
        if not isinstance(payload, list):
            raise SystemExit(
                f"refusing to replace suite step ledger that is not a JSON list: {path}"
            )
        payload.append(row)
        _atomic_write_json(path, payload, directory_descriptor)
    finally:
        os.close(directory_descriptor)


def step_completed(argv: list[str]) -> None:
    path = Path(argv[0])
    name = argv[1]
    if not path.exists():
        raise SystemExit(1)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        raise SystemExit(1)
    if not isinstance(payload, list):
        raise SystemExit(1)
    for row in payload:
        if not isinstance(row, dict):
            continue
        if row.get("name") != name:
            continue
        try:
            rc = int(row.get("exit_code"))
        except Exception:
            continue
        if rc == 0:
            raise SystemExit(0)
    raise SystemExit(1)


def vllm_step_failure(argv: list[str]) -> None:
    from analysis.vllm_step_contract import summarize_upstream_failure

    suite_steps_path = Path(argv[0])
    step_name = argv[1]
    startup_raw = argv[2]
    startup_path = Path(startup_raw) if startup_raw else None
    try:
        summary = summarize_upstream_failure(suite_steps_path, step_name, startup_path)
    except (OSError, TypeError, ValueError) as exc:
        print(
            f"unable to inspect upstream vLLM step {step_name}: {exc}",
            file=sys.stderr,
        )
        raise SystemExit(2) from None
    if summary.get("has_failure"):
        print(summary.get("message") or step_name)
        raise SystemExit(0)
    # The shell requires this sentinel before interpreting exit 1 as no failure.
    # Generic Python failures also use exit 1 but do not emit the sentinel.
    print("NO_UPSTREAM_VLLM_FAILURE")
    raise SystemExit(1)


def fio_repeat_stability(argv: list[str]) -> None:
    payload = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    summary = payload.get("summary") or {}
    repeats = int(payload.get("repeats") or 0)
    if repeats <= 0:
        raise SystemExit("fio stability repeats is not positive")
    variations = {}
    for key in ("seq_read_bw_cv_pct", "seq_write_bw_cv_pct"):
        value = summary.get(key)
        if value is None:
            raise SystemExit(f"fio stability missing {key}")
        variation = _finite_metric(value, f"fio stability {key}")
        if variation < 0:
            raise SystemExit(f"fio stability {key} is negative")
        variations[key] = variation
    max_cv_arg = (argv[1] or "").strip()
    if max_cv_arg:
        max_cv = _finite_metric(max_cv_arg, "fio stability maximum CV")
        for key, variation in variations.items():
            if variation > max_cv:
                raise SystemExit(f"fio stability {key}={summary.get(key)} exceeds threshold {max_cv}")


def quick_friction(argv: list[str]) -> None:
    payload = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    if payload.get("test") != "quick_friction":
        raise SystemExit("unexpected test type")
    status = payload.get("status")
    if status not in {"ok", "degraded", "error"}:
        raise SystemExit(f"invalid quick friction status: {status}")
    checks = payload.get("checks") or []
    if not checks:
        raise SystemExit("quick friction checks are empty")


def monitoring_expectations(argv: list[str]) -> None:
    payload = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    if payload.get("test") != "monitoring_expectations":
        raise SystemExit("unexpected test type")
    status = payload.get("status")
    if status not in {"ok", "degraded", "error"}:
        raise SystemExit(f"invalid monitoring status: {status}")
    checks = payload.get("checks") or []
    if not checks:
        raise SystemExit("monitoring checks are empty")
    categories = payload.get("categories") or {}
    if not categories:
        raise SystemExit("monitoring categories are empty")


def hang_triage_readiness(argv: list[str]) -> None:
    payload = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    status = payload.get("status")
    if status != "ok":
        raise SystemExit(f"hang triage readiness status is not ok: {status}")
    tools = payload.get("tools") or {}
    if not bool((tools.get("py_spy") or {}).get("available")):
        raise SystemExit("py-spy is not available")
    if not bool((tools.get("strace") or {}).get("available")):
        raise SystemExit("strace is not available")


def torchrun_connectivity(argv: list[str]) -> None:
    payload = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    status = payload.get("status")
    if status != "ok":
        raise SystemExit(f"connectivity probe status is not ok: {status}")
    ranks = payload.get("ranks") or []
    if not ranks:
        raise SystemExit("connectivity probe ranks are empty")
    bad = [r for r in ranks if (r or {}).get("status") != "ok"]
    if bad:
        raise SystemExit(f"connectivity probe has failing ranks: {len(bad)}")


def nccl_env_sensitivity(argv: list[str]) -> None:
    payload = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    status = payload.get("status")
    if status != "ok":
        raise SystemExit(f"nccl env sensitivity status is not ok: {status}")
    if int(payload.get("failure_count", 0)) != 0:
        raise SystemExit(f"nccl env sensitivity failure_count is non-zero: {payload.get('failure_count')}")
    profiles = payload.get("profiles") or []
    if not profiles:
        raise SystemExit("nccl env sensitivity profiles are empty")
    if not any((p or {}).get("profile") == "baseline_auto" and (p or {}).get("status") == "ok" for p in profiles):
        raise SystemExit("nccl env sensitivity missing successful baseline_auto profile")


def single_node_alltoall(argv: list[str]) -> None:
    payload = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    rows = payload.get("results") or []
    if not rows:
        raise SystemExit("NCCL all-to-all results are empty")
    total_ranks = int(payload.get("total_ranks") or 0)
    peak_bandwidth_by_metric = {
        metric: max(
            _finite_metric((row or {}).get(f"{metric}_gbps") or 0.0, f"NCCL all-to-all {metric}")
            for row in rows
        )
        for metric in ("busbw", "algbw")
    }
    metric, cohort = ("busbw", "multi-rank") if total_ranks >= 2 else ("algbw", "single-rank")
    label = f"NCCL all-to-all {metric}"
    peak_bandwidth = peak_bandwidth_by_metric[metric]
    if peak_bandwidth <= 0:
        raise SystemExit(f"{label} is non-positive for {cohort} run")


def two_node_alltoall(argv: list[str]) -> None:
    payload = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    rows = payload.get("results") or []
    if not rows:
        raise SystemExit("multi-node NCCL all-to-all results are empty")
    peak_bandwidth = max(
        _finite_metric((row or {}).get("busbw_gbps") or 0.0, "multi-node NCCL all-to-all busbw")
        for row in rows
    )
    if peak_bandwidth <= 0:
        raise SystemExit("multi-node NCCL all-to-all busbw is non-positive")


def nvbandwidth(argv: list[str]) -> None:
    payload = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    status = payload.get("status")
    if status != "ok":
        raise SystemExit(f"nvbandwidth status is not ok: {status}")
    clock = payload.get("clock_lock") or {}
    if not bool(clock.get("all_devices_locked")):
        raise SystemExit("nvbandwidth clock_lock.all_devices_locked is false")


def gpu_stream(argv: list[str]) -> None:
    payload = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    if payload.get("status") != "ok":
        raise SystemExit(f"gpu_stream status is not ok: {payload.get('status')}")
    ops = payload.get("operations") or []
    if not ops:
        raise SystemExit("gpu_stream operations are empty")
    peak_bandwidth = max(
        _finite_metric(op.get("bandwidth_gbps", 0.0), "gpu_stream bandwidth") for op in ops
    )
    if peak_bandwidth <= 0:
        raise SystemExit("gpu_stream bandwidth values are non-positive")


def vllm_serve_csv(argv: list[str]) -> None:
    from analysis.vllm_step_contract import validate_vllm_serve_csv

    validate_vllm_serve_csv(Path(argv[0]))


def vllm_concurrency_stability(argv: list[str]) -> None:
    from analysis.vllm_step_contract import validate_vllm_stability_summary

    threshold_raw = (argv[1] or "").strip()
    threshold = float(threshold_raw) if threshold_raw else None
    validate_vllm_stability_summary(Path(argv[0]), threshold=threshold, label="vLLM sweep stability")


def vllm_slo_goodput(argv: list[str]) -> None:
    from analysis.vllm_step_contract import validate_vllm_slo_goodput_summary

    validate_vllm_slo_goodput_summary(Path(argv[0]))


def vllm_request_rate_csv(argv: list[str]) -> None:
    from analysis.vllm_step_contract import validate_vllm_request_rate_csv

    validate_vllm_request_rate_csv(Path(argv[0]))


def vllm_request_rate_stability(argv: list[str]) -> None:
    from analysis.vllm_step_contract import validate_vllm_stability_summary

    threshold_raw = (argv[1] or "").strip()
    threshold = float(threshold_raw) if threshold_raw else None
    validate_vllm_stability_summary(Path(argv[0]), threshold=threshold, label="vLLM request-rate stability")


def vllm_request_rate_goodput(argv: list[str]) -> None:
    from analysis.vllm_step_contract import validate_vllm_slo_goodput_summary

    validate_vllm_slo_goodput_summary(Path(argv[0]), request_rate=True)


def vllm_multinode_serve(argv: list[str]) -> None:
    payload = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    status = payload.get("status")
    if status != "ok":
        raise SystemExit(f"multinode vLLM status is not ok: {status}")
    rcs = payload.get("return_codes") or {}
    leader_rc = _json_integer(rcs.get("leader", 1), "multinode vLLM leader return code")
    worker_rc = _json_integer(rcs.get("worker", 1), "multinode vLLM worker return code")
    if leader_rc != 0 or worker_rc != 0:
        raise SystemExit(f"multinode vLLM return codes not clean: {rcs}")
    clock = payload.get("clock_lock") or {}
    leader = clock.get("leader") or {}
    worker = clock.get("worker") or {}
    if not bool(leader.get("all_devices_locked")):
        raise SystemExit("multinode vLLM leader clocks are not locked")
    if not bool(worker.get("all_devices_locked")):
        raise SystemExit("multinode vLLM worker clocks are not locked")
    metrics = payload.get("metrics") or {}
    throughput_value = metrics.get("total_token_throughput") or 0
    throughput = _finite_metric(
        throughput_value,
        "multinode vLLM total_token_throughput",
        allow_numeric_string=False,
    )
    if throughput <= 0:
        raise SystemExit("multinode vLLM total_token_throughput is not positive")


def vllm_multinode_goodput(argv: list[str]) -> None:
    from analysis.vllm_step_contract import validate_vllm_slo_goodput_summary

    validate_vllm_slo_goodput_summary(Path(argv[0]))


def cluster_health_gdr(argv: list[str]) -> None:
    summary_path = Path(argv[0])
    expected_mem_types = [x.strip() for x in argv[1].split(",") if x.strip()]
    expect_dmabuf = bool(int(argv[2]))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    gdr = summary.get("gdr") or {}
    if not bool(gdr.get("requested")):
        raise SystemExit(f"GDR requested flag is false in {summary_path}")
    if not bool(gdr.get("effective_enabled")):
        reason = gdr.get("disabled_reason")
        raise SystemExit(f"GDR effective_enabled is false in {summary_path}; reason={reason}")
    actual_mem_types = [str(x).strip() for x in (gdr.get("mem_types") or []) if str(x).strip()]
    if sorted(actual_mem_types) != sorted(expected_mem_types):
        raise SystemExit(
            f"GDR mem_types mismatch in {summary_path}: expected={expected_mem_types} actual={actual_mem_types}"
        )
    if expect_dmabuf and not bool(gdr.get("use_dmabuf")):
        raise SystemExit(f"GDR use_dmabuf expected true but false in {summary_path}")


def canonical_coverage(argv: list[str]) -> None:
    coverage_path = Path(argv[0])
    min_cov = int(argv[1])
    min_adv = int(argv[2])
    payload = json.loads(coverage_path.read_text(encoding="utf-8"))
    cov = int(payload.get("coverage_score_pct") or 0)
    adv = int(payload.get("advanced_coverage_score_pct") or 0)
    missing = payload.get("missing_subsystems") or []
    if cov < min_cov:
        raise SystemExit(f"coverage_score_pct={cov} below required {min_cov}")
    if adv < min_adv:
        raise SystemExit(f"advanced_coverage_score_pct={adv} below required {min_adv}")
    if missing:
        raise SystemExit(f"missing_subsystems is not empty: {missing}")
    advanced = payload.get("advanced_coverage") or {}
    required = (
        "vllm_request_rate_sweep",
        "vllm_concurrency_repeat_stability",
        "vllm_request_rate_repeat_stability",
        "fio_repeat_stability",
        "allreduce_stability",
        "allreduce_latency_comp",
        "allgather_control_plane",
        "nccl_alltoall",
        "nccl_algo_comparison",
        "train_step_workload",
        "mlperf_alignment",
    )
    for key in required:
        if not bool(advanced.get(key)):
            raise SystemExit(f"advanced_coverage[{key}] is false")


def mlperf_alignment(argv: list[str]) -> None:
    payload = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    if str(payload.get("overall_status") or "").lower() != "aligned":
        raise SystemExit(f"mlperf alignment overall_status is not aligned: {payload.get('overall_status')}")
    if not bool(payload.get("inference_track_ready")):
        raise SystemExit("mlperf alignment inference_track_ready is false")
    if not bool(payload.get("training_track_ready")):
        raise SystemExit("mlperf alignment training_track_ready is false")


_CHECKS = {
    "record_step": record_step,
    "step_completed": step_completed,
    "vllm_step_failure": vllm_step_failure,
    "fio_repeat_stability": fio_repeat_stability,
    "quick_friction": quick_friction,
    "monitoring_expectations": monitoring_expectations,
    "hang_triage_readiness": hang_triage_readiness,
    "torchrun_connectivity": torchrun_connectivity,
    "nccl_env_sensitivity": nccl_env_sensitivity,
    "single_node_alltoall": single_node_alltoall,
    "two_node_alltoall": two_node_alltoall,
    "nvbandwidth": nvbandwidth,
    "gpu_stream": gpu_stream,
    "vllm_serve_csv": vllm_serve_csv,
    "vllm_concurrency_stability": vllm_concurrency_stability,
    "vllm_slo_goodput": vllm_slo_goodput,
    "vllm_request_rate_csv": vllm_request_rate_csv,
    "vllm_request_rate_stability": vllm_request_rate_stability,
    "vllm_request_rate_goodput": vllm_request_rate_goodput,
    "vllm_multinode_serve": vllm_multinode_serve,
    "vllm_multinode_goodput": vllm_multinode_goodput,
    "cluster_health_gdr": cluster_health_gdr,
    "canonical_coverage": canonical_coverage,
    "mlperf_alignment": mlperf_alignment,
}


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in _CHECKS:
        raise SystemExit("Specify a cluster evaluation artifact check")
    _CHECKS[sys.argv[1]](sys.argv[2:])


if __name__ == "__main__":
    main()
