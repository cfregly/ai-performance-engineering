from __future__ import annotations

import json
import math
import os
import shutil
import signal
import subprocess
import sys
import uuid
from collections.abc import Callable
from pathlib import Path

import pytest


def _run_artifact_check(
    check: str,
    artifact: Path,
    *extra: str,
) -> subprocess.CompletedProcess[str]:
    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "cluster/scripts/cluster_eval_suite_artifacts.py"
    env = os.environ.copy()
    import_roots = [str(repo_root / "cluster"), str(repo_root)]
    if env.get("PYTHONPATH"):
        import_roots.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(import_roots)
    return subprocess.run(
        [sys.executable, str(script), check, str(artifact), *extra],
        capture_output=True,
        text=True,
        env=env,
    )


def _goodput_payload(*, request_rate: bool = False) -> dict[str, object]:
    count_key = "request_rate_points" if request_rate else "concurrency_points"
    axis_key = "request_rate" if request_rate else "concurrency"
    axis_value: float | int = 1.0 if request_rate else 1
    return {
        "status": "ok",
        "slo_thresholds_ms": {
            "p99_ttft_ms": 2000.0,
            "p99_tpot_ms": 200.0,
        },
        "summary": {
            count_key: 1,
            "peak_total_tok_s": 100.0,
            "peak_total_req_s": 2.0,
            "max_goodput_tok_s": 100.0,
            "max_goodput_req_s": 2.0,
            "any_point_meets_slo": True,
            "all_points_meet_slo": True,
        },
        "points": [
            {
                axis_key: axis_value,
                "request_throughput": 2.0,
                "total_token_throughput": 100.0,
                "p99_ttft_ms": 20.0,
                "p99_tpot_ms": 4.0,
                "slo_pass": True,
                "goodput_req_s": 2.0,
                "goodput_tok_s": 100.0,
            }
        ],
    }


@pytest.mark.parametrize(
    "check",
    [
        "fio_repeat_stability",
        "gpu_stream",
        "single_node_alltoall",
        "two_node_alltoall",
        "vllm_multinode_serve",
    ],
)
@pytest.mark.parametrize("value", [3.0, math.nan, math.inf], ids=["finite", "nan", "infinity"])
def test_cluster_artifact_metrics_must_be_finite(tmp_path: Path, check: str, value: float) -> None:
    alltoall = {"total_ranks": 2, "results": [{"busbw_gbps": value, "algbw_gbps": 11.5}]}
    lock_state = {"all_devices_locked": True}
    payloads = {
        "fio_repeat_stability": {
            "repeats": 3,
            "summary": {"seq_read_bw_cv_pct": value, "seq_write_bw_cv_pct": 2.0},
        },
        "gpu_stream": {"status": "ok", "operations": [{"bandwidth_gbps": value}]},
        "single_node_alltoall": alltoall,
        "two_node_alltoall": alltoall,
        "vllm_multinode_serve": {
            "status": "ok",
            "return_codes": {"leader": 0, "worker": 0},
            "clock_lock": {"leader": lock_state, "worker": lock_state},
            "metrics": {"total_token_throughput": value},
        },
    }
    artifact = tmp_path / "artifact.json"
    artifact.write_text(json.dumps(payloads[check]), encoding="utf-8")
    extra = ["10"] if check == "fio_repeat_stability" else []
    completed = _run_artifact_check(check, artifact, *extra)
    if math.isfinite(value):
        assert completed.returncode == 0, completed.stderr
    else:
        assert completed.returncode == 1, completed.stderr
        assert "must be a finite number" in completed.stderr


@pytest.mark.parametrize(
    ("check", "metric"),
    [
        pytest.param("vllm_serve_csv", "total_token_throughput", id="serve-throughput"),
        pytest.param(
            "vllm_request_rate_csv",
            "total_token_throughput",
            id="request-rate-throughput",
        ),
        pytest.param(
            "vllm_concurrency_stability",
            "total_token_throughput_cv_pct_p95",
            id="concurrency-cv",
        ),
        pytest.param(
            "vllm_request_rate_stability",
            "total_token_throughput_cv_pct_p95",
            id="request-rate-cv",
        ),
        pytest.param("vllm_slo_goodput", "peak_total_tok_s", id="peak-throughput"),
        pytest.param("vllm_slo_goodput", "max_goodput_tok_s", id="maximum-goodput"),
    ],
)
@pytest.mark.parametrize(
    "value",
    [3.0, math.nan, math.inf, -math.inf],
    ids=["finite", "nan", "positive-infinity", "negative-infinity"],
)
def test_vllm_artifact_metrics_must_be_finite(
    tmp_path: Path,
    check: str,
    metric: str,
    value: float,
) -> None:
    artifact = tmp_path / ("artifact.csv" if check.endswith("_csv") else "artifact.json")
    extra: list[str] = []
    if check.endswith("_csv"):
        artifact.write_text(
            f"completed,failed,total_token_throughput\n1,0,{value}\n",
            encoding="utf-8",
        )
    elif check.endswith("_stability"):
        artifact.write_text(
            json.dumps({"summary": {"points": 1, metric: value}}),
            encoding="utf-8",
        )
        extra = ["10"]
    else:
        payload = _goodput_payload()
        summary = payload["summary"]
        assert isinstance(summary, dict)
        if math.isfinite(value):
            point = payload["points"][0]
            assert isinstance(point, dict)
            point["total_token_throughput"] = value
            point["goodput_tok_s"] = value
            summary["peak_total_tok_s"] = value
            summary["max_goodput_tok_s"] = value
        else:
            summary[metric] = value
        artifact.write_text(
            json.dumps(payload),
            encoding="utf-8",
        )

    completed = _run_artifact_check(check, artifact, *extra)
    if math.isfinite(value):
        assert completed.returncode == 0, completed.stderr
    else:
        assert completed.returncode == 1, completed.stderr
        assert "must be a finite number" in completed.stderr


@pytest.mark.parametrize(
    "threshold",
    [math.nan, math.inf, -math.inf],
    ids=["nan", "positive-infinity", "negative-infinity"],
)
def test_vllm_stability_threshold_must_be_finite(tmp_path: Path, threshold: float) -> None:
    artifact = tmp_path / "artifact.json"
    artifact.write_text(
        json.dumps({"summary": {"points": 1, "total_token_throughput_cv_pct_p95": 3.0}}),
        encoding="utf-8",
    )

    completed = _run_artifact_check("vllm_concurrency_stability", artifact, str(threshold))

    assert completed.returncode == 1, completed.stderr
    assert "threshold must be a finite number" in completed.stderr


def test_vllm_csv_numeric_string_throughput_remains_valid(tmp_path: Path) -> None:
    artifact = tmp_path / "artifact.csv"
    artifact.write_text(
        "completed,failed,total_token_throughput\n1,0,12.5\n",
        encoding="utf-8",
    )

    completed = _run_artifact_check("vllm_serve_csv", artifact)

    assert completed.returncode == 0, completed.stderr


@pytest.mark.parametrize(
    ("check", "header", "valid_row"),
    [
        (
            "vllm_serve_csv",
            "model,tp,isl,osl,concurrency,num_prompts,request_throughput,output_throughput,"
            "total_token_throughput,mean_ttft_ms,median_ttft_ms,p99_ttft_ms,mean_tpot_ms,"
            "median_tpot_ms,p99_tpot_ms,gpu_util_mean_pct,gpu_util_p95_pct,mem_used_mean_mb,"
            "mem_used_max_mb,gpu_power_mean_w,gpu_power_p95_w,completed,failed",
            "openai-community/gpt2,1,64,32,1,10,12.0,34.0,46.0,10.0,9.0,12.0,1.0,1.0,"
            "1.5,50.0,60.0,1024.0,1024.0,100.0,110.0,10,0",
        ),
        (
            "vllm_request_rate_csv",
            "model,tp,isl,osl,request_rate,max_concurrency,num_prompts,request_throughput,"
            "output_throughput,total_token_throughput,mean_ttft_ms,median_ttft_ms,p99_ttft_ms,"
            "mean_tpot_ms,median_tpot_ms,p99_tpot_ms,gpu_util_mean_pct,gpu_util_p95_pct,"
            "mem_used_mean_mb,mem_used_max_mb,gpu_power_mean_w,gpu_power_p95_w,completed,failed",
            "openai-community/gpt2,1,64,32,1.0,4,80,12.0,34.0,46.0,10.0,9.0,12.0,1.0,"
            "1.0,1.5,50.0,60.0,1024.0,1024.0,100.0,110.0,10,0",
        ),
    ],
    ids=["serve", "request-rate"],
)
@pytest.mark.parametrize(
    ("case", "rewrite"),
    [
        ("truncated", lambda row: row.rsplit(",", 1)[0]),
        ("fractional-completed", lambda row: row.rsplit(",", 2)[0] + ",1.5,0"),
        ("fractional-failed", lambda row: row.rsplit(",", 1)[0] + ",0.5"),
        ("negative-failed", lambda row: row.rsplit(",", 1)[0] + ",-1"),
    ],
    ids=["truncated", "fractional-completed", "fractional-failed", "negative-failed"],
)
def test_vllm_csv_counts_require_complete_nonnegative_integers(
    tmp_path: Path,
    check: str,
    header: str,
    valid_row: str,
    case: str,
    rewrite: Callable[[str], str],
) -> None:
    artifact = tmp_path / f"{check}-{case}.csv"
    artifact.write_text(f"{header}\n{rewrite(valid_row)}\n", encoding="utf-8")

    completed = _run_artifact_check(check, artifact)

    assert completed.returncode == 1, completed.stderr
    expected_error = (
        "not a complete csv row" if case == "truncated" else "complete nonnegative integer"
    )
    assert expected_error in completed.stderr


@pytest.mark.parametrize(
    ("check", "payload", "extra"),
    [
        (
            "hang_triage_readiness",
            {
                "status": "ok",
                "tools": {
                    "py_spy": {"available": "false"},
                    "strace": {"available": True},
                },
            },
            (),
        ),
        (
            "nvbandwidth",
            {"status": "ok", "clock_lock": {"all_devices_locked": "false"}},
            (),
        ),
        (
            "vllm_multinode_serve",
            {
                "status": "ok",
                "return_codes": {"leader": 0, "worker": 0},
                "clock_lock": {
                    "leader": {"all_devices_locked": "false"},
                    "worker": {"all_devices_locked": True},
                },
                "metrics": {"total_token_throughput": 12.0},
            },
            (),
        ),
        (
            "cluster_health_gdr",
            {
                "gdr": {
                    "requested": "false",
                    "effective_enabled": True,
                    "mem_types": ["host"],
                    "use_dmabuf": True,
                }
            },
            ("host", "1"),
        ),
        (
            "canonical_coverage",
            {
                "coverage_score_pct": 100,
                "advanced_coverage_score_pct": 100,
                "missing_subsystems": [],
                "advanced_coverage": {
                    "vllm_request_rate_sweep": "false",
                    "vllm_concurrency_repeat_stability": True,
                    "vllm_request_rate_repeat_stability": True,
                    "fio_repeat_stability": True,
                    "allreduce_stability": True,
                    "allreduce_latency_comp": True,
                    "allgather_control_plane": True,
                    "nccl_alltoall": True,
                    "nccl_algo_comparison": True,
                    "train_step_workload": True,
                    "mlperf_alignment": True,
                },
            },
            ("90", "90"),
        ),
        (
            "mlperf_alignment",
            {
                "overall_status": "aligned",
                "inference_track_ready": "false",
                "training_track_ready": True,
            },
            (),
        ),
    ],
)
def test_cluster_json_flags_require_booleans(
    tmp_path: Path,
    check: str,
    payload: dict[str, object],
    extra: tuple[str, ...],
) -> None:
    artifact = tmp_path / f"{check}.json"
    artifact.write_text(json.dumps(payload), encoding="utf-8")

    completed = _run_artifact_check(check, artifact, *extra)

    assert completed.returncode == 1, completed.stderr
    assert "must be a JSON boolean" in completed.stderr


@pytest.mark.parametrize(
    ("check", "field", "extra"),
    [
        ("fio_repeat_stability", "repeats", ("10",)),
        ("nccl_env_sensitivity", "failure_count", ()),
        ("single_node_alltoall", "total_ranks", ()),
        ("canonical_coverage", "coverage_score_pct", ("90", "90")),
    ],
)
@pytest.mark.parametrize("value", ["3", 3.5], ids=["numeric-string", "fractional-number"])
def test_cluster_json_counts_require_json_integers(
    tmp_path: Path,
    check: str,
    field: str,
    extra: tuple[str, ...],
    value: str | float,
) -> None:
    required_coverage = {
        "vllm_request_rate_sweep": True,
        "vllm_concurrency_repeat_stability": True,
        "vllm_request_rate_repeat_stability": True,
        "fio_repeat_stability": True,
        "allreduce_stability": True,
        "allreduce_latency_comp": True,
        "allgather_control_plane": True,
        "nccl_alltoall": True,
        "nccl_algo_comparison": True,
        "train_step_workload": True,
        "mlperf_alignment": True,
    }
    payloads = {
        "fio_repeat_stability": {
            "repeats": 3,
            "summary": {"seq_read_bw_cv_pct": 1.0, "seq_write_bw_cv_pct": 1.0},
        },
        "nccl_env_sensitivity": {
            "status": "ok",
            "failure_count": 0,
            "profiles": [{"profile": "baseline_auto", "status": "ok"}],
        },
        "single_node_alltoall": {
            "total_ranks": 2,
            "results": [{"busbw_gbps": 12.0, "algbw_gbps": 11.0}],
        },
        "canonical_coverage": {
            "coverage_score_pct": 100,
            "advanced_coverage_score_pct": 100,
            "missing_subsystems": [],
            "advanced_coverage": required_coverage,
        },
    }
    payload = payloads[check]
    payload[field] = value
    artifact = tmp_path / f"{check}.json"
    artifact.write_text(json.dumps(payload), encoding="utf-8")

    completed = _run_artifact_check(check, artifact, *extra)

    assert completed.returncode == 1, completed.stderr
    assert "JSON" in completed.stderr


def test_single_node_alltoall_validates_non_governing_metric(tmp_path: Path) -> None:
    artifact = tmp_path / "artifact.json"
    artifact.write_text(
        json.dumps(
            {
                "total_ranks": 2,
                "results": [{"busbw_gbps": 12.0, "algbw_gbps": "not-a-number"}],
            }
        ),
        encoding="utf-8",
    )

    completed = _run_artifact_check("single_node_alltoall", artifact)

    assert completed.returncode == 1, completed.stderr
    assert "NCCL all-to-all algbw must be a finite JSON number" in completed.stderr


@pytest.mark.parametrize(
    ("throughput", "expected_returncode"),
    [(12.0, 0), ("12.0", 1), (True, 1)],
    ids=["json-number", "json-string", "json-boolean"],
)
def test_vllm_multinode_throughput_requires_json_number(
    tmp_path: Path,
    throughput: bool | float | str,
    expected_returncode: int,
) -> None:
    artifact = tmp_path / "artifact.json"
    lock_state = {"all_devices_locked": True}
    artifact.write_text(
        json.dumps(
            {
                "status": "ok",
                "return_codes": {"leader": 0, "worker": 0},
                "clock_lock": {"leader": lock_state, "worker": lock_state},
                "metrics": {"total_token_throughput": throughput},
            }
        ),
        encoding="utf-8",
    )

    completed = _run_artifact_check("vllm_multinode_serve", artifact)

    assert completed.returncode == expected_returncode, completed.stderr
    if isinstance(throughput, str) or isinstance(throughput, bool):
        assert "must be a finite JSON number" in completed.stderr


def test_vllm_stability_rejects_json_boolean_metric(tmp_path: Path) -> None:
    artifact = tmp_path / "artifact.json"
    artifact.write_text(
        json.dumps(
            {
                "summary": {
                    "points": 1,
                    "total_token_throughput_cv_pct_p95": False,
                }
            }
        ),
        encoding="utf-8",
    )

    completed = _run_artifact_check("vllm_concurrency_stability", artifact, "10")

    assert completed.returncode == 1, completed.stderr
    assert "must be a finite JSON number" in completed.stderr


@pytest.mark.parametrize("points", [True, "1"], ids=["boolean", "numeric-string"])
def test_vllm_stability_point_count_requires_json_number(
    tmp_path: Path,
    points: bool | str,
) -> None:
    artifact = tmp_path / "artifact.json"
    artifact.write_text(
        json.dumps(
            {
                "summary": {
                    "points": points,
                    "total_token_throughput_cv_pct_p95": 3.0,
                }
            }
        ),
        encoding="utf-8",
    )

    completed = _run_artifact_check("vllm_concurrency_stability", artifact, "10")

    assert completed.returncode == 1, completed.stderr
    assert "must be a finite JSON number" in completed.stderr


@pytest.mark.parametrize("return_code", [False, "0"], ids=["boolean", "numeric-string"])
def test_vllm_multinode_return_codes_require_json_integers(
    tmp_path: Path,
    return_code: bool | str,
) -> None:
    artifact = tmp_path / "artifact.json"
    lock_state = {"all_devices_locked": True}
    artifact.write_text(
        json.dumps(
            {
                "status": "ok",
                "return_codes": {"leader": return_code, "worker": 0},
                "clock_lock": {"leader": lock_state, "worker": lock_state},
                "metrics": {"total_token_throughput": 12.0},
            }
        ),
        encoding="utf-8",
    )

    completed = _run_artifact_check("vllm_multinode_serve", artifact)

    assert completed.returncode == 1, completed.stderr
    assert "multinode vLLM leader return code must be a JSON integer" in completed.stderr


@pytest.mark.parametrize(
    ("check", "request_rate"),
    [
        ("vllm_request_rate_goodput", True),
        ("vllm_multinode_goodput", False),
    ],
)
@pytest.mark.parametrize(
    ("case", "expected_returncode", "expected_error"),
    [
        ("valid", 0, ""),
        ("count-only", 1, "points must contain a non-empty JSON list"),
        ("numeric-string", 1, "must be a finite JSON number"),
        ("boolean-number", 1, "must be a finite JSON number"),
        ("point-goodput-mismatch", 1, "goodput disagrees with slo_pass"),
        ("summary-mismatch", 1, "does not match retained points"),
        ("bad-status", 1, "status is not ok"),
    ],
)
def test_goodput_checks_require_consistent_retained_points(
    tmp_path: Path,
    check: str,
    request_rate: bool,
    case: str,
    expected_returncode: int,
    expected_error: str,
) -> None:
    payload = _goodput_payload(request_rate=request_rate)
    summary = payload["summary"]
    points = payload["points"]
    assert isinstance(summary, dict)
    assert isinstance(points, list)
    assert isinstance(points[0], dict)
    if case == "count-only":
        payload.pop("points")
    elif case == "numeric-string":
        summary["peak_total_tok_s"] = "100.0"
    elif case == "boolean-number":
        points[0]["total_token_throughput"] = True
    elif case == "point-goodput-mismatch":
        points[0]["goodput_tok_s"] = 99.0
    elif case == "summary-mismatch":
        summary["max_goodput_tok_s"] = 99.0
    elif case == "bad-status":
        payload["status"] = "failed"

    artifact = tmp_path / f"{case}.json"
    artifact.write_text(json.dumps(payload), encoding="utf-8")
    completed = _run_artifact_check(check, artifact)

    assert completed.returncode == expected_returncode, completed.stderr
    if expected_error:
        assert expected_error in completed.stderr


def test_vllm_step_failure_distinguishes_no_failure_from_invalid_ledger(
    tmp_path: Path,
) -> None:
    no_failure = tmp_path / "no-failure.json"
    no_failure.write_text("[]\n", encoding="utf-8")
    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{broken\n", encoding="utf-8")

    clear = _run_artifact_check(
        "vllm_step_failure",
        no_failure,
        "vllm_serve_sweep",
        "",
    )
    indeterminate = _run_artifact_check(
        "vllm_step_failure",
        corrupt,
        "vllm_serve_sweep",
        "",
    )

    assert clear.returncode == 1, clear.stderr
    assert clear.stdout.strip() == "NO_UPSTREAM_VLLM_FAILURE"
    assert indeterminate.returncode == 2, indeterminate.stderr
    assert "unable to inspect upstream vLLM step" in indeterminate.stderr


def _shell_function_source(script: Path, name: str) -> str:
    lines = script.read_text(encoding="utf-8").splitlines()
    start = lines.index(f"{name}() {{")
    for end in range(start + 1, len(lines)):
        if lines[end] == "}":
            return "\n".join(lines[start : end + 1]) + "\n"
    raise AssertionError(f"shell function {name} has no closing brace")


def test_shell_blocks_when_vllm_failure_state_is_indeterminate(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    suite_script = repo_root / "cluster/scripts/run_cluster_eval_suite.sh"
    checker = repo_root / "cluster/scripts/cluster_eval_suite_artifacts.py"
    driver = tmp_path / "driver.sh"
    driver.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        + _shell_function_source(suite_script, "vllm_step_failure_message")
        + 'SUITE_ARTIFACT_CHECKER="$1"\n'
        + 'SUITE_STEPS_JSON="$2"\n'
        + 'if message="$(vllm_step_failure_message "vllm_serve_sweep" "")"; then\n'
        + '  printf "blocked:%s\\n" "$message"\n'
        + "  exit 0\n"
        + "fi\n"
        + 'printf "clear\\n"\n'
        + "exit 1\n",
        encoding="utf-8",
    )
    clear_ledger = tmp_path / "clear.json"
    clear_ledger.write_text("[]\n", encoding="utf-8")
    corrupt_ledger = tmp_path / "corrupt.json"
    corrupt_ledger.write_text("{broken\n", encoding="utf-8")
    env = os.environ.copy()
    env["PATH"] = os.pathsep.join([str(Path(sys.executable).parent), env["PATH"]])
    env["PYTHONPATH"] = os.pathsep.join(
        [str(repo_root / "cluster"), str(repo_root), env.get("PYTHONPATH", "")]
    )

    clear = subprocess.run(
        ["bash", str(driver), str(checker), str(clear_ledger)],
        capture_output=True,
        text=True,
        env=env,
    )
    indeterminate = subprocess.run(
        ["bash", str(driver), str(checker), str(corrupt_ledger)],
        capture_output=True,
        text=True,
        env=env,
    )

    assert clear.returncode == 1, clear.stdout + clear.stderr
    assert clear.stdout == "clear\n"
    assert indeterminate.returncode == 0, indeterminate.stdout + indeterminate.stderr
    assert "blocked:unable to determine upstream vLLM step status" in indeterminate.stdout
    assert "unable to inspect upstream vLLM step" in indeterminate.stderr


@pytest.mark.parametrize("exit_code", [False, 0.4, 0.0, "0", 0])
def test_step_completion_requires_the_integer_zero(tmp_path: Path, exit_code) -> None:
    ledger = tmp_path / "suite_steps.json"
    ledger.write_text(json.dumps([{"name": "bench", "exit_code": exit_code}]), encoding="utf-8")

    completed = _run_artifact_check("step_completed", ledger, "bench")

    assert completed.returncode == (0 if type(exit_code) is int else 1)


@pytest.mark.parametrize(
    ("check", "payload", "arguments"),
    [
        (
            "fio_repeat_stability",
            {"repeats": 2, "summary": {"seq_read_bw_cv_pct": "1.0", "seq_write_bw_cv_pct": 0.1}},
            ("2.0",),
        ),
        ("single_node_alltoall", {"total_ranks": 1, "results": [{"algbw_gbps": "6.0"}]}, ()),
        ("two_node_alltoall", {"results": [{"busbw_gbps": "7.0"}]}, ()),
        ("gpu_stream", {"status": "ok", "operations": [{"bandwidth_gbps": "5.0"}]}, ()),
    ],
)
def test_json_publication_metrics_reject_numeric_strings(tmp_path: Path, check, payload, arguments) -> None:
    artifact = tmp_path / "artifact.json"
    artifact.write_text(json.dumps(payload), encoding="utf-8")

    completed = _run_artifact_check(check, artifact, *arguments)

    assert completed.returncode == 1
    assert "must be a finite JSON number" in completed.stderr


def test_record_step_preserves_corrupt_ledger(tmp_path: Path) -> None:
    ledger = tmp_path / "suite_steps.json"
    original = b"{broken\n"
    ledger.write_bytes(original)

    completed = _run_artifact_check(
        "record_step",
        ledger,
        "new-step",
        "start",
        "end",
        "0",
        "log",
        "cmd",
    )

    assert completed.returncode == 1, completed.stderr
    assert "refusing to replace unreadable suite step ledger" in completed.stderr
    assert ledger.read_bytes() == original
    assert ledger.with_name(f"{ledger.name}.lock").is_file()
    assert not list(tmp_path.glob(f".{ledger.name}.*.tmp"))


def test_record_step_reuses_stable_sibling_lock(tmp_path: Path) -> None:
    ledger = tmp_path / "suite_steps.json"
    lock_path = ledger.with_name(f"{ledger.name}.lock")

    first = _run_artifact_check(
        "record_step",
        ledger,
        "first",
        "start",
        "end",
        "0",
        "log",
        "cmd",
    )
    assert first.returncode == 0, first.stderr
    first_lock_inode = lock_path.stat().st_ino

    second = _run_artifact_check(
        "record_step",
        ledger,
        "second",
        "start",
        "end",
        "0",
        "log",
        "cmd",
    )

    assert second.returncode == 0, second.stderr
    assert lock_path.stat().st_ino == first_lock_inode
    assert [row["name"] for row in json.loads(ledger.read_text(encoding="utf-8"))] == [
        "first",
        "second",
    ]


def test_record_step_names_required_lock_when_filesystem_rejects_it(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from cluster.scripts import cluster_eval_suite_artifacts

    ledger = tmp_path / "suite_steps.json"

    def unsupported_lock(*_args) -> None:
        raise OSError("record locks are unsupported")

    monkeypatch.setattr(cluster_eval_suite_artifacts.fcntl, "lockf", unsupported_lock)

    with pytest.raises(SystemExit, match=r"fcntl\.lockf POSIX record lock"):
        cluster_eval_suite_artifacts.record_step(
            [str(ledger), "step", "start", "end", "0", "log", "cmd"]
        )

    assert not ledger.exists()


def test_shell_marks_failed_status_when_step_ledger_is_corrupt(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    suite_script = repo_root / "cluster/scripts/run_cluster_eval_suite.sh"
    checker = repo_root / "cluster/scripts/cluster_eval_suite_artifacts.py"
    driver = tmp_path / "driver.sh"
    driver.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        + _shell_function_source(suite_script, "record_suite_step")
        + _shell_function_source(suite_script, "run_step")
        + 'SUITE_ARTIFACT_CHECKER="$1"\n'
        + 'SUITE_STEPS_JSON="$2"\n'
        + 'SUITE_LOG_DIR="$3"\n'
        + 'mkdir -p "$SUITE_LOG_DIR"\n'
        + "RESUME_RUN=0\n"
        + "AUTO_RESUME_PARTIAL_STEPS=0\n"
        + "PARTIAL_RESUME_MAX_ATTEMPTS=1\n"
        + "CURRENT_STEP_NAME=\"\"\n"
        + "CURRENT_STEP_START=\"\"\n"
        + "CURRENT_STEP_LOG_PATH=\"\"\n"
        + "CURRENT_STEP_CMD=\"\"\n"
        + "CURRENT_STEP_RECORDED=1\n"
        + "fail=0\n"
        + 'run_step "probe" true\n'
        + 'printf "fail=%s\\n" "$fail"\n',
        encoding="utf-8",
    )
    ledger = tmp_path / "suite_steps.json"
    original = b"{broken\n"
    ledger.write_bytes(original)
    env = os.environ.copy()
    env["PATH"] = os.pathsep.join([str(Path(sys.executable).parent), env["PATH"]])

    completed = subprocess.run(
        ["bash", str(driver), str(checker), str(ledger), str(tmp_path / "logs")],
        capture_output=True,
        text=True,
        env=env,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "fail=1" in completed.stdout
    assert "ERROR: failed to append step metadata for probe" in completed.stderr
    assert ledger.read_bytes() == original


def test_record_step_serializes_concurrent_writers(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    checker = repo_root / "cluster/scripts/cluster_eval_suite_artifacts.py"
    ledger = tmp_path / "suite_steps.json"
    seed_count = 2000
    writer_count = 8
    ledger.write_text(
        json.dumps([{"name": f"seed-{index}"} for index in range(seed_count)]),
        encoding="utf-8",
    )
    wrapper = (
        "import os, signal, sys\n"
        "os.kill(os.getpid(), signal.SIGSTOP)\n"
        "os.execv(sys.argv[1], sys.argv[1:])\n"
    )
    processes = [
        subprocess.Popen(
            [
                sys.executable,
                "-c",
                wrapper,
                sys.executable,
                str(checker),
                "record_step",
                str(ledger),
                f"writer-{index}",
                "start",
                "end",
                "0",
                "log",
                "cmd",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for index in range(writer_count)
    ]
    for process in processes:
        _, status = os.waitpid(process.pid, os.WUNTRACED)
        assert os.WIFSTOPPED(status)
    for process in processes:
        os.kill(process.pid, signal.SIGCONT)
    results = [process.communicate() for process in processes]

    assert all(process.returncode == 0 for process in processes), results
    payload = json.loads(ledger.read_text(encoding="utf-8"))
    assert len(payload) == seed_count + writer_count
    assert {
        row["name"]
        for row in payload
        if isinstance(row, dict) and str(row.get("name", "")).startswith("writer-")
    } == {f"writer-{index}" for index in range(writer_count)}
    assert ledger.with_name(f"{ledger.name}.lock").is_file()
    assert not list(tmp_path.glob(f".{ledger.name}.*.tmp"))


def test_usage_returns_under_default_bash_mode() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "cluster" / "scripts" / "run_cluster_eval_suite.sh"
    env = os.environ.copy()
    env.pop("BASH_COMPAT", None)
    proc = subprocess.run(["bash", str(script), "--help"], env=env, cwd=repo_root, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert "Runs a reusable" in proc.stderr
    assert "--hosts" in proc.stderr


def test_modern_profile_honors_explicit_skip_vllm_request_rate() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "cluster" / "scripts" / "run_cluster_eval_suite.sh"
    run_id = f"pytest_skip_vllm_rate_{uuid.uuid4().hex[:8]}"
    proc = subprocess.run(
        [
            "bash",
            str(script),
            "--run-id",
            run_id,
            "--hosts",
            "localhost",
            "--labels",
            "localhost",
            "--primary-label",
            "localhost",
            "--modern-llm-profile",
            "--skip-vllm-request-rate-sweep",
            "--multinode-readiness-check-only",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    output = proc.stdout + proc.stderr
    assert proc.returncode == 0, output

    readiness_path = repo_root / "cluster" / "runs" / run_id / "structured" / f"{run_id}_multinode_readiness.json"
    readiness = json.loads(readiness_path.read_text(encoding="utf-8"))
    assert readiness["inputs"]["modern_llm_profile"] is True
    assert readiness["inputs"]["run_vllm_request_rate_sweep"] is False


def test_modern_profile_honors_explicit_no_strict_canonical_completeness() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "cluster" / "scripts" / "run_cluster_eval_suite.sh"
    run_id = f"pytest_no_strict_{uuid.uuid4().hex[:8]}"
    proc = subprocess.run(
        [
            "bash",
            str(script),
            "--run-id",
            run_id,
            "--hosts",
            "localhost",
            "--labels",
            "localhost",
            "--primary-label",
            "localhost",
            "--modern-llm-profile",
            "--no-strict-canonical-completeness",
            "--multinode-readiness-check-only",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    output = proc.stdout + proc.stderr
    assert proc.returncode == 0, output

    readiness_path = repo_root / "cluster" / "runs" / run_id / "structured" / f"{run_id}_multinode_readiness.json"
    readiness = json.loads(readiness_path.read_text(encoding="utf-8"))
    assert readiness["inputs"]["modern_llm_profile"] is True
    assert readiness["inputs"]["strict_canonical_completeness"] is False


def test_fio_file_size_flag_is_reported_in_suite_summary() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "cluster" / "scripts" / "run_cluster_eval_suite.sh"
    run_id = f"pytest_fio_size_{uuid.uuid4().hex[:8]}"
    proc = subprocess.run(
        [
            "bash",
            str(script),
            "--run-id",
            run_id,
            "--hosts",
            "localhost",
            "--labels",
            "localhost",
            "--primary-label",
            "localhost",
            "--fio-file-size",
            "256M",
            "--multinode-readiness-check-only",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    output = proc.stdout + proc.stderr
    assert proc.returncode == 0, output

    readiness_path = repo_root / "cluster" / "runs" / run_id / "structured" / f"{run_id}_multinode_readiness.json"
    readiness = json.loads(readiness_path.read_text(encoding="utf-8"))
    assert readiness["inputs"]["fio_file_size"] == "256M"


def test_localhost_fabric_eval_defaults_to_canary_vllm_profile() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "cluster" / "scripts" / "run_cluster_eval_suite.sh"
    run_id = f"pytest_local_fabric_canary_{uuid.uuid4().hex[:8]}"
    proc = subprocess.run(
        [
            "bash",
            str(script),
            "--run-id",
            run_id,
            "--hosts",
            "localhost",
            "--labels",
            "localhost",
            "--primary-label",
            "localhost",
            "--run-fabric-eval",
            "--modern-llm-profile",
            "--no-strict-canonical-completeness",
            "--multinode-readiness-check-only",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    output = proc.stdout + proc.stderr
    assert proc.returncode == 0, output

    readiness_path = repo_root / "cluster" / "runs" / run_id / "structured" / f"{run_id}_multinode_readiness.json"
    readiness = json.loads(readiness_path.read_text(encoding="utf-8"))
    profile = readiness["inputs"]["vllm_profile"]
    assert profile["class"] == "localhost_canary"
    assert profile["model"] == "openai-community/gpt2"
    assert profile["tp"] == 1
    assert profile["isl"] == 64
    assert profile["osl"] == 32
    assert profile["concurrency_range"] == ["1"]
    assert profile["repeats"] == 1
    assert profile["request_rate_enabled"] is False
    assert "localhost fabric evaluation" in profile["selection_reason"]


@pytest.mark.parametrize("shell", ["bash", "/bin/bash"], ids=["path-bash", "system-bash"])
def test_localhost_fabric_eval_honors_explicit_vllm_override(shell: str, monkeypatch: pytest.MonkeyPatch) -> None:
    if shutil.which(shell) is None:
        pytest.skip(f"{shell} is unavailable")
    monkeypatch.delenv("BASH_COMPAT", raising=False)
    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "cluster" / "scripts" / "run_cluster_eval_suite.sh"
    run_id = f"pytest_local_fabric_override_{uuid.uuid4().hex[:8]}"
    proc = subprocess.run(
        [
            shell,
            str(script),
            "--run-id",
            run_id,
            "--hosts",
            "localhost",
            "--labels",
            "localhost",
            "--primary-label",
            "localhost",
            "--run-fabric-eval",
            "--model",
            "openai/gpt-oss-20b",
            "--isl",
            "512",
            "--osl",
            "128",
            "--concurrency-range",
            "8 16 32",
            "--run-vllm-request-rate-sweep",
            "--vllm-request-rate-range",
            "1 2 4",
            "--vllm-request-rate-max-concurrency",
            "32",
            "--vllm-request-rate-num-prompts",
            "128",
            "--multinode-readiness-check-only",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    output = proc.stdout + proc.stderr
    assert proc.returncode == 0, output

    run_dir = repo_root / "cluster" / "runs" / run_id
    readiness_path = run_dir / "structured" / f"{run_id}_multinode_readiness.json"
    readiness = json.loads(readiness_path.read_text(encoding="utf-8"))
    assert readiness["run_id"] == run_id
    assert readiness["status"] == "not_applicable"
    assert readiness["ready"] is False
    assert readiness["messages"] == ["single-host scope: multi-node readiness checks are not applicable"]
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["run_id"] == run_id
    assert manifest["finalized"] is False
    assert "multinode_readiness" in manifest["artifact_roles"]
    assert not (run_dir / "structured" / f"{run_id}_suite_steps.json").exists()
    profile = readiness["inputs"]["vllm_profile"]
    assert profile["class"] == "explicit_override"
    assert profile["model"] == "openai/gpt-oss-20b"
    assert profile["isl"] == 512
    assert profile["osl"] == 128
    assert profile["concurrency_range"] == ["8", "16", "32"]
    assert profile["request_rate_enabled"] is True
    assert profile["request_rate_range"] == ["1", "2", "4"]
    assert profile["request_rate_max_concurrency"] == 32
    assert profile["request_rate_num_prompts"] == 128
