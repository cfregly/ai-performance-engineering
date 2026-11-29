from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import uuid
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
        summary = {
            "concurrency_points": 1,
            "peak_total_tok_s": 4.0,
            "max_goodput_tok_s": 2.0,
        }
        summary[metric] = value
        artifact.write_text(
            json.dumps({"status": "ok", "summary": summary}),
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
    assert "NCCL all-to-all algbw must be a finite number" in completed.stderr


@pytest.mark.parametrize(
    ("throughput", "expected_returncode"),
    [(12.0, 0), ("12.0", 1)],
    ids=["json-number", "json-string"],
)
def test_vllm_multinode_throughput_requires_json_number(
    tmp_path: Path,
    throughput: float | str,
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
    if isinstance(throughput, str):
        assert "must be a finite JSON number" in completed.stderr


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
