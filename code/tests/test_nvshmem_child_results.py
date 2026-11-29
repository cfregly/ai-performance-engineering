from __future__ import annotations

import importlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch

from ch04.nvshmem_child_result import (
    NVSHMEM_CHILD_RESULT_CALLBACK,
    NVSHMEM_CHILD_RESULT_DIR_ENV,
    NVSHMEM_CHILD_RESULT_LAUNCH_WALL_NS_ENV,
    NVSHMEMChildResultMixin,
    NVSHMEMWorkloadResult,
    write_nvshmem_child_result,
)
from core.harness.benchmark_harness import BenchmarkConfig


class _ResultConsumer(NVSHMEMChildResultMixin):
    pass


def _cpu_result(rank: int, *, iterations: int = 7) -> NVSHMEMWorkloadResult:
    source = torch.arange(12, dtype=torch.float32).reshape(3, 4).add_(rank)
    reference = source.square()
    return NVSHMEMWorkloadResult(
        workload="collective",
        rank=rank,
        world_size=2,
        iterations=iterations,
        time_per_iter_ms=1.25 + rank,
        configuration={"mode": "nccl", "iterations": iterations},
        verify_inputs={"source": source},
        verify_output=reference.clone(),
        reference_output=reference,
        batch_size=3,
        parameter_count=0,
        collective_type="broadcast",
        output_tolerance=(1e-5, 1e-6),
    )


def _write_cpu_quorum(
    monkeypatch: pytest.MonkeyPatch,
    consumer: _ResultConsumer,
) -> tuple[Path, int, int]:
    env = consumer.prepare_nvshmem_child_result(
        variant="baseline",
        workload="collective",
        world_size=2,
        iterations=7,
        configuration={"mode": "nccl", "iterations": 7},
    )
    launch_wall_ns = time.time_ns()
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv(
        NVSHMEM_CHILD_RESULT_LAUNCH_WALL_NS_ENV,
        str(launch_wall_ns),
    )
    assert write_nvshmem_child_result(_cpu_result(0), variant="baseline")
    assert write_nvshmem_child_result(_cpu_result(1), variant="baseline")
    finish_wall_ns = time.time_ns()
    return Path(env[NVSHMEM_CHILD_RESULT_DIR_ENV]), launch_wall_ns, finish_wall_ns


def test_cpu_child_result_requires_and_exposes_full_rank_quorum(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    consumer = _ResultConsumer()
    result_dir, launch_wall_ns, finish_wall_ns = _write_cpu_quorum(
        monkeypatch,
        consumer,
    )

    consumer.consume_nvshmem_child_results(
        launch_wall_ns=launch_wall_ns,
        finish_wall_ns=finish_wall_ns,
        returncode=0,
    )

    assert not result_dir.exists()
    assert set(consumer._subprocess_verify_inputs) == {
        "rank_0_source",
        "rank_1_source",
    }
    assert consumer._subprocess_verify_output.shape == (24,)
    assert consumer._subprocess_input_signature.dtypes == {
        "rank_0_source": "float32",
        "rank_1_source": "float32",
        "output": "float32",
    }
    assert consumer._subprocess_input_signature.world_size == 2
    assert consumer.validate_result() is None


@pytest.mark.parametrize(
    ("mutation", "message"),
    (
        ("missing-rank", "rank quorum is incomplete"),
        ("stale", "Stale NVSHMEM child-result"),
        ("wrong-output", "differs from its oracle"),
        ("wrong-configuration", "configuration mismatch"),
    ),
)
def test_cpu_child_result_rejects_incomplete_or_mutated_receipts(
    monkeypatch: pytest.MonkeyPatch,
    mutation: str,
    message: str,
) -> None:
    consumer = _ResultConsumer()
    result_dir, launch_wall_ns, finish_wall_ns = _write_cpu_quorum(
        monkeypatch,
        consumer,
    )
    try:
        rank1_path = result_dir / "rank-1.pt"
        if mutation == "missing-rank":
            rank1_path.unlink()
        else:
            payload = torch.load(rank1_path, map_location="cpu", weights_only=True)
            if mutation == "stale":
                payload["created_wall_ns"] = launch_wall_ns - 1
            elif mutation == "wrong-output":
                payload["verify_output"][0, 0] += 1
            else:
                payload["configuration"]["iterations"] = 8
            torch.save(payload, rank1_path)

        with pytest.raises(RuntimeError, match=message):
            consumer.consume_nvshmem_child_results(
                launch_wall_ns=launch_wall_ns,
                finish_wall_ns=finish_wall_ns,
                returncode=0,
            )
    finally:
        shutil.rmtree(result_dir, ignore_errors=True)


_WRAPPER_CASES = (
    ("baseline_nvshmem_training_example_multigpu", "training-example", 240),
    ("optimized_nvshmem_training_example_multigpu", "training-example", 240),
    ("baseline_nvshmem_training_patterns_multigpu", "training-patterns", 100),
    ("optimized_nvshmem_training_patterns_multigpu", "training-patterns", 100),
    ("baseline_nvshmem_vs_nccl_benchmark_multigpu", "collective", 500),
    ("optimized_nvshmem_vs_nccl_benchmark_multigpu", "collective", 500),
    ("baseline_symmetric_memory_multigpu", "symmetric-ring", 400),
    ("optimized_symmetric_memory_multigpu", "symmetric-ring", 400),
)


@pytest.mark.parametrize(("module_name", "workload", "iterations"), _WRAPPER_CASES)
def test_wrappers_use_explicit_worker_full_result_and_iteration_timing(
    module_name: str,
    workload: str,
    iterations: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NCCL_PROTO", "LL128")
    monkeypatch.setenv("NCCL_ALGO", "Ring")
    previous_nccl = {key: value for key, value in os.environ.items() if key.startswith("NCCL_")}
    benchmark = importlib.import_module(f"ch04.{module_name}").get_benchmark()
    config = BenchmarkConfig(
        nproc_per_node=2,
        nnodes=1,
        iterations=1,
        warmup=0,
        measurement_timeout_seconds=300,
    )
    spec = benchmark.get_torchrun_spec(config)
    result_dir = Path(spec.env[NVSHMEM_CHILD_RESULT_DIR_ENV])
    try:
        assert spec.script_path is None
        assert spec.module_name == "core.harness.benchmark_worker"
        assert spec.script_args[:7] == [
            "--module",
            "ch04.nvshmem_worker",
            "--callable",
            "main",
            "--",
            "--workload",
            workload,
        ]
        assert spec.result_callback == NVSHMEM_CHILD_RESULT_CALLBACK
        assert spec.timing_source == "rank0_time_per_iter_ms"
        assert spec.timing_iterations_per_sample == iterations
        assert not any(key.startswith("NCCL_") for key in spec.env)
        assert {key: value for key, value in os.environ.items() if key.startswith("NCCL_")} == previous_nccl
        assert result_dir.is_dir() and not any(result_dir.iterdir())
    finally:
        shutil.rmtree(result_dir, ignore_errors=True)


@pytest.mark.parametrize(
    ("workload", "wrapper_name", "policy", "overrides"),
    [
        ("training-example", "nvshmem_training_example_multigpu", "tuned", {}),
        ("training-patterns", "nvshmem_training_patterns_multigpu", "tuned", {}),
        ("collective", "nvshmem_vs_nccl_benchmark_multigpu", "tuned", {}),
        ("symmetric-ring", "symmetric_memory_multigpu", "tuned", {"NCCL_PROTO": "LL128", "NCCL_ALGO": "Ring"}),
        ("symmetric-ring", "symmetric_memory_multigpu", "inherit", {"NCCL_PROTO": "LL", "NCCL_ALGO": "Tree"}),
        ("collective", "nvshmem_vs_nccl_benchmark_multigpu", "inherit", {}),
    ],
)
def test_explicit_nvshmem_worker_logs_matched_nccl_environment_on_hold(
    workload: str, wrapper_name: str, policy: str, overrides: dict[str, str],
) -> None:
    code_root = Path(__file__).resolve().parents[1]
    env = {
        key: value for key, value in os.environ.items()
        if not key.startswith("NCCL_") and key not in {"RANK", "LOCAL_RANK", "WORLD_SIZE"}
    }
    env.update(overrides)
    env["AISP_NVSHMEM_NCCL_POLICY"] = policy
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = str(code_root)
    resolved = []
    for variant in ("baseline", "optimized"):
        benchmark = importlib.import_module(f"ch04.{variant}_{wrapper_name}").get_benchmark()
        spec = benchmark.get_torchrun_spec(BenchmarkConfig(nproc_per_node=2, nnodes=1))
        result_dir = Path(spec.env[NVSHMEM_CHILD_RESULT_DIR_ENV])
        try:
            completed = subprocess.run(
                [sys.executable, "-m", spec.module_name, *spec.script_args],
                check=False,
                capture_output=True,
                text=True,
                env={**env, **spec.env},
                cwd=code_root,
            )
            assert not any(result_dir.iterdir())
        finally:
            shutil.rmtree(result_dir, ignore_errors=True)
        output = completed.stdout + completed.stderr
        assert completed.returncode == 3, output
        assert "SKIPPED:" in output
        telemetry = {}
        for field in ("environment", "policy"):
            prefix = f"[nvshmem-worker] {workload} NCCL {field}: "
            line = next(line for line in output.splitlines() if line.startswith(prefix))
            assert output.index(line) < output.index("SKIPPED:")
            telemetry[field] = json.loads(line.removeprefix(prefix))
        assert telemetry["policy"] == {"policy": policy, "operator_overrides": overrides}
        resolved.append(telemetry["environment"])

    assert resolved[0] == resolved[1]
    if policy == "inherit":
        assert resolved[0] == overrides
    else:
        assert resolved[0]["NCCL_PROTO"] == overrides.get("NCCL_PROTO", "Simple")
        assert resolved[0]["NCCL_ALGO"] == overrides.get("NCCL_ALGO", "Ring,Tree")
        assert resolved[0]["NCCL_GRAPH_REGISTER"] == "1"
