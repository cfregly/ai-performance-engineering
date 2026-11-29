from __future__ import annotations

from dataclasses import replace
import hashlib
import importlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import pytest
import torch

from ch04 import nvshmem_worker
from ch04.nvshmem_child_result import (
    NVSHMEM_CHILD_RESULT_DIR_ENV,
    NVSHMEM_CHILD_RESULT_LAUNCH_WALL_NS_ENV,
    NVSHMEMChildResultMixin,
)
from ch04.nvshmem_pipeline_result import (
    NVSHMEM_PIPELINE_RESULT_DIR_ENV,
    NVSHMEMPipelineChildResultMixin,
    NVSHMEMPipelineWorkloadResult,
)
from core.benchmark.verified_comparison import VerifiedComparisonError, _compare_signatures
from core.harness.benchmark_harness import TorchrunLaunchSpec
from tests.test_nvshmem_child_results import _cpu_result
from tests.test_nvshmem_pipeline_protocol import _configuration


def _prepare_cpu_worker(workload: str, variant: str, rank: int):
    if workload == "collective":
        consumer = NVSHMEMChildResultMixin()
        result = _cpu_result(rank)
        env = consumer.prepare_nvshmem_child_result(
            variant=variant,
            workload=workload,
            world_size=2,
            iterations=result.iterations,
            configuration=result.configuration,
        )
        return consumer, consumer.consume_nvshmem_child_results, result, env, NVSHMEM_CHILD_RESULT_DIR_ENV

    transport = "nccl" if variant == "baseline" else "nvshmem"
    consumer = NVSHMEMPipelineChildResultMixin()
    output = torch.arange(44, dtype=torch.float16).reshape(1, 44)
    result = NVSHMEMPipelineWorkloadResult(
        rank=rank,
        world_size=2,
        iterations=1,
        time_per_iter_ms=2.5,
        transport=transport,
        configuration=_configuration(transport),
        verify_inputs={
            "pipeline_inputs": torch.arange(24, dtype=torch.float16).reshape(1, 2, 2, 3, 2),
            "pipeline_stage_parameters": torch.arange(20, dtype=torch.float16).reshape(2, 10),
        },
        verify_output=output,
        reference_output=output.clone(),
        batch_size=4,
        parameter_count=20,
        output_tolerance=(0.0, 0.0),
    )
    env = consumer.prepare_nvshmem_pipeline_child_result(
        variant=variant, world_size=2, iterations=1, configuration=result.configuration,
    )
    return consumer, consumer.consume_nvshmem_pipeline_child_results, result, env, NVSHMEM_PIPELINE_RESULT_DIR_ENV


def _capture_cpu_worker(
    monkeypatch: pytest.MonkeyPatch,
    workload: str,
    variant: str,
    *,
    policy: str | None,
    rank_algos: tuple[str, str] = ("Ring", "Ring"),
    mutation: str | None = None,
):
    consumer, consume, result, result_env, dir_key = _prepare_cpu_worker(workload, variant, rank=0)
    result_dir = Path(result_env[dir_key])
    module = importlib.import_module(nvshmem_worker._WORKLOAD_MODULES[workload])
    script_args = ["--workload", workload, "--variant", variant]
    if policy is not None:
        script_args.extend(["--nccl-policy", policy])
    spec = TorchrunLaunchSpec(module_name="ch04.nvshmem_worker", script_args=script_args)

    launch_wall_ns = time.time_ns()
    try:
        for rank, algo in enumerate(rank_algos):
            with monkeypatch.context() as worker_patch:
                # Separate each rank's environment the same way independent workers do.
                environment = {key: value for key, value in os.environ.items() if not key.startswith("NCCL_")}
                environment.update(result_env)
                environment.update(
                    NCCL_ALGO=algo,
                    NCCL_PROTO="LL128",
                    AISP_NVSHMEM_NCCL_POLICY="inherit",
                )
                environment[NVSHMEM_CHILD_RESULT_LAUNCH_WALL_NS_ENV] = str(launch_wall_ns)
                worker_patch.setattr(os, "environ", environment)
                worker_patch.setattr(sys, "argv", ["nvshmem_worker", *script_args])
                worker_patch.setattr(module, "main", lambda rank=rank: replace(result, rank=rank))
                assert nvshmem_worker.main() == 0
            if mutation == "missing":
                rank_path = result_dir / f"rank-{rank}.pt"
                payload = torch.load(rank_path, map_location="cpu", weights_only=True)
                for key in ("nccl_policy", "nccl_environment_sha256"):
                    del payload["configuration"][key]
                torch.save(payload, rank_path)

        finish_wall_ns = time.time_ns()
        rank_zero = torch.load(result_dir / "rank-0.pt", map_location="cpu", weights_only=True)
        consume(
            spec=spec, launch_wall_ns=launch_wall_ns, finish_wall_ns=finish_wall_ns, returncode=0,
        )
        assert not result_dir.exists()
        return consumer, rank_zero["configuration"]
    finally:
        shutil.rmtree(result_dir, ignore_errors=True)


@pytest.mark.parametrize("workload", ["collective", "pipeline"])
def test_worker_preserves_and_matches_the_observed_nccl_configuration(
    monkeypatch: pytest.MonkeyPatch,
    workload: str,
) -> None:
    baseline, configuration = _capture_cpu_worker(monkeypatch, workload, "baseline", policy=None)
    optimized, _ = _capture_cpu_worker(monkeypatch, workload, "optimized", policy="inherit")
    expected_json = json.dumps(
        {"NCCL_ALGO": "Ring", "NCCL_PROTO": "LL128"},
        sort_keys=True, separators=(",", ":"),
    )
    expected = {
        "nccl_policy": "inherit",
        "nccl_environment_sha256": hashlib.sha256(expected_json.encode("ascii")).hexdigest(),
    }
    assert {key: configuration[key] for key in expected} == expected
    assert baseline.get_story_metadata() == optimized.get_story_metadata() == {"nvshmem_nccl": expected}
    assert _compare_signatures(baseline, optimized)["equivalence"]["ignore_fields"] == []

    changed, _ = _capture_cpu_worker(
        monkeypatch, workload, "optimized", policy="inherit", rank_algos=("Tree", "Tree"),
    )
    tuned, tuned_configuration = _capture_cpu_worker(monkeypatch, workload, "optimized", policy="tuned")
    assert tuned_configuration["nccl_policy"] == "tuned"
    assert tuned_configuration["nccl_environment_sha256"] != expected["nccl_environment_sha256"]
    for other in (changed, tuned):
        assert other.get_input_signature().matches(baseline.get_input_signature())
        with pytest.raises(VerifiedComparisonError, match="equivalence declarations differ"):
            _compare_signatures(baseline, other)


@pytest.mark.parametrize("workload", ["collective", "pipeline"])
def test_live_callback_rejects_missing_or_unmatched_nccl_receipts(
    monkeypatch: pytest.MonkeyPatch,
    workload: str,
) -> None:
    with pytest.raises(RuntimeError, match="NCCL provenance differs across ranks"):
        _capture_cpu_worker(
            monkeypatch, workload, "baseline", policy="inherit", rank_algos=("Ring", "Tree"),
        )
    with pytest.raises(RuntimeError, match="missing a valid NCCL policy"):
        _capture_cpu_worker(monkeypatch, workload, "baseline", policy="inherit", mutation="missing")
