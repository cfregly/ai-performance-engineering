"""Measured delivery controls for the Chapter 4 NVSHMEM pipeline."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from ch04.nvshmem_pipeline_parallel_multigpu import (
    NVSHMEMPipelineEngine,
    PipelineStageModule,
    _gather_pipeline_verification,
    _pipeline_loss,
    _run_warmed_pipeline_schedules,
)
from ch04.nvshmem_pipeline_result import NVSHMEMPipelineWorkloadResult


CODE_ROOT = Path(__file__).resolve().parents[1]


def _upstream_gradient_for_loss(
    loss_fn: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    torch.manual_seed(1234)
    stages = [
        PipelineStageModule(4).to(dtype=torch.float16),
        PipelineStageModule(4).to(dtype=torch.float16),
    ]
    value = torch.randn(2, 3, 4, dtype=torch.float16)
    output = stages[1](stages[0](value))
    loss_fn(output).backward()
    return torch.nn.utils.parameters_to_vector(
        [parameter.grad for parameter in stages[0].parameters()]
    )


def test_pipeline_loss_discriminates_upstream_gradient_through_layer_norm() -> None:
    summed_output_gradient = _upstream_gradient_for_loss(lambda output: output.sum())
    discriminating_gradient = _upstream_gradient_for_loss(_pipeline_loss)

    assert float(summed_output_gradient.abs().max()) < 1e-3
    assert float(discriminating_gradient.abs().max()) > 1.0


def _measured_delivery_fault_worker(
    rank: int,
    rendezvous_path: str,
    output_path: str,
    fault: str,
) -> None:
    os.environ["GLOO_SOCKET_IFNAME"] = "lo0" if sys.platform == "darwin" else "lo"
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous_path}",
        rank=rank,
        world_size=2,
    )
    try:
        torch.manual_seed(91 + rank)
        device = torch.device("cpu")
        hidden_dim = 4
        microbatch_size = 2
        seq_len = 3
        num_microbatches = 2
        warmup_schedules = 1
        measured_schedules = 2
        stage = PipelineStageModule(hidden_dim).to(dtype=torch.float16)
        engine = NVSHMEMPipelineEngine(
            stage=stage,
            stage_id=rank,
            num_stages=2,
            microbatch_size=microbatch_size,
            num_microbatches=num_microbatches,
            activation_shape=(microbatch_size, seq_len, hidden_dim),
            device=device,
            world_size=2,
            transport="nccl",
        )

        if fault == "backward_values" and rank == 1:
            original_send = engine.backward_transfer.send
            send_count = 0

            def send_zero_after_warmup(data: torch.Tensor, target_rank: int) -> None:
                nonlocal send_count
                send_count += 1
                if send_count <= warmup_schedules * num_microbatches:
                    original_send(data, target_rank)
                else:
                    original_send(torch.zeros_like(data), target_rank)

            engine.backward_transfer.send = send_zero_after_warmup

        schedules_started = 0
        if fault == "forward_count":
            original_schedule = engine.run_1f1b_schedule

            def faulty_first_measured_count(input_batches):
                nonlocal schedules_started
                schedules_started += 1
                losses = original_schedule(input_batches)
                if schedules_started == warmup_schedules + 1:
                    # Finish the real transfers. Corrupt only the count so both
                    # ranks can reject this sample without stranding a peer.
                    engine._schedule_forward_receives += 1 if rank == 0 else -1
                return losses

            engine.run_1f1b_schedule = faulty_first_measured_count

        try:
            schedules = _run_warmed_pipeline_schedules(
                engine=engine,
                stage=stage,
                device=device,
                rank=rank,
                world_size=2,
                dtype=torch.float16,
                num_microbatches=num_microbatches,
                microbatch_size=microbatch_size,
                seq_len=seq_len,
                hidden_dim=hidden_dim,
                warmup_schedules=warmup_schedules,
                measured_schedules=measured_schedules,
            )
        except RuntimeError as exc:
            if fault != "forward_count" or "forward receives" not in str(exc):
                raise
            outcome = {
                "error": str(exc),
                "schedules_started": schedules_started,
                "actual_lifetime_receives": engine.forward_transfer._completed_receives,
            }
            engine.close()
            outcomes = [None, None]
            dist.all_gather_object(outcomes, outcome)
            if rank == 0:
                torch.save(outcomes, output_path)
            return
        if fault == "forward_count":
            raise AssertionError("The first measured schedule's bad forward count was accepted")
        (
            inputs,
            stage_parameters,
            actual,
            reference,
            parameter_count,
        ) = _gather_pipeline_verification(
            rank=rank,
            world_size=2,
            stage=stage,
            measured_input_schedules=schedules.measured_input_schedules,
            measured_output_schedules=schedules.measured_output_schedules,
            measured_parameter_gradients=schedules.measured_parameter_gradients,
            hidden_dim=hidden_dim,
            microbatch_size=microbatch_size,
            seq_len=seq_len,
            num_microbatches=num_microbatches,
            measured_schedules=measured_schedules,
            device=device,
        )
        configuration = {
            "schedule": "1f1b",
            "batch_size": microbatch_size * num_microbatches,
            "num_microbatches": num_microbatches,
            "microbatch_size": microbatch_size,
            "seq_len": seq_len,
            "hidden_dim": hidden_dim,
            "warmup_schedules": warmup_schedules,
            "measured_schedules": measured_schedules,
            "input_seed_base": 42,
            "transport": "nccl",
            "verification_dtype": "float16",
            "verification_loss": "output[...,0].sum",
            "verification_output": "forward-and-stage-parameter-gradients",
        }
        result = NVSHMEMPipelineWorkloadResult(
            rank=rank,
            world_size=2,
            iterations=measured_schedules,
            time_per_iter_ms=schedules.measured_time_per_schedule_s * 1000.0,
            transport="nccl",
            configuration=configuration,
            verify_inputs={
                "pipeline_inputs": inputs,
                "pipeline_stage_parameters": stage_parameters,
            },
            verify_output=actual,
            reference_output=reference,
            batch_size=microbatch_size * num_microbatches,
            parameter_count=parameter_count,
            output_tolerance=(1e-3, 1e-3),
        )
        try:
            result.validate()
        except RuntimeError as exc:
            rejected = "differs from its oracle" in str(exc)
        else:
            rejected = False
        engine.close()

        dist.barrier()
        if rank == 0:
            forward_values = inputs[0].numel()
            torch.save(
                {
                    "rejected": rejected,
                    "actual": actual,
                    "reference": reference,
                    "forward_values": forward_values,
                    "local_parameter_count": parameter_count // 2,
                },
                output_path,
            )
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo is unavailable")
def test_real_two_rank_gloo_zeroed_measured_gradient_is_rejected(
    tmp_path: Path,
) -> None:
    rendezvous_path = tmp_path / "gloo-store"
    output_path = tmp_path / "result.pt"
    mp.spawn(
        _measured_delivery_fault_worker,
        args=(str(rendezvous_path), str(output_path), "backward_values"),
        nprocs=2,
        join=True,
    )

    payload = torch.load(output_path, map_location="cpu", weights_only=True)
    assert payload["rejected"] is True
    forward_values = payload["forward_values"]
    local_parameter_count = payload["local_parameter_count"]
    torch.testing.assert_close(
        payload["actual"][:, :forward_values],
        payload["reference"][:, :forward_values],
        rtol=1e-3,
        atol=1e-3,
    )
    actual_stage_zero_gradients = payload["actual"][
        :,
        forward_values : forward_values + local_parameter_count,
    ]
    reference_stage_zero_gradients = payload["reference"][
        :,
        forward_values : forward_values + local_parameter_count,
    ]
    assert torch.count_nonzero(actual_stage_zero_gradients) == 0
    assert torch.all(
        torch.count_nonzero(reference_stage_zero_gradients, dim=1) > 0
    )
    with pytest.raises(AssertionError):
        torch.testing.assert_close(
            actual_stage_zero_gradients,
            reference_stage_zero_gradients,
            rtol=1e-3,
            atol=1e-3,
        )


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo is unavailable")
def test_real_two_rank_gloo_rejects_an_early_forward_count(tmp_path: Path) -> None:
    output_path = tmp_path / "counts.pt"
    mp.spawn(
        _measured_delivery_fault_worker,
        args=(str(tmp_path / "gloo-store"), str(output_path), "forward_count"),
        nprocs=2,
        join=True,
    )

    first, second = torch.load(output_path, map_location="cpu", weights_only=True)
    assert first == {
        "error": "Pipeline rank 0 completed 1 of 0 forward receives",
        "schedules_started": 2,
        "actual_lifetime_receives": 0,
    }
    assert second == {
        "error": "Pipeline rank 1 completed 1 of 2 forward receives",
        "schedules_started": 2,
        "actual_lifetime_receives": 4,
    }


@pytest.mark.parametrize("variant", ("baseline", "optimized"))
def test_unsupported_pipeline_records_resolved_nccl_environment(
    variant: str,
) -> None:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    for name in ("RANK", "WORLD_SIZE", "LOCAL_RANK"):
        env.pop(name, None)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "ch04.nvshmem_worker",
            "--workload",
            "pipeline",
            "--variant",
            variant,
            "--schedule",
            "1f1b",
            "--hidden-dim",
            "4",
            "--batch-size",
            "2",
            "--seq-len",
            "2",
            "--num-microbatches",
            "1",
            "--warmup",
            "1",
            "--iterations",
            "1",
            "--transport",
            "nccl",
        ],
        cwd=CODE_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 3, result.stdout + result.stderr
    telemetry_prefix = "[nvshmem-worker] pipeline NCCL environment: "
    telemetry_line = next(
        line for line in result.stdout.splitlines() if line.startswith(telemetry_prefix)
    )
    resolved = json.loads(telemetry_line.removeprefix(telemetry_prefix))
    assert resolved["NCCL_PROTO"] == "Simple"
    assert resolved["NCCL_ALGO"]
    assert result.stdout.index(telemetry_line) < result.stdout.index("SKIPPED:")
