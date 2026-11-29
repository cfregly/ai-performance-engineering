#!/usr/bin/env python3
"""Optimized: Pipeline Parallelism (1F1B schedule).

Each stage runs ``world_size - rank - 1`` warmup forwards, then alternates one
forward with one backward, then drains its remaining backwards. Alternating
ties the number of activations a stage holds to the stage count instead of the
microbatch count. For a fixed microbatch count, the pipeline bubble matches
GPipe's. The schedule is the shared
``ch04.pipeline_parallel_common.run_1f1b_iteration``, which posts each
steady-state send and receive to a neighbor together. The baseline also adds a
host synchronization and a global barrier after every microbatch transfer.
Launched via torchrun.
"""

from __future__ import annotations


import argparse
import os

from core.common.device_utils import resolve_local_rank
import time
from collections.abc import Callable
from typing import Optional

import torch
import torch.nn as nn
import torch.distributed as dist

from core.benchmark.gpu_requirements import require_min_gpus
from core.benchmark.verification import PrecisionFlags
from core.benchmark.verification_mixin import VerificationPayloadMixin
from core.harness.benchmark_harness import (
    BaseBenchmark,
    BenchmarkConfig,
    LaunchVia,
    TorchrunLaunchSpec,
)
from core.harness.torchrun_runtime_provenance import record_torchrun_measured_devices
from core.profiling.nvtx_helper import nvtx_range
from core.utils.logger import get_logger
from core.utils.worker_seed import apply_worker_seed

from ch04.pipeline_parallel_common import run_1f1b_iteration

logger = get_logger(__name__)

PROFILE_NVTX_RANGE = "compute_kernel:pipeline_parallel_multigpu_1f1b"

_DEFAULT_BATCH = 128
_DEFAULT_SEQ = 128
_DEFAULT_HIDDEN = 512
_DEFAULT_LAYERS = 4
_DEFAULT_MICRO_BATCHES = 2


def _resolve_world_size() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for pipeline-parallel benchmark")
    world_size = torch.cuda.device_count()
    if world_size < 2:
        raise RuntimeError("optimized_pipeline_parallel_multigpu_1f1b requires >=2 GPUs.")
    return world_size


def _resolve_num_layers(num_layers: Optional[int], world_size: int) -> int:
    base = _DEFAULT_LAYERS if num_layers is None else int(num_layers)
    if base % world_size == 0:
        return base
    if num_layers is not None:
        raise ValueError("num_layers must be divisible by world_size")
    return world_size * ((base + world_size - 1) // world_size)


def _resolve_batch_config(
    batch_size: Optional[int],
    num_micro_batches: Optional[int],
    world_size: int,
) -> tuple[int, int]:
    if num_micro_batches is None:
        micro_batches = max(_DEFAULT_MICRO_BATCHES, world_size)
    else:
        micro_batches = int(num_micro_batches)
    batch = _DEFAULT_BATCH if batch_size is None else int(batch_size)
    if batch % micro_batches == 0:
        return batch, micro_batches
    if batch_size is not None:
        raise ValueError("batch_size must be divisible by num_micro_batches")
    adjusted_batch = micro_batches * ((batch + micro_batches - 1) // micro_batches)
    return adjusted_batch, micro_batches


def _resolve_1f1b_schedule(world_size: int, num_micro_batches: int) -> tuple[int, int]:
    """Return the first stage's warmup and steady-state counts.

    Stage ``r`` runs ``world_size - r - 1`` warmup forwards. The first stage has
    the longest warmup, so it is the first stage to lose its steady state when
    there are fewer microbatches than stages. Rejecting that case keeps every
    stage in the alternating forward/backward loop.
    """
    if world_size < 2:
        raise ValueError(f"world_size must be >=2, got {world_size}")
    if num_micro_batches < 1:
        raise ValueError(f"num_micro_batches must be >=1, got {num_micro_batches}")
    warmup_steps = min(world_size - 1, num_micro_batches)
    steady_state_steps = num_micro_batches - warmup_steps
    if steady_state_steps < 1:
        raise ValueError(
            "1F1B requires at least one steady-state microbatch on the first stage. "
            f"Got world_size={world_size}, num_micro_batches={num_micro_batches}. "
            "Use at least world_size microbatches."
        )
    return warmup_steps, steady_state_steps


def _init_distributed() -> tuple[int, int, int]:
    if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        raise RuntimeError("optimized_pipeline_parallel_multigpu_1f1b requires torchrun (RANK/WORLD_SIZE missing).")
    local_rank = resolve_local_rank()
    torch.cuda.set_device(local_rank)
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl", device_id=local_rank)
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    return rank, world_size, local_rank


def _build_stage_layers(hidden: int, layers_per_stage: int, device: torch.device):
    fwd = nn.ModuleList([
        nn.Linear(hidden, hidden, bias=False)
        for _ in range(layers_per_stage)
    ]).to(device).to(torch.bfloat16)
    bwd = nn.ModuleList([
        nn.Linear(hidden, hidden, bias=False)
        for _ in range(layers_per_stage)
    ]).to(device).to(torch.bfloat16)
    return fwd, bwd


def _build_1f1b_iteration(
    *,
    rank: int,
    world_size: int,
    num_micro_batches: int,
    micro_batch_size: int,
    seq_length: int,
    hidden: int,
    device: torch.device,
    inputs: Optional[torch.Tensor],
    fwd_layers: nn.ModuleList,
    bwd_layers: nn.ModuleList,
    measurement_inputs: Optional[list[torch.Tensor]] = None,
) -> Callable[[], None]:
    """Allocate one stage's buffers and return its timed 1F1B iteration."""
    _resolve_1f1b_schedule(world_size, num_micro_batches)
    if (rank == 0) != (inputs is not None):
        raise RuntimeError("Only rank zero owns the pipeline input batch")

    def _receive_buffers() -> list[torch.Tensor]:
        return [
            torch.empty(
                micro_batch_size,
                seq_length,
                hidden,
                device=device,
                dtype=torch.bfloat16,
            )
            for _ in range(num_micro_batches)
        ]

    # The shared schedule receives every microbatch into its own buffer.
    recv_micro_batches = _receive_buffers() if rank > 0 else []
    recv_grads = _receive_buffers() if rank < world_size - 1 else []
    if measurement_inputs is not None:
        measurement_inputs.append(inputs if inputs is not None else recv_micro_batches[0])
    stage_warmup_steps = min(world_size - rank - 1, num_micro_batches)
    activation_slots: list[Optional[tuple[int, torch.Tensor]]] = [None] * max(
        stage_warmup_steps, 1
    )

    def _get_rank0_microbatch(micro_idx: int) -> torch.Tensor:
        if inputs is None:
            raise RuntimeError("Only rank zero owns pipeline input microbatches")
        return inputs.narrow(0, micro_idx * micro_batch_size, micro_batch_size)

    def _forward(micro_batch: torch.Tensor) -> torch.Tensor:
        x = micro_batch
        for layer in fwd_layers:
            x = torch.relu_(layer(x))
        return x

    def _backward(_activation: torch.Tensor, grad_in: torch.Tensor) -> torch.Tensor:
        x = grad_in
        for layer in bwd_layers:
            x = torch.relu_(layer(x))
        return x

    def _run_iteration() -> None:
        run_1f1b_iteration(
            rank=rank,
            world_size=world_size,
            num_micro_batches=num_micro_batches,
            get_rank0_microbatch=_get_rank0_microbatch,
            recv_forward_buffers=recv_micro_batches,
            recv_backward_buffers=recv_grads,
            forward_step=_forward,
            backward_step=_backward,
            activation_slots=activation_slots,
        )

    return _run_iteration


def _run_worker(
    iters: int,
    warmup: int,
    batch_size: Optional[int],
    seq_length: int,
    hidden: int,
    num_layers: Optional[int],
    num_micro_batches: Optional[int],
    seed: int,
) -> None:
    rank, world_size, local_rank = _init_distributed()
    if world_size < 2:
        raise RuntimeError("optimized_pipeline_parallel_multigpu_1f1b requires >=2 GPUs.")
    num_layers = _resolve_num_layers(num_layers, world_size)
    batch_size, num_micro_batches = _resolve_batch_config(batch_size, num_micro_batches, world_size)

    apply_worker_seed(seed)

    device = torch.device(f"cuda:{local_rank}")
    layers_per_stage = num_layers // world_size
    micro_batch_size = batch_size // num_micro_batches

    fwd_layers, bwd_layers = _build_stage_layers(hidden, layers_per_stage, device)

    if rank == 0:
        inputs = torch.randn(batch_size, seq_length, hidden, device=device, dtype=torch.bfloat16)
    else:
        inputs = None
    measurement_inputs: list[torch.Tensor] = []
    run_iteration = _build_1f1b_iteration(
        rank=rank,
        world_size=world_size,
        num_micro_batches=num_micro_batches,
        micro_batch_size=micro_batch_size,
        seq_length=seq_length,
        hidden=hidden,
        device=device,
        inputs=inputs,
        fwd_layers=fwd_layers,
        bwd_layers=bwd_layers,
        measurement_inputs=measurement_inputs,
    )

    with torch.inference_mode():
        for _ in range(max(warmup, 0)):
            run_iteration()
        torch.cuda.synchronize(device)

        with nvtx_range(PROFILE_NVTX_RANGE, enable=True):
            start = time.perf_counter()
            for _ in range(max(iters, 1)):
                run_iteration()
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - start

    record_torchrun_measured_devices(*measurement_inputs)

    if rank == 0:
        print(f"rank0 time_per_iter_ms: {(elapsed / max(iters,1)) * 1000.0:.3f}")

    dist.barrier()
    dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser(description="Optimized 1F1B pipeline parallel benchmark")
    parser.add_argument("--iters", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Global batch size (defaults to a world_size-aligned value).",
    )
    parser.add_argument("--seq-length", type=int, default=_DEFAULT_SEQ)
    parser.add_argument("--hidden-size", type=int, default=_DEFAULT_HIDDEN)
    parser.add_argument(
        "--num-layers",
        type=int,
        default=None,
        help="Layer count (defaults to a world_size-aligned value).",
    )
    parser.add_argument(
        "--micro-batches",
        type=int,
        default=None,
        help="Micro-batch count (defaults to a world_size-aligned value).",
    )
    args = parser.parse_args()
    _run_worker(
        args.iters,
        args.warmup,
        args.batch_size,
        args.seq_length,
        args.hidden_size,
        args.num_layers,
        args.micro_batches,
        seed=args.seed,
    )


class OptimizedPipelineParallelBenchmark(VerificationPayloadMixin, BaseBenchmark):
    preferred_ncu_replay_mode = "app-range"

    """Harness entry that launches this module via torchrun."""
    multi_gpu_required = True

    comparison_unavailable_reason = (
        "Pipeline parallel has no rank-bound input and output receipt for the timed worker. "
        "The parent-side verification workload exercises a separate surrogate."
    )

    def __init__(self) -> None:
        super().__init__()
        tokens = float(_DEFAULT_BATCH * _DEFAULT_SEQ)
        self.register_workload_metadata(requests_per_iteration=float(_DEFAULT_BATCH), tokens_per_iteration=tokens)
        self._fwd_layers: Optional[nn.ModuleList] = None
        self._bwd_layers: Optional[nn.ModuleList] = None
        self._input: Optional[torch.Tensor] = None
        self._micro_batch: Optional[torch.Tensor] = None
        self._output: Optional[torch.Tensor] = None
        self._world_size = 1
        self._world_size_range = range(self._world_size)
        self._num_layers = _DEFAULT_LAYERS
        self._batch_size = _DEFAULT_BATCH
        self._micro_batches = _DEFAULT_MICRO_BATCHES
        self._layers_per_stage = _DEFAULT_LAYERS

    def setup(self) -> None:
        require_min_gpus(2, "optimized_pipeline_parallel_multigpu_1f1b.py")
        self._world_size = torch.cuda.device_count()
        self._world_size_range = range(self._world_size)
        self._num_layers = _resolve_num_layers(None, self._world_size)
        self._batch_size, self._micro_batches = _resolve_batch_config(None, None, self._world_size)
        self._layers_per_stage = self._num_layers // self._world_size
        self._fwd_layers, self._bwd_layers = _build_stage_layers(
            _DEFAULT_HIDDEN,
            self._layers_per_stage,
            self.device,
        )
        self._input = torch.randn(
            self._batch_size,
            _DEFAULT_SEQ,
            _DEFAULT_HIDDEN,
            device=self.device,
            dtype=torch.bfloat16,
        )
        self._micro_batch = self._input.narrow(0, 0, self._batch_size // self._micro_batches)

    def benchmark_fn(self) -> None:
        if (
            self._input is None
            or self._micro_batch is None
            or self._fwd_layers is None
            or self._bwd_layers is None
        ):
            raise RuntimeError("setup() must run before benchmark_fn()")
        x = self._micro_batch
        for _ in self._world_size_range:
            for layer in self._fwd_layers:
                x = torch.relu_(layer(x))
        for _ in self._world_size_range:
            for layer in self._bwd_layers:
                x = torch.relu_(layer(x))
        self._output = x

    def capture_verification_payload(self) -> None:
        if self._output is None or self._input is None:
            raise RuntimeError("benchmark_fn() must run before capture_verification_payload()")
        param_count = 2 * self._num_layers * (_DEFAULT_HIDDEN * _DEFAULT_HIDDEN)
        self._set_verification_payload(
            inputs={"input": self._input},
            output=self._output,
            batch_size=self._batch_size,
            parameter_count=int(param_count),
            precision_flags=PrecisionFlags(bf16=True, tf32=False),
            output_tolerance=(0.1, 1.0),
            signature_overrides={
                "world_size": self._world_size,
                "pipeline_stages": self._world_size,
                "pipeline_stage_boundaries": [
                    (stage_idx * self._layers_per_stage, (stage_idx + 1) * self._layers_per_stage - 1)
                    for stage_idx in range(self._world_size)
                ],
                "collective_type": "send_recv",
            },
        )

    def _prepare_verification_payload(self) -> None:
        if hasattr(self, "_subprocess_verify_output"):
            return
        self.setup()
        try:
            self.benchmark_fn()
            self.capture_verification_payload()
            self._subprocess_verify_output = self.get_verify_output()
            self._subprocess_output_tolerance = self.get_output_tolerance()
            self._subprocess_input_signature = self.get_input_signature()
        finally:
            self.teardown()

    def teardown(self) -> None:
        self._fwd_layers = None
        self._bwd_layers = None
        self._input = None
        self._micro_batch = None
        self._output = None
        torch.cuda.empty_cache()

    def validate_result(self) -> Optional[str]:
        if self._output is None:
            return "No output captured"
        return None

    def get_config(self) -> BenchmarkConfig:
        return BenchmarkConfig(
            launch_via=LaunchVia.TORCHRUN,
            nproc_per_node=max(torch.cuda.device_count(), 1),
            iterations=3,
            warmup=5,
            multi_gpu_required=True,
            measurement_timeout_seconds=900,
            nsys_nvtx_include=[PROFILE_NVTX_RANGE],
            ncu_replay_mode="app-range",
            ncu_replay_mode_override=True,
        )

    def get_torchrun_spec(self, config: Optional[BenchmarkConfig] = None) -> TorchrunLaunchSpec:
        self._prepare_verification_payload()
        return TorchrunLaunchSpec(
            timing_source="rank0_time_per_iter_ms",
            timing_iterations_per_sample=max(int((config or self.get_config()).iterations), 1),
            module_name="core.harness.benchmark_worker",
            script_args=["--module", "ch04.optimized_pipeline_parallel_multigpu_1f1b", "--callable", "main", "--"],
            multi_gpu_required=True,
            name="optimized_pipeline_parallel_multigpu_1f1b",
            config_arg_map={
                "iterations": "--iters",
                "warmup": "--warmup",
                "seed": "--seed",
            },
        )


def get_benchmark() -> BaseBenchmark:
    return OptimizedPipelineParallelBenchmark()
