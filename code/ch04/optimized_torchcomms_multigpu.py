"""optimized_torchcomms_multigpu.py - Async collectives with compute/communication overlap.

Demonstrates async NCCL all-reduce overlapped with compute.
This benchmark is launched via torchrun and requires >=2 GPUs.
"""

from __future__ import annotations


import argparse
import os

import time
from typing import Optional

import torch
import torch.nn as nn
import torch.distributed as dist

from ch04.torchcomms_common import BufferedTorchcommsBlock
from core.common.device_utils import resolve_local_rank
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

logger = get_logger(__name__)

PROFILE_NVTX_RANGE = "compute_kernel:torchcomms_async_allreduce"

_DEFAULT_BATCH = 512
_DEFAULT_HIDDEN = 64
_AUX_PASSES = 2
_COMM_PAYLOAD_MULT = 128


def _init_distributed() -> tuple[int, int, int]:
    if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        raise RuntimeError("optimized_torchcomms_multigpu requires torchrun (RANK/WORLD_SIZE missing).")
    local_rank = resolve_local_rank()
    torch.cuda.set_device(local_rank)
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl", device_id=local_rank)
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    return rank, world_size, local_rank


def _resolve_world_size() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for torchcomms benchmark")
    world_size = torch.cuda.device_count()
    if world_size < 2:
        raise RuntimeError("optimized_torchcomms_multigpu requires >=2 GPUs.")
    return world_size


def _build_block(hidden: int, device: torch.device) -> nn.Module:
    return BufferedTorchcommsBlock(hidden).to(device).eval()


def _run_worker(iters: int, warmup: int, batch: int, hidden: int, seed: int) -> None:
    rank, world_size, local_rank = _init_distributed()
    if world_size < 2:
        raise RuntimeError("optimized_torchcomms_multigpu requires >=2 GPUs.")

    apply_worker_seed(seed)

    device = torch.device(f"cuda:{local_rank}")
    comm_block = _build_block(hidden, device)
    aux_block = _build_block(hidden, device)
    inputs = torch.randn(batch, hidden, device=device)
    comm_payload = torch.randn(batch, hidden * _COMM_PAYLOAD_MULT, device=device)
    comm_block.prepare_forward_buffers(inputs)
    aux_block.prepare_forward_buffers(inputs)
    comm_stream = torch.cuda.Stream(device=device)
    aux_pass_range = range(_AUX_PASSES)
    def _step() -> None:
        with torch.inference_mode():
            comm_out = comm_block.forward_prepared(inputs)
            current_stream = torch.cuda.current_stream()
            comm_stream.wait_stream(current_stream)
            with torch.cuda.stream(comm_stream):
                work = dist.all_reduce(comm_out, op=dist.ReduceOp.AVG, async_op=True)
                payload_work = dist.all_reduce(comm_payload, op=dist.ReduceOp.AVG, async_op=True)
            aux_out = inputs
            for _ in aux_pass_range:
                aux_out = aux_block.forward_prepared(aux_out)
            work.wait()
            payload_work.wait()
            current_stream.wait_stream(comm_stream)
            comm_out.add_(aux_out)

    for _ in range(max(warmup, 0)):
        _step()
    torch.cuda.synchronize(device)

    with nvtx_range(PROFILE_NVTX_RANGE, enable=True):
        start = time.perf_counter()
        for _ in range(max(iters, 1)):
            _step()
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start

    record_torchrun_measured_devices(inputs, comm_payload)

    tokens_per_iter = batch * hidden
    tokens_per_s = tokens_per_iter * (max(iters, 1) / max(elapsed, 1e-9))

    if rank == 0:
        print(f"rank0 tokens/s: {tokens_per_s:.2f} tokens/s")
        print(f"rank0 time_per_iter_ms: {(elapsed / max(iters,1)) * 1000.0:.3f}")

    dist.barrier()
    dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser(description="Optimized torchcomms benchmark")
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch", type=int, default=_DEFAULT_BATCH)
    parser.add_argument("--hidden", type=int, default=_DEFAULT_HIDDEN)
    args = parser.parse_args()
    _run_worker(args.iters, args.warmup, args.batch, args.hidden, seed=args.seed)


class OptimizedTorchcommsBenchmark(VerificationPayloadMixin, BaseBenchmark):
    preferred_ncu_replay_mode = "app-range"

    """Harness entry that launches this module via torchrun."""
    multi_gpu_required = True

    comparison_unavailable_reason = (
        "TorchComms has no rank-bound input and output receipt for the timed worker. "
        "The parent-side verification workload exercises a separate surrogate."
    )

    def __init__(self) -> None:
        super().__init__()
        tokens = float(_DEFAULT_BATCH * _DEFAULT_HIDDEN)
        self.register_workload_metadata(requests_per_iteration=float(_DEFAULT_BATCH), tokens_per_iteration=tokens)
        self._comm_block: Optional[nn.Module] = None
        self._aux_block: Optional[nn.Module] = None
        self._input: Optional[torch.Tensor] = None
        self._output: Optional[torch.Tensor] = None
        self._world_size = 1
        self._payload_parameter_count = 0
        self._aux_pass_range = range(_AUX_PASSES)

    def setup(self) -> None:
        require_min_gpus(2, "optimized_torchcomms_multigpu.py")
        self._world_size = torch.cuda.device_count()
        self._comm_block = _build_block(_DEFAULT_HIDDEN, self.device)
        self._aux_block = _build_block(_DEFAULT_HIDDEN, self.device)
        self._payload_parameter_count = sum(p.numel() for p in self._comm_block.parameters())
        self._payload_parameter_count += sum(p.numel() for p in self._aux_block.parameters())
        self._input = torch.randn(
            _DEFAULT_BATCH,
            _DEFAULT_HIDDEN,
            device=self.device,
            dtype=torch.float32,
        )
        self._comm_block.prepare_forward_buffers(self._input)
        self._aux_block.prepare_forward_buffers(self._input)

    def benchmark_fn(self) -> None:
        if self._comm_block is None or self._aux_block is None or self._input is None:
            raise RuntimeError("setup() must run before benchmark_fn()")
        with torch.inference_mode():
            comm_out = self._comm_block.forward_prepared(self._input)
            aux_out = self._input
            for _ in self._aux_pass_range:
                aux_out = self._aux_block.forward_prepared(aux_out)
            comm_out.add_(aux_out)
            self._output = comm_out

    def capture_verification_payload(self) -> None:
        if self._output is None or self._input is None or self._comm_block is None or self._aux_block is None:
            raise RuntimeError("benchmark_fn() must run before capture_verification_payload()")
        self._set_verification_payload(
            inputs={"input": self._input},
            output=self._output,
            batch_size=_DEFAULT_BATCH,
            parameter_count=self._payload_parameter_count,
            precision_flags=PrecisionFlags(tf32=False),
            output_tolerance=(1e-5, 1e-5),
            signature_overrides={
                "world_size": self._world_size,
                "collective_type": "all_reduce",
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
        self._comm_block = None
        self._aux_block = None
        self._input = None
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
            iterations=50,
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
            script_args=["--module", "ch04.optimized_torchcomms_multigpu", "--callable", "main", "--"],
            multi_gpu_required=True,
            name="optimized_torchcomms_multigpu",
            config_arg_map={
                "iterations": "--iters",
                "warmup": "--warmup",
                "seed": "--seed",
            },
        )


def get_benchmark() -> BaseBenchmark:
    return OptimizedTorchcommsBenchmark()
