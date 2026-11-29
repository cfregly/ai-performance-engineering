#!/usr/bin/env python3
"""Optimized symmetric-memory perf microbench (SymmetricMemory puts only).

Measures latency/bandwidth of direct peer writes using torch.distributed.nn.SymmetricMemory.
Demonstrates the uplift from using direct GPU-to-GPU memory access vs NCCL collectives.
"""
from __future__ import annotations

import datetime
import os
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.distributed as dist

from ch04.symmetric_memory_perf_common import (
    SYMMETRIC_MEMORY_PERF_OPTIMIZED_NVTX_RANGE,
    SYMMETRIC_MEMORY_PERF_RESULT_CALLBACK,
    SymmetricMemoryPerfChildResultMixin,
    make_rank_distinct_input,
)
from core.benchmark.cuda_event_timing import elapsed_ms
from core.benchmark.metrics import compute_memory_transfer_metrics
from core.benchmark.verification_mixin import VerificationPayloadMixin
from core.common.device_utils import resolve_local_rank
from core.harness.benchmark_harness import (
    BaseBenchmark,
    BenchmarkConfig,
    LaunchVia,
    TorchrunLaunchSpec,
    resolve_torchrun_nproc_per_node,
)
from core.optimization.symmetric_memory_patch import (
    SymmetricMemoryHandle,
    require_cuda_symmetric_memory_barrier,
    symmetric_memory_backend_supported,
)


def init_distributed() -> Tuple[int, int, int]:
    """Initialize process group for a single-node demo."""
    if not dist.is_initialized():
        rank = int(os.environ.get("RANK", 0))
        world_size = int(os.environ.get("WORLD_SIZE", torch.cuda.device_count()))
        local_rank = resolve_local_rank()
        torch.cuda.set_device(local_rank)
        dist.init_process_group(
            backend="nccl",
            init_method="env://",
            rank=rank,
            world_size=world_size,
            timeout=datetime.timedelta(seconds=60),
            device_id=local_rank,
        )
    return dist.get_rank(), dist.get_world_size(), torch.cuda.current_device()


class OptimizedSymmetricMemoryPerfBenchmark(
    SymmetricMemoryPerfChildResultMixin,
    VerificationPayloadMixin,
    BaseBenchmark,
):
    """Optimized SymmetricMemory peer-put benchmark for direct GPU memory access."""
    multi_gpu_required = True
    preferred_ncu_replay_mode = "app-range"

    def __init__(self, size_mb: float = 1.0):
        super().__init__()
        self.size_mb = size_mb
        self.numel = int((size_mb * 1024 * 1024) / 4)  # float32
        self.local_tensor: Optional[torch.Tensor] = None
        self.handle: Optional[SymmetricMemoryHandle] = None
        self._inbox: Optional[torch.Tensor] = None
        self._peer_inbox: Optional[torch.Tensor] = None
        self.rank = 0
        self.world_size = 1
        self.peer_rank = 0
        self._last_avg_ms = 0.0
        self._fenced_exchange_submissions = 0
        self._submitted_repetitions = 0
        self._last_gbps = 0.0
        self._bytes_transferred = 0.0
        self._inner_iterations = 2000
        self._inner_iteration_range = range(self._inner_iterations)
        self._timing_pair: Optional[tuple[torch.cuda.Event, torch.cuda.Event]] = None
        self._pending_timing_pair: Optional[tuple[torch.cuda.Event, torch.cuda.Event]] = None
        self._register_exchange_workload()
        self._verify_input: Optional[torch.Tensor] = None
        self._verify_output: Optional[torch.Tensor] = None
        self._verify_output_buffer: Optional[torch.Tensor] = None

    def setup(self) -> None:
        """Initialize distributed and allocate symmetric memory."""
        if not symmetric_memory_backend_supported("CUDA"):
            raise RuntimeError("SKIPPED: CUDA symmetric memory is unavailable")

        if torch.cuda.device_count() < 2:
            raise RuntimeError("SKIPPED: symmetric_memory_perf requires >= 2 GPUs")

        self.rank, self.world_size, device_id = init_distributed()
        
        if self.world_size < 2:
            raise RuntimeError("SKIPPED: SymmetricMemory peer-put requires world_size >= 2")

        device = torch.device("cuda", device_id)
        self.device = device
        self.local_tensor = make_rank_distinct_input(self.numel, device, self.rank)

        # Only the inbox is peer writable. The source remains local and immutable.
        self._bind_inbox(SymmetricMemoryHandle(torch.zeros_like(self.local_tensor), backend="CUDA"))
        self._verify_input = self.local_tensor.detach().clone()
        self._verify_output_buffer = torch.empty_like(self._inbox)
        self._timing_pair = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        self._inner_iteration_range = range(self._inner_iterations)
        self._synchronize()

    def _bind_inbox(self, handle: SymmetricMemoryHandle) -> None:
        require_cuda_symmetric_memory_barrier(handle)
        self.handle = handle
        self.peer_rank = (self.rank + 1) % self.world_size
        self._inbox = handle.buffer
        self._peer_inbox = handle.get_buffer(self.peer_rank)

    def prepare_timed_iteration(self) -> None:
        """Clear the inbox and order the clear before any peer starts writing."""
        if self._inbox is None or self.handle is None:
            raise RuntimeError("Symmetric-memory inbox not initialized")
        self._verify_output = None
        self._verification_payload = None
        self._fenced_exchange_submissions = 0
        self._inbox.fill_(float("nan"))
        self.handle.barrier(channel=0)
        self._synchronize()

    def benchmark_fn(self) -> Optional[Dict[str, float]]:
        """Run direct peer copy via SymmetricMemory and measure performance."""
        if (
            self.local_tensor is None
            or self.handle is None
            or self._inbox is None
            or self._peer_inbox is None
        ):
            raise RuntimeError("Tensors not initialized")

        if self._timing_pair is None:
            raise RuntimeError("Timing events not initialized")
        start, end = self._timing_pair
        submitted = 0
        start.record()
        for _ in self._inner_iteration_range:
            self._peer_inbox.copy_(self.local_tensor, non_blocking=True)
            submitted += 1
        self.handle.barrier(channel=1)
        end.record()
        self._pending_timing_pair = (start, end)
        self._submitted_repetitions = submitted
        self._verify_output = self._inbox
        return None

    def finalize_iteration_metrics(self) -> Optional[Dict[str, float]]:
        if self._pending_timing_pair is None:
            return None
        elapsed_ms_value = elapsed_ms(self._pending_timing_pair)
        self._pending_timing_pair = None
        self._fenced_exchange_submissions = self._submitted_repetitions
        bytes_per_iter = self.numel * 4 * 2
        bytes_moved = bytes_per_iter * self._fenced_exchange_submissions
        gbps = (bytes_moved / (elapsed_ms_value / 1000.0)) / 1e9 if elapsed_ms_value > 0 else 0.0
        self._last_avg_ms = elapsed_ms_value
        self._last_gbps = gbps
        self._bytes_transferred = bytes_moved
        return None

    def capture_verification_payload(self) -> None:
        self.finalize_iteration_metrics()
        if self._verify_input is None or self._verify_output_buffer is None:
            raise RuntimeError("Verification buffers not initialized")
        if self._verify_output is None:
            raise RuntimeError("Timed receive output was not produced")
        self._verify_output_buffer.copy_(self._verify_output)

        self._set_verification_payload(
            inputs={"tensor": self._verify_input},
            output=self._verify_output_buffer,
            batch_size=1,
            parameter_count=0,
            precision_flags={
                "fp16": False,
                "bf16": False,
                "fp8": False,
                "tf32": torch.backends.cuda.matmul.allow_tf32 if torch.cuda.is_available() else False,
            },
            output_tolerance=(0.0, 0.0),
            signature_overrides={"world_size": self.world_size},
        )

    def _prepare_verification_payload(self) -> None:
        self.require_symmetric_memory_perf_child_result()

    def teardown(self) -> None:
        """Cleanup distributed resources."""
        self.local_tensor = None
        self._inbox = None
        self._peer_inbox = None
        self.handle = None
        self._timing_pair = None
        self._pending_timing_pair = None
        self._verify_input = None
        self._verify_output = None
        self._verify_output_buffer = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def get_config(self) -> BenchmarkConfig:
        if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
            return BenchmarkConfig(
                iterations=10,
                warmup=5,
                nsys_nvtx_include=[SYMMETRIC_MEMORY_PERF_OPTIMIZED_NVTX_RANGE],
                ncu_replay_mode="app-range",
                ncu_replay_mode_override=True,
            )
        return BenchmarkConfig(
            launch_via=LaunchVia.TORCHRUN,
            nproc_per_node=torch.cuda.device_count(),
            iterations=10,
            warmup=5,
            multi_gpu_required=True,
            measurement_timeout_seconds=300,
            nsys_nvtx_include=[SYMMETRIC_MEMORY_PERF_OPTIMIZED_NVTX_RANGE],
            ncu_replay_mode="app-range",
            ncu_replay_mode_override=True,
        )

    def get_torchrun_spec(self, config: Optional[BenchmarkConfig] = None) -> TorchrunLaunchSpec:
        effective_config = config or self.get_config()
        nnodes = int(effective_config.nnodes or 1)
        if nnodes != 1:
            raise RuntimeError(
                "Symmetric-memory perf child-result transport requires nnodes == 1"
            )
        nproc_per_node = resolve_torchrun_nproc_per_node(effective_config.nproc_per_node)
        env = self.prepare_symmetric_memory_perf_child_result(
            variant="optimized",
            world_size=nproc_per_node,
            measured_iterations=int(effective_config.iterations),
        )
        return TorchrunLaunchSpec(
            timing_source="rank0_time_per_iter_ms",
            timing_iterations_per_sample=int(effective_config.iterations),
            script_path=Path(__file__).resolve().with_name(
                "symmetric_memory_perf_worker.py"
            ),
            script_args=[
                "--variant",
                "optimized",
                "--warmup",
                str(effective_config.warmup),
                "--iterations",
                str(effective_config.iterations),
            ],
            env=env,
            multi_gpu_required=True,
            name="optimized_symmetric_memory_perf_multigpu",
            result_callback=SYMMETRIC_MEMORY_PERF_RESULT_CALLBACK,
        )

    def get_custom_metrics(self) -> Optional[Dict[str, float]]:
        self.finalize_iteration_metrics()
        """Return memory transfer metrics for SymmetricMemory peer-put."""
        return compute_memory_transfer_metrics(
            bytes_transferred=self._bytes_transferred,
            elapsed_ms=self._last_avg_ms,
            transfer_type="nvlink",  # SymmetricMemory uses direct NVLink access
        )

    def validate_result(self) -> Optional[str]:
        self.finalize_iteration_metrics()
        """Validate benchmark ran successfully."""
        if self._symmetric_memory_perf_result_bundle is not None:
            return None
        if self.local_tensor is None:
            return "Local source not initialized"
        if self._verify_input is None or not torch.equal(self.local_tensor, self._verify_input):
            return "Rank-local transfer source changed after setup"
        if self._peer_inbox is None or self._inbox is None:
            return "Symmetric-memory inbox not initialized"
        if self._last_avg_ms <= 0:
            return "No timing recorded"
        return None


def get_benchmark() -> BaseBenchmark:
    """Factory function for harness discovery."""
    return OptimizedSymmetricMemoryPerfBenchmark(size_mb=0.0625)
