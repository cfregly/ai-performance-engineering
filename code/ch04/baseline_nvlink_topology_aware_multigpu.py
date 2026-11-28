"""baseline_nvlink_topology_aware_multigpu.py

Baseline NVLink benchmark using host-staged copies on matched peer routes.
"""

from __future__ import annotations

from typing import Optional, List, Tuple

import torch

from core.benchmark.gpu_requirements import require_min_gpus
from core.harness.benchmark_harness import BaseBenchmark, BenchmarkConfig, WorkloadMetadata
from core.benchmark.verification_mixin import VerificationPayloadMixin
from ch04.transfer_verification import (
    CompleteTransferVerificationMixin,
    build_peer_cycle_pairs,
    create_device_distinct_transfer_source,
    synchronize_transfer_devices,
)


class BaselineNvlinkTopologyAwareBenchmark(
    CompleteTransferVerificationMixin,
    VerificationPayloadMixin,
    BaseBenchmark,
):
    """Host-staged copies over the same physical routes as the P2P arm."""

    multi_gpu_required = True
    # The harness times one device, so every transfer device must finish here.
    allowed_benchmark_fn_antipatterns = ("sync",)

    def __init__(self):
        super().__init__()
        self.device_ids: List[int] = []
        self.pairs: List[Tuple[int, int]] = []
        self.src: List[torch.Tensor] = []
        self.dst: List[torch.Tensor] = []
        self.host_buffers: List[torch.Tensor] = []
        self._copy_groups: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self.output: Optional[torch.Tensor] = None
        self.numel = 32 * 1024 * 1024  # 64 MB
        self._workload = WorkloadMetadata(
            requests_per_iteration=1.0,
            tokens_per_iteration=float(self.numel),
        )

    def _sync_all(self) -> None:
        synchronize_transfer_devices(self.device_ids)

    def setup(self) -> None:
        require_min_gpus(2, "baseline_nvlink_topology_aware_multigpu.py")

        self.device_ids = list(range(torch.cuda.device_count()))
        self.pairs = build_peer_cycle_pairs(
            self.device_ids,
            torch.cuda.can_device_access_peer,
        )

        self.src = [
            create_device_distinct_transfer_source(
                self.numel,
                device=f"cuda:{src}",
                dtype=torch.float16,
                source_device_id=src,
            )
            for src, _ in self.pairs
        ]
        self.dst = [
            torch.empty(self.numel, device=f"cuda:{dst}", dtype=torch.float16)
            for _, dst in self.pairs
        ]
        self.host_buffers = [
            torch.empty(self.numel, device="cpu", dtype=torch.float16)
            for _ in self.pairs
        ]
        self._copy_groups = list(zip(self.host_buffers, self.src, self.dst, strict=True))

        total_tokens = self.numel * len(self.pairs)
        self._workload = WorkloadMetadata(
            requests_per_iteration=float(len(self.pairs)),
            tokens_per_iteration=float(total_tokens),
        )
        self.register_workload_metadata(
            requests_per_iteration=float(len(self.pairs)),
            tokens_per_iteration=float(total_tokens),
        )
        self._sync_all()

    def benchmark_fn(self) -> None:
        with torch.inference_mode(), self._nvtx_range("baseline_nvlink_topology_aware_multigpu"):
            for host_buffer, src, dst in self._copy_groups:
                host_buffer.copy_(src, non_blocking=False)
                dst.copy_(host_buffer, non_blocking=False)
            self._sync_all()
        self.output = self.dst[0]

    def _verification_transfers(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        if not self.src or not self.dst:
            raise RuntimeError("setup() must initialize transfer buffers")
        return list(zip(self.src, self.dst, strict=True))

    def teardown(self) -> None:
        self.src = []
        self.dst = []
        self.host_buffers = []
        self._copy_groups = []
        self._clear_complete_transfer_capture()
        torch.cuda.empty_cache()

    def get_config(self) -> BenchmarkConfig:
        return BenchmarkConfig(iterations=20, warmup=5, multi_gpu_required=True)

    def get_workload_metadata(self) -> Optional[WorkloadMetadata]:
        return self._workload

    def get_custom_metrics(self) -> Optional[dict]:
        from core.benchmark.metrics import compute_memory_transfer_metrics
        bytes_transferred = float(self.numel * 2 * 2 * len(self.pairs))
        return compute_memory_transfer_metrics(
            bytes_transferred=bytes_transferred,
            elapsed_ms=getattr(self, "_last_elapsed_ms", None),
            transfer_type="hbm",
        )

    def validate_result(self) -> Optional[str]:
        if not self.src:
            return "Buffers not initialized"
        return None

    def get_verify_output(self) -> dict[str, torch.Tensor]:
        return super().get_verify_output()

    def get_input_signature(self) -> dict:
        return super().get_input_signature()

    def get_output_tolerance(self) -> tuple:
        return (0.0, 0.0)


def get_benchmark() -> BaseBenchmark:
    return BaselineNvlinkTopologyAwareBenchmark()
