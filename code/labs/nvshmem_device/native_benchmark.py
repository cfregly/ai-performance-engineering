"""Discover the NVSHMEM signal exchange pair and gate verified timing."""

from __future__ import annotations

import argparse
from dataclasses import replace

import torch

from core.benchmark.cuda_binary_benchmark import CudaBinaryBenchmark
from core.harness.benchmark_harness import BenchmarkConfig
from labs.nvshmem_device.run_lab_nvshmem_device import (
    LAB_DIR,
    NativeUnavailable,
    NativeWorkload,
)


class NvshmemDeviceBenchmark(CudaBinaryBenchmark):
    """Require measured input custody before admitting the signal exchange pair."""

    multi_gpu_required = True
    comparison_unavailable_reason = (
        "Verified NVSHMEM timing needs the actual outgoing input for every epoch. "
        "The timed kernels overwrite the outgoing buffer and the current capture retains only received "
        "history. Use run_lab_nvshmem_device.py for standalone output validation."
    )

    def __init__(self, *, persistent: bool) -> None:
        super().__init__(
            chapter_dir=LAB_DIR,
            binary_name="nvshmem_device_native",
            friendly_name="Persistent NVSHMEM signal exchange" if persistent else "Block NVSHMEM signal exchange",
            iterations=3,
            warmup=5,
            workload_params={"dtype": "float32", "elements": 263, "steps": 32, "ranks": 2},
        )
        self.workload = NativeWorkload(
            mode="persistent-signal" if persistent else "block-signal",
            elements=263, iterations=32, warmup=2,
        )
        self.register_workload_metadata(requests_per_iteration=1.0)

    def setup(self) -> None:
        self.workload.validate()
        raise NativeUnavailable(f"SKIPPED: {self.comparison_unavailable_reason}")

    def get_output_tolerance(self) -> tuple[float, float]:
        return 0.0, 0.0

    def get_ncu_profile_command(self) -> tuple[list[str], str]:
        raise NativeUnavailable("SKIPPED: Use the lab's native MPI profile commands for device synchronization")

    def get_config(self) -> BenchmarkConfig:
        return BenchmarkConfig(
            iterations=self.iterations, warmup=self.warmup, device=torch.device("cuda"),
            multi_gpu_required=True, enable_memory_tracking=False, adaptive_iterations=False,
            cross_validate_timing=False, enable_profiling=False, profile_type="none",
        )

    def apply_target_overrides(self, argv: list[str]) -> None:
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--elements", type=int, default=self.workload.elements)
        parser.add_argument("--steps", type=int, default=self.workload.iterations)
        parser.add_argument("--native-warmup", type=int, default=self.workload.warmup)
        parser.add_argument("--ranks", type=int, default=self.workload.ranks)
        args = parser.parse_args(argv)
        self.workload = replace(self.workload, elements=args.elements, iterations=args.steps,
                                warmup=args.native_warmup, ranks=args.ranks)
        self.workload.validate()
        self._workload_params = {"dtype": "float32", "elements": self.workload.elements,
                                 "steps": self.workload.iterations, "ranks": self.workload.ranks}
