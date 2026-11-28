"""Harness integration for the equivalent serialized and overlapped native solves."""

from __future__ import annotations

import argparse
from dataclasses import replace
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Literal

import torch

from core.benchmark.cuda_binary_benchmark import (
    BinaryRunResult,
    CudaBinaryBenchmark,
    NativeCaptureSpec,
    NativeTensorCaptureSpec,
    detect_supported_arch,
)
from core.harness.benchmark_harness import BenchmarkConfig
from labs.multi_gpu_communication.native_common import (
    LAB_DIR,
    NATIVE_METRIC_FIELDS,
    NativeUnavailable,
    NativeWorkload,
    invoke_native,
    read_rank_device_roster,
    require_unprofiled_native_config,
)


def _validate_jacobi_capture(
    workload: NativeWorkload, initial_fields: torch.Tensor, output: torch.Tensor
) -> None:
    """Check both reset fields and the complete result against a CPU stencil."""
    if not torch.isfinite(initial_fields).all() or not torch.isfinite(output).all():
        raise RuntimeError("Native Jacobi captured nonfinite inputs or output")
    if not torch.equal(initial_fields[0], initial_fields[1]):
        raise RuntimeError("Native Jacobi ping-pong fields did not start from the same state")

    ranks: list[torch.Tensor] = []
    row_offset = 0
    owned_rows, remainder = divmod(workload.ny - 2, workload.ranks)
    for rank in range(workload.ranks):
        local_rows = owned_rows + (rank < remainder) + 2
        next_offset = row_offset + local_rows * workload.nx
        ranks.append(initial_fields[0, row_offset:next_offset].reshape(local_rows, workload.nx))
        row_offset = next_offset
    for rank, local in enumerate(ranks):
        previous = ranks[(rank - 1) % len(ranks)]
        following = ranks[(rank + 1) % len(ranks)]
        if not torch.equal(local[0], previous[-2]) or not torch.equal(local[-1], following[1]):
            raise RuntimeError(f"Native Jacobi rank {rank} has incorrect starting halo rows")

    current = torch.cat([local[1:-1] for local in ranks])
    next_field = current.clone()
    for _ in range(workload.iterations):
        above = torch.roll(current, 1, dims=0)
        below = torch.roll(current, -1, dims=0)
        next_field[:, 1:-1] = 0.25 * (
            current[:, :-2] + current[:, 2:] + above[:, 1:-1] + below[:, 1:-1]
        )
        current, next_field = next_field, current
    reference = torch.cat((current[-1:], current, current[:1]))
    if not torch.allclose(output, reference, rtol=0.0, atol=2e-6):
        raise RuntimeError("Native timed output disagrees with the independent periodic stencil")


class NativeJacobiBenchmark(CudaBinaryBenchmark):
    """Use maximum-rank native timing and retain every element of the timed output."""

    multi_gpu_required = True

    def __init__(self, *, overlapped: bool) -> None:
        super().__init__(
            chapter_dir=LAB_DIR,
            binary_name="jacobi_native",
            friendly_name="Overlapped native Jacobi" if overlapped else "Serialized native Jacobi",
            iterations=3,
            warmup=1,
            workload_params={"dtype": "float32", "nx": 256, "ny": 257, "steps": 20, "ranks": 2},
        )
        self.workload = NativeWorkload(schedule="overlap" if overlapped else "serialized")
        self._directory: Path | None = None
        self._invocations = 0
        self._native_result: dict | None = None
        self._configure_capture()
        self.register_workload_metadata(requests_per_iteration=1.0)

    def _configure_capture(self) -> None:
        self.run_args = self.workload.arguments()
        self.capture_spec = NativeCaptureSpec(
            inputs=(
                NativeTensorCaptureSpec("initial_fields", "float32", (2, self.workload.initial_field_elements)),
            ),
            outputs=(
                NativeTensorCaptureSpec("final_mesh", "float32", (self.workload.ny, self.workload.nx)),
            ),
        )

    def setup(self) -> None:
        self._configure_capture()
        config = getattr(self, "_config", None)
        require_unprofiled_native_config(config)
        if shutil.which("nvcc") is None and not Path("/usr/local/cuda/bin/nvcc").is_file():
            raise NativeUnavailable("SKIPPED: The native communication lab requires nvcc")
        if shutil.which("mpicxx") is None or shutil.which("mpirun") is None:
            raise NativeUnavailable("SKIPPED: The native communication lab requires mpicxx and mpirun")
        if self.workload.backend == "nvshmem" and not os.environ.get("NVSHMEM_HOME"):
            raise NativeUnavailable("SKIPPED: Set NVSHMEM_HOME for the explicit native NVSHMEM build")
        architecture = detect_supported_arch()
        command = [
            "make",
            f"ARCH={architecture}",
            "NVTX_ENABLED=0",
            "WITH_NCCL=1",
            f"WITH_NVSHMEM={int(self.workload.backend == 'nvshmem')}",
            "jacobi_native",
        ]
        completed = subprocess.run(command, cwd=LAB_DIR, capture_output=True, text=True, check=False)
        if completed.returncode != 0:
            raise RuntimeError(f"Native build failed\n{completed.stdout}\n{completed.stderr}")
        self.exec_path = LAB_DIR / "jacobi_native"
        configured_output = getattr(config, "profiling_output_dir", None)
        artifact_root = Path(configured_output) if configured_output else LAB_DIR.parents[1] / "artifacts" / "multi_gpu_communication"
        artifact_root.mkdir(parents=True, exist_ok=True)
        self._directory = Path(tempfile.mkdtemp(prefix=f"{self.workload.schedule}_", dir=artifact_root))
    def _run_once(
        self, *, capture_provenance: Literal["measured_invocation", "fresh_replay"] | None = None,
    ) -> BinaryRunResult:
        if self._directory is None or self.exec_path is None:
            raise RuntimeError("setup() must complete before running native Jacobi")
        self._invocations += 1
        directory = self._directory / f"sample_{self._invocations}"
        result = invoke_native(
            self.workload,
            binary=self.exec_path,
            json_out=directory / "result.json",
            capture_dir=directory if capture_provenance is not None else None,
        )
        if capture_provenance is not None:
            self._load_native_capture(
                capture_dir=directory,
                stdout="\n".join(result["capture_records"]),
                provenance=capture_provenance,
                binary_sha256=result["binary_sha256"],
                time_ms=result["time_per_iteration_ms"],
            )
            assert self._captured_outputs is not None
            _validate_jacobi_capture(
                self.workload, self.get_verify_inputs()["initial_fields"],
                self._captured_outputs["final_mesh"],
            )
            assert self._native_capture_receipt is not None
            self._native_capture_receipt["transfer_cuda_devices"] = read_rank_device_roster(result["rank_mapping"])
        self._native_result = result
        return BinaryRunResult(time_ms=result["time_per_iteration_ms"], raw_stdout="", raw_stderr="")

    def get_output_tolerance(self) -> tuple[float, float]:
        return 0.0, 2e-6

    def get_ncu_profile_command(self) -> tuple[list[str], str]:
        raise NativeUnavailable(
            "SKIPPED: Native multi-rank NCU collection needs a validated launch that preserves collective progress. "
            "This wrapper supports --profile none"
        )

    def get_config(self) -> BenchmarkConfig:
        return BenchmarkConfig(
            iterations=self.iterations,
            warmup=self.warmup,
            device=torch.device("cuda"),
            multi_gpu_required=True,
            enable_memory_tracking=False,
            adaptive_iterations=False,
            cross_validate_timing=False,
            profile_type="none",
        )

    def get_custom_metrics(self) -> dict[str, float] | None:
        if self._native_result is None:
            return None
        return {
            f"native.{name}": float(self._native_result[name])
            for name in NATIVE_METRIC_FIELDS
        }

    def apply_target_overrides(self, argv: list[str]) -> None:
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--nx", type=int, default=self.workload.nx)
        parser.add_argument("--ny", type=int, default=self.workload.ny)
        parser.add_argument("--steps", type=int, default=self.workload.iterations)
        parser.add_argument("--native-warmup", type=int, default=self.workload.warmup)
        parser.add_argument("--ranks", type=int, default=self.workload.ranks)
        parser.add_argument("--backend", choices=("mpi", "nccl", "nvshmem"), default=self.workload.backend)
        parser.add_argument("--registered-buffers", action="store_true")
        parser.add_argument("--graph", action="store_true")
        parser.add_argument("--assert-cuda-aware-mpi", action="store_true")
        args = parser.parse_args(argv)
        self.workload = replace(
            self.workload, nx=args.nx, ny=args.ny, iterations=args.steps, warmup=args.native_warmup,
            ranks=args.ranks, backend=args.backend, registered_buffers=args.registered_buffers,
            graph=args.graph, assert_cuda_aware_mpi=args.assert_cuda_aware_mpi,
        )
        self.workload.validate()
        self._configure_capture()
        self._workload_params = {
            "dtype": "float32", "nx": self.workload.nx, "ny": self.workload.ny,
            "steps": self.workload.iterations, "ranks": self.workload.ranks,
            "backend_kind": {"mpi": 0, "nccl": 1, "nvshmem": 2}[self.workload.backend],
            "registered": int(self.workload.registered_buffers), "graph": int(self.workload.graph),
        }

    def teardown(self) -> None:
        self._directory = None
        super().teardown()
