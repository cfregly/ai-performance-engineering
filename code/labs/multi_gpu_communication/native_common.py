"""Launch the native lab and validate its retained result without substituting paths."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
from uuid import UUID
import shutil
import signal
import subprocess
from typing import Any

from core.benchmark.skip_reason import extract_native_skip_reason
from core.utils.cooperative_subprocess import run_cooperative_process


LAB_DIR = Path(__file__).resolve().parent
SCHEMA = "multi_gpu_communication.v1"
NATIVE_METRIC_FIELDS = (
    "setup_ms",
    "allocation_ms",
    "registration_ms",
    "capture_ms",
    "warmup_ms",
    "graph_warmup_ms",
    "steady_ms",
    "verification_ms",
    "cleanup_ms",
    "max_abs_error",
)


class NativeUnavailable(RuntimeError):
    """An explicitly requested native capability is unavailable."""


def require_unprofiled_native_config(config: Any) -> None:
    """Reject the external-profiler selection used by the harness CLI."""
    if (getattr(config, "enable_profiling", False)
            or getattr(config, "profile_mode", "none") not in {None, "none"}
            or getattr(config, "profile_type", "none") not in {None, "none"}):
        raise NativeUnavailable(
            "SKIPPED: The generic harness profiler cannot launch this native MPI child correctly. "
            "Use --profile none for the pair and an explicit per-rank native profiler launch for diagnostics"
        )


@dataclass(frozen=True)
class NativeWorkload:
    backend: str = "nccl"
    schedule: str = "overlap"
    nx: int = 256
    ny: int = 257
    iterations: int = 20
    warmup: int = 2
    ranks: int = 2
    registered_buffers: bool = False
    graph: bool = False
    assert_cuda_aware_mpi: bool = False

    def validate(self) -> None:
        if self.backend not in {"mpi", "nccl", "nvshmem"}:
            raise ValueError("backend must be mpi, nccl, or nvshmem")
        if self.schedule not in {"serialized", "overlap"}:
            raise ValueError("schedule must be serialized or overlap")
        if self.nx < 3 or self.ny < 3 or self.iterations < 1 or self.warmup < 0:
            raise ValueError("Require nx >= 3, ny >= 3, iterations >= 1, and warmup >= 0")
        if self.ranks < 2 or self.ranks > self.ny - 2:
            raise ValueError("Require at least two ranks and at least one owned row per rank")
        if max(self.nx, self.ny, self.iterations, self.warmup, self.ranks) > 2**31 - 1:
            raise ValueError("Native dimensions and iteration counts must fit a signed 32-bit integer")
        if self.backend != "nccl" and (self.registered_buffers or self.graph):
            raise NativeUnavailable("SKIPPED: Registered buffers and graph replay require NCCL")

    def arguments(self) -> list[str]:
        self.validate()
        result = [
            "--backend", self.backend, "--schedule", self.schedule,
            "--nx", str(self.nx), "--ny", str(self.ny),
            "--iterations", str(self.iterations), "--warmup", str(self.warmup),
        ]
        if self.registered_buffers:
            result.append("--registered-buffers")
        if self.graph:
            result.append("--graph")
        if self.assert_cuda_aware_mpi:
            result.append("--assert-cuda-aware-mpi")
        return result

    @property
    def initial_field_elements(self) -> int:
        """Count the owned and ghost elements across all ranks in one device field."""
        return (self.ny - 2 + 2 * self.ranks) * self.nx


def source_hashes() -> dict[str, str]:
    names = (
        "jacobi_contract.hpp",
        "jacobi_native.cu",
        "Makefile",
        "native_common.py",
        "../../core/common/headers/cuda_capture.cuh",
    )
    return {name: hashlib.sha256((LAB_DIR / name).read_bytes()).hexdigest() for name in names}


def validate_result(result: dict[str, Any], workload: NativeWorkload) -> None:
    expected = {
        "schema": SCHEMA, "status": "passed", "stopping_policy": "fixed_iterations",
        "backend": workload.backend, "schedule": workload.schedule,
        "registered_buffers": workload.registered_buffers, "graph": workload.graph,
        "nx": workload.nx, "ny": workload.ny, "iterations": workload.iterations,
        "warmup": workload.warmup, "ranks": workload.ranks,
        "checked_owned_elements": workload.nx * (workload.ny - 2),
        "checked_halo_elements": 2 * workload.ranks * workload.nx,
    }
    for name, value in expected.items():
        if result.get(name) != value:
            raise RuntimeError(f"Native result field {name!r} differs from the requested workload")
    if workload.backend == "nvshmem":
        for name, components in (("nvshmem_version", 3), ("nvshmem_header_version", 3),
                                 ("openshmem_api_version", 2)):
            value = result.get(name)
            parts = value.split(".") if isinstance(value, str) else []
            if len(parts) != components or any(not part.isascii() or not part.isdecimal() for part in parts):
                raise RuntimeError(
                    f"Native result field {name!r} must contain {components} numeric version components"
                )
    for name in (*NATIVE_METRIC_FIELDS, "allocation_registration_ms", "time_per_iteration_ms"):
        value = result.get(name)
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value < 0:
            raise RuntimeError(f"Native result field {name!r} must be finite and nonnegative")
    if result["steady_ms"] <= 0 or result["time_per_iteration_ms"] <= 0:
        raise RuntimeError("Native timing must be positive")
    if not math.isclose(result["time_per_iteration_ms"] * workload.iterations,
                        result["steady_ms"], rel_tol=1e-8, abs_tol=1e-9):
        raise RuntimeError("Native per-iteration time disagrees with the completed solve")
    if result["max_abs_error"] > 2e-6:
        raise RuntimeError("Native complete-output error exceeds the declared tolerance")
    mapping = result.get("rank_mapping")
    if not isinstance(mapping, list) or len(mapping) != workload.ranks or any(not isinstance(row, dict) for row in mapping):
        raise RuntimeError("Native result is missing rank coverage")
    if {row.get("rank") for row in mapping} != set(range(workload.ranks)):
        raise RuntimeError("Native result has incomplete or duplicate ranks")
    if sum(row.get("owned_rows", 0) for row in mapping) != workload.ny - 2:
        raise RuntimeError("Native rank decomposition does not cover the mesh")
    read_rank_device_roster(mapping)


def read_rank_device_roster(mapping: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Read actual rank-local CUDA identities while accepting older rank mappings."""
    fields = {"device_uuid", "device_model", "shared_group_size"}
    if not any(fields & row.keys() for row in mapping):
        return []

    ranks = len(mapping)
    devices = {}
    for row in mapping:
        rank = row.get("rank")
        ordinal = row.get("device_ordinal")
        uuid = row.get("device_uuid")
        model = row.get("device_model")
        group_size = row.get("shared_group_size")
        if (
            type(rank) is not int or not 0 <= rank < ranks or rank in devices
            or type(ordinal) is not int or ordinal < 0
            or not isinstance(uuid, str)
            or not isinstance(model, str) or not model.strip() or not model.isprintable()
            or type(group_size) is not int or not 1 <= group_size <= ranks
        ):
            raise RuntimeError("Native Jacobi result has incomplete rank device identities")
        try:
            parsed = UUID(uuid)
        except ValueError as exc:
            raise RuntimeError("Native Jacobi result has an invalid rank device UUID") from exc
        if not parsed.int or str(parsed) != uuid:
            raise RuntimeError("Native Jacobi result has an invalid rank device UUID")
        devices[rank] = {
            "rank": rank, "ordinal": ordinal, "uuid": uuid, "model": model.strip(),
            "shared_group_size": group_size,
        }
    if len({device["uuid"] for device in devices.values()}) != ranks:
        raise RuntimeError("Native Jacobi result assigns one CUDA device UUID to multiple ranks")
    single_node = all(device["shared_group_size"] == ranks for device in devices.values())
    return [{**devices[rank], "single_node": single_node} for rank in range(ranks)]


def _capture_records_with_timing(stdout: str, time_per_iteration_ms: float) -> list[str]:
    lines = stdout.splitlines()
    timing_prefix = "TIME_MS: "
    timings = [
        (index, line.removeprefix(timing_prefix))
        for index, line in enumerate(lines)
        if line.startswith(timing_prefix)
    ]
    if len(timings) != 1:
        raise RuntimeError("Native process must report exactly one TIME_MS value")
    timing_index, value = timings[0]
    try:
        reported_ms = float(value)
    except ValueError as exc:
        raise RuntimeError("Native TIME_MS must be a finite positive number") from exc
    if not math.isfinite(reported_ms) or reported_ms <= 0:
        raise RuntimeError("Native TIME_MS must be a finite positive number")
    if reported_ms != time_per_iteration_ms:
        raise RuntimeError("Native TIME_MS disagrees with the retained time_per_iteration_ms")
    capture_records = [line for line in lines if line.startswith("AISP_CAPTURE_V1 ")]
    if not capture_records or timing_index >= lines.index(capture_records[0]):
        raise RuntimeError("Native timing must be reported before capture records")
    return capture_records


def invoke_native(
    workload: NativeWorkload,
    *,
    binary: Path,
    json_out: Path,
    dump_output: Path | None = None,
    dump_input: Path | None = None,
    capture_dir: Path | None = None,
    launcher: str = "mpirun",
    launcher_args: tuple[str, ...] = (),
    cooperative_cancellation: bool = False,
) -> dict[str, Any]:
    """Run to completion and validate fresh named dumps or measured capture artifacts."""
    arguments = workload.arguments()
    binary = binary.resolve()
    json_out = json_out.resolve()
    dump_input = dump_input.resolve() if dump_input is not None else None
    dump_output = dump_output.resolve() if dump_output is not None else None
    if dump_input is not None and dump_output is None:
        raise ValueError("Native input capture requires a complete-output artifact")
    paths = [json_out, *(path for path in (dump_input, dump_output) if path is not None)]
    if len(set(paths)) != len(paths):
        raise ValueError("Native result, input, and output artifacts must use different paths")
    if capture_dir is None and dump_input is not None:
        capture_dir = dump_input.parent
    capture_paths = None
    if capture_dir is not None:
        capture_dir = capture_dir.resolve()
        capture_input = capture_dir / "input_initial_fields.bin"
        capture_output = capture_dir / "output_final_mesh.bin"
        capture_paths = (capture_input, capture_output)
        if (
            json_out in capture_paths
            or dump_input == capture_output
            or dump_output == capture_input
        ):
            raise ValueError("Native result and capture tensors must use different paths")
        paths.extend(capture_paths)
    if not binary.is_file():
        raise NativeUnavailable(f"SKIPPED: Native binary is missing. Build {LAB_DIR}/jacobi_native first")
    receipt_path = binary.with_name(binary.name + ".build.json")
    if not receipt_path.is_file():
        raise RuntimeError("Native build provenance is missing. Rebuild with the lab Makefile")
    build = json.loads(receipt_path.read_text())
    binary_hash = hashlib.sha256(binary.read_bytes()).hexdigest()
    sources = source_hashes()
    if build.get("schema") != "multi_gpu_communication.build.v1" or build.get("binary_sha256") != binary_hash:
        raise RuntimeError("Native binary differs from its build receipt. Rebuild before running")
    for name in (
        "jacobi_contract.hpp",
        "jacobi_native.cu",
        "Makefile",
        "../../core/common/headers/cuda_capture.cuh",
    ):
        current_hash = sources[name]
        if build.get("source_sha256", {}).get(name) != current_hash:
            raise RuntimeError(f"Native source {name} changed after the binary was built. Rebuild before running")
    if workload.backend == "nccl" and not build.get("with_nccl"):
        raise NativeUnavailable("SKIPPED: The native build does not include NCCL")
    if workload.backend == "nvshmem" and not build.get("with_nvshmem"):
        raise NativeUnavailable("SKIPPED: The native build does not include NVSHMEM")
    executable = shutil.which(launcher)
    if executable is None:
        raise NativeUnavailable(f"SKIPPED: MPI launcher {launcher!r} is unavailable")
    for path in dict.fromkeys(paths):
        if path.exists():
            raise FileExistsError(f"Refusing to reuse an existing native artifact: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
    command = [executable, *launcher_args, "-np", str(workload.ranks), str(binary),
               *arguments, "--json-out", str(json_out)]
    if dump_output is not None:
        command.extend(["--dump-output", str(dump_output)])
    if dump_input is not None:
        command.extend(["--dump-input", str(dump_input)])
    environment = os.environ.copy()
    environment.pop("AISP_CAPTURE_DIR", None)
    if capture_dir is not None:
        environment["AISP_CAPTURE_DIR"] = str(capture_dir)
    if cooperative_cancellation and os.name == "posix":
        # MPI owns its ranks, which can have their own process groups.
        captured = run_cooperative_process(
            command, env=environment, start_new_session=False, cancellation_signal=signal.SIGTERM,
        )
        completed = subprocess.CompletedProcess(
            command, captured["returncode"], captured["stdout"], captured["stderr"],
        )
    else:
        completed = subprocess.run(command, capture_output=True, text=True, check=False, env=environment)
    if completed.returncode != 0:
        reason = extract_native_skip_reason(completed.stdout, completed.stderr, exit_code=completed.returncode)
        if reason is not None:
            raise NativeUnavailable(f"SKIPPED: {reason}")
        raise RuntimeError(
            f"Native MPI subprocess exited with code {completed.returncode}\n"
            f"{completed.stdout}\n{completed.stderr}"
        )
    if not json_out.is_file():
        raise RuntimeError("The native process exited without its requested result artifact")
    if hashlib.sha256(binary.read_bytes()).hexdigest() != binary_hash or source_hashes() != sources:
        raise RuntimeError("Native source or binary changed during MPI execution")
    result = json.loads(json_out.read_text())
    validate_result(result, workload)
    output_bytes = workload.nx * workload.ny * 4
    input_bytes = 2 * workload.initial_field_elements * 4
    if dump_output is not None:
        if not dump_output.is_file() or dump_output.stat().st_size != output_bytes:
            raise RuntimeError("The native process did not retain the complete timed float32 output")
    if dump_input is not None:
        if not dump_input.is_file() or dump_input.stat().st_size != input_bytes:
            raise RuntimeError("The native process did not retain both complete starting fields")
    if capture_paths is not None:
        capture_input, capture_output = capture_paths
        if not capture_input.is_file() or capture_input.stat().st_size != input_bytes:
            raise RuntimeError("The native capture helper did not retain both complete starting fields")
        if not capture_output.is_file() or capture_output.stat().st_size != output_bytes:
            raise RuntimeError("The native capture helper did not retain the complete timed output")
        result["capture_records"] = _capture_records_with_timing(
            completed.stdout, result["time_per_iteration_ms"]
        )
    result["source_sha256"] = sources
    result["build"] = build
    result["binary_sha256"] = binary_hash
    result["command"] = command
    result["process_exit_code"] = completed.returncode
    json_out.write_text(json.dumps(result, indent=2) + "\n")
    return result
