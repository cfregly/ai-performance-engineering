"""Utilities for wrapping standalone CUDA binaries in the benchmark harness.

The chapter Makefiles build architecture-specific executables such as
``baseline_hbm3e_copy_sm100``. This helper compiles the requested binary (if
needed) and measures it by launching the executable from Python so the result
can participate in the standardized harness / metrics pipeline.

Opted-in binaries emit complete inputs and outputs after their device timing
region. Direct verification captures those tensors from the measured invocation.
The separate -DVERIFY=1 build remains available through run_verify() for
checksum diagnostics.
"""

from __future__ import annotations

import math
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Literal, Optional, Sequence

import torch

from core.benchmark.detect_sm import SM_MAP
from core.benchmark.skip_reason import extract_native_skip_reason
from core.benchmark.timing_parser import parse_kernel_time_ms
from core.benchmark.tma_checks import require_tma_instructions
from core.benchmark.verification import simple_signature
from core.benchmark.verification_mixin import VerificationPayloadMixin
from core.harness.benchmark_harness import (
    BaseBenchmark,
    BenchmarkConfig,
    _benchmark_child_preexec,
    _cleanup_process_group,
    _terminate_process_group,
)
from core.harness.cuda_capabilities import pipeline_runtime_allowed
from core.profiling import gpu_telemetry
from core.utils.cooperative_subprocess import defer_process_signals, unwind_on_process_termination
from core.utils.exception_notes import add_exception_note
from core.utils.launch_ownership import (
    mark_launch_environment,
    reap_remaining_launch_processes,
    terminate_marked_launch_processes,
)

# Default regex for parsing VERIFY_CHECKSUM from stdout
VERIFY_CHECKSUM_REGEX = r"VERIFY_CHECKSUM:\s*([0-9.eE+-]+)"

ARCH_SUFFIX = {
    "sm_100": "_sm100",
    "sm_103": "_sm103",
    "sm_120": "_sm120",
    "sm_121": "_sm121",
}
SUPPORTED_CAPABILITY_ARCH = {
    capability: architecture
    for capability, architecture in SM_MAP.items()
    if architecture in ARCH_SUFFIX
}


def _confirm_full_gpu_uuids(devices: list[dict]) -> list[dict]:
    """Confirm native CUDA UUIDs identify full GPUs on the measuring host."""
    # Bare CUDA UUIDs can belong to MIG compute instances. Preserve raw device
    # identities when NVML cannot confirm the complete full-GPU assignment.
    nvml = gpu_telemetry.pynvml
    if not devices or nvml is None or any(device.get("single_node") is False for device in devices):
        return devices
    confirmed = []
    try:
        gpu_telemetry._ensure_nvml_initialized()
        for device in devices:
            uuid = f"GPU-{device['uuid']}"
            handle = nvml.nvmlDeviceGetHandleByUUID(uuid)
            observed_uuid = gpu_telemetry.normalize_gpu_uuid(nvml.nvmlDeviceGetUUID(handle))
            if observed_uuid != uuid:
                return devices
            confirmed.append({**device, "uuid": uuid})
    except (RuntimeError, UnicodeError, nvml.NVMLError):
        return devices
    return confirmed


@unwind_on_process_termination()
def _run_subprocess_capture(
    args: Sequence[str],
    *,
    cwd: Path,
    timeout: Optional[int],
    env_overrides: Optional[dict[str, str]] = None,
) -> subprocess.CompletedProcess[str]:
    """Run a subprocess while capturing stdout/stderr without pipe breakage.

    Use temporary files instead of PIPE to avoid BrokenPipe when the parent
    stdout is detached (e.g., queue runner sessions).

    Cancellation re-raises the original exception with a
    ``native_subprocess_receipt`` containing the reaped child's command,
    return code, stdout, and stderr. It also writes those streams to the
    current owner streams so direct and isolated-runner logs retain them.
    """
    env = os.environ.copy()
    owner_run_id = str(os.environ.get("AISP_BENCHMARK_OWNER_RUN_ID", "")).strip()
    owner_pid = str(os.environ.get("AISP_BENCHMARK_OWNER_PID", "")).strip()
    if owner_run_id:
        env.setdefault("AISP_BENCHMARK_OWNER_RUN_ID", owner_run_id)
    if owner_pid:
        env.setdefault("AISP_BENCHMARK_OWNER_PID", owner_pid)
    if env_overrides:
        env.update(env_overrides)
    launch_owner_marker = mark_launch_environment(env)
    command = list(args)
    with tempfile.TemporaryFile() as stdout_file, tempfile.TemporaryFile() as stderr_file:
        process: subprocess.Popen[bytes] | None = None

        def captured_result(child: subprocess.Popen[bytes]) -> subprocess.CompletedProcess[str]:
            stdout_file.seek(0)
            stderr_file.seek(0)
            stdout = stdout_file.read().decode("utf-8", errors="replace")
            stderr = stderr_file.read().decode("utf-8", errors="replace")
            return subprocess.CompletedProcess(
                args=command,
                returncode=getattr(child, "returncode", None),
                stdout=stdout,
                stderr=stderr,
            )

        def stop_owned_processes(child: subprocess.Popen[bytes], error: BaseException) -> None:
            _terminate_process_group(child, child.pid, grace_seconds=2.0)
            for detail in terminate_marked_launch_processes(
                launch_owner_marker,
                excluded_pids={child.pid, os.getpid()},
                grace_seconds=2.0,
                owner_label="native benchmark",
            ):
                add_exception_note(error, detail)

        try:
            with defer_process_signals():
                process = subprocess.Popen(
                    command,
                    cwd=cwd,
                    stdout=stdout_file,
                    stderr=stderr_file,
                    env=env,
                    preexec_fn=_benchmark_child_preexec,
                )
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            if process is None:
                raise
            with defer_process_signals():
                stop_owned_processes(process, exc)
                completed = captured_result(process)
                exc.output = completed.stdout
                exc.stderr = completed.stderr
            raise
        except BaseException as exc:
            if process is None:
                raise
            with defer_process_signals():
                stop_owned_processes(process, exc)
                completed = captured_result(process)
                setattr(exc, "native_subprocess_receipt", completed)
                for stream_name, stream, content in (
                    ("stdout", sys.stdout, completed.stdout),
                    ("stderr", sys.stderr, completed.stderr),
                ):
                    if not content:
                        continue
                    try:
                        stream.write(content)
                        stream.flush()
                    except Exception as stream_exc:
                        detail = (
                            f"Could not retain native subprocess {stream_name}: "
                            f"{type(stream_exc).__name__}: {stream_exc}"
                        )
                        add_note = getattr(exc, "add_note", None)
                        if callable(add_note):
                            add_note(detail)
                        else:
                            failures = list(
                                getattr(exc, "native_subprocess_log_errors", ())
                            )
                            failures.append(detail)
                            setattr(
                                exc,
                                "native_subprocess_log_errors",
                                tuple(failures),
                            )
            raise
        with defer_process_signals():
            cleanup_errors = reap_remaining_launch_processes(launch_owner_marker, owner_label="native benchmark")
            _cleanup_process_group(process.pid)
            completed = captured_result(process)
            if cleanup_errors:
                error = RuntimeError(" | ".join(cleanup_errors))
                setattr(error, "native_subprocess_receipt", completed)
                raise error
        return completed


def _extract_binary_skip_message(completed: subprocess.CompletedProcess[str]) -> Optional[str]:
    """Return a canonical skip message for the binary exit-code contract."""
    reason = extract_native_skip_reason(completed.stdout, completed.stderr, exit_code=completed.returncode)
    return f"SKIPPED: {reason}" if reason is not None else None


def detect_supported_arch() -> str:
    """Infer the CUDA architecture for building binaries from the active GPU."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device required to benchmark CUDA binaries")
    
    major, minor = torch.cuda.get_device_capability()
    architecture = SUPPORTED_CAPABILITY_ARCH.get((major, minor))
    if architecture is not None:
        return architecture
    
    raise RuntimeError(
        f"Unsupported compute capability {major}.{minor}. "
        f"Supported architectures: {sorted(ARCH_SUFFIX)}"
    )


@dataclass
class BinaryRunResult:
    """Holds metrics parsed from a CUDA binary execution."""
    time_ms: Optional[float]
    raw_stdout: str
    raw_stderr: str


_CAPTURE_DTYPES: dict[str, tuple[torch.dtype, int]] = {
    "float16": (torch.float16, 2),
    "float32": (torch.float32, 4),
    "float64": (torch.float64, 8),
    "bfloat16": (torch.bfloat16, 2),
    "int8": (torch.int8, 1),
    "uint8": (torch.uint8, 1),
    "int16": (torch.int16, 2),
    "int32": (torch.int32, 4),
    "int64": (torch.int64, 8),
}


@dataclass(frozen=True)
class NativeTensorCaptureSpec:
    """Declare one complete tensor emitted by a native performance binary."""

    name: str
    dtype: str
    shape: tuple[int, ...]

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", self.name):
            raise ValueError(f"Invalid native capture tensor name: {self.name!r}")
        if self.dtype not in _CAPTURE_DTYPES:
            raise ValueError(
                f"Unsupported native capture dtype {self.dtype!r}. "
                f"Supported dtypes: {sorted(_CAPTURE_DTYPES)}"
            )
        if not self.shape or any(
            isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0
            for dim in self.shape
        ):
            raise ValueError(f"Native capture shape must contain positive dimensions: {self.shape!r}")

    @property
    def torch_dtype(self) -> torch.dtype:
        return _CAPTURE_DTYPES[self.dtype][0]

    @property
    def numel(self) -> int:
        result = 1
        for dim in self.shape:
            result *= int(dim)
        return result

    @property
    def byte_count(self) -> int:
        return self.numel * _CAPTURE_DTYPES[self.dtype][1]


@dataclass(frozen=True)
class NativeCaptureSpec:
    """Opt in to full-tensor capture from the native performance executable."""

    inputs: tuple[NativeTensorCaptureSpec, ...]
    outputs: tuple[NativeTensorCaptureSpec, ...]
    protocol_version: int = 1

    def __post_init__(self) -> None:
        if self.protocol_version != 1:
            raise ValueError("Only native capture protocol version 1 is supported")
        if not self.inputs:
            raise ValueError("Native capture requires at least one input tensor")
        if not self.outputs:
            raise ValueError("Native capture requires at least one output tensor")
        names = [spec.name for spec in (*self.inputs, *self.outputs)]
        if len(names) != len(set(names)):
            raise ValueError(f"Native capture tensor names must be unique: {names!r}")


class CudaBinaryBenchmark(VerificationPayloadMixin, BaseBenchmark):
    """Benchmark wrapper that builds and runs a CUDA executable.
    
    Supports two build modes and an opt-in runtime capture:
    - Perf mode (default): No -DVERIFY flag, optimized for timing
    - Verify mode: Built with -DVERIFY=1, emits checksums for verification
    - Full capture: The perf binary writes declared tensors after device timing
    
    Attributes:
        verify_checksum_regex: Regex pattern for parsing VERIFY_CHECKSUM from stdout
        _verify_checksum: Last parsed verify checksum (None if not in verify mode)
        _verify_exec_path: Path to verify-mode binary (separate from perf binary)
    """

    # The signature for CUDA binaries encodes workload parameters (e.g., bytes, M/N/K).
    # There are no meaningful Python tensor inputs to validate against those parameters.
    parameter_signature_only: bool = True
    _is_deterministic: bool = True
    allowed_benchmark_fn_antipatterns = ("io",)
    # Opt in only when the Makefile provides <binary>_profile<arch suffix>
    # and that build marks the complete timed workload with this NVTX range.
    ncu_profile_nvtx_include: Optional[str] = None
    
    def __init__(
        self,
        chapter_dir: Path,
        binary_name: str,
        friendly_name: str,
        *,
        iterations: int = 3,
        warmup: int = 5,
        timeout_seconds: int = 15,
        run_args: Sequence[str] = (),
        requires_pipeline_api: bool = False,
        require_tma_instructions: bool = False,
        workload_params: Optional[dict] = None,
        time_regex: Optional[str] = None,
        verify_checksum_regex: Optional[str] = None,
        capture_spec: Optional[NativeCaptureSpec] = None,
    ) -> None:
        super().__init__()
        self.chapter_dir = chapter_dir
        self.binary_name = binary_name
        self.friendly_name = friendly_name
        self.iterations = iterations
        self.time_regex = time_regex  # Custom regex for parsing timing output
        self.warmup = warmup
        self.timeout_seconds = timeout_seconds
        self.run_args = list(run_args)
        self.requires_pipeline_api = requires_pipeline_api
        self.require_tma_instructions = require_tma_instructions
        self.use_reported_time = True
        self._workload_params = workload_params or {}
        self.capture_spec = capture_spec
        
        # Verify mode support
        self.verify_checksum_regex = verify_checksum_regex or VERIFY_CHECKSUM_REGEX
        self._verify_checksum_pattern = re.compile(self.verify_checksum_regex)
        self._verify_checksum: Optional[float] = None
        self._verify_exec_path: Optional[Path] = None
        self._profile_exec_path: Optional[Path] = None
        
        self.arch: Optional[str] = None
        self.exec_path: Optional[Path] = None
        self._last_result: Optional[BinaryRunResult] = None
        self._capture_tempdir: Optional[tempfile.TemporaryDirectory[str]] = None
        self._captured_inputs: Optional[dict[str, torch.Tensor]] = None
        self._captured_outputs: Optional[dict[str, torch.Tensor]] = None
        self._native_capture_receipt: Optional[dict[str, object]] = None
        self._capture_next_invocation = False
        self._native_sample_times_ms: list[float] = []
    
    # ------------------------------------------------------------------ Helper API
    def _build_binary(self, verify_mode: bool = False, *, profile_mode: bool = False) -> Path:
        """Compile the requested CUDA binary.
        
        Args:
            verify_mode: If True, build with -DVERIFY=1 flag for verification
            profile_mode: Build a separate NVTX-enabled profiling executable.
            
        Returns:
            Path to the built binary
        """
        if verify_mode and profile_mode:
            raise ValueError("Verification and profiling builds must be separate")
        self.arch = detect_supported_arch()
        suffix = ARCH_SUFFIX[self.arch]
        
        # Verify builds get a _verify suffix to keep them separate
        if verify_mode:
            target = f"{self.binary_name}_verify{suffix}"
        elif profile_mode:
            target = f"{self.binary_name}_profile{suffix}"
        else:
            target = f"{self.binary_name}{suffix}"
        
        build_cmd = ["make", f"ARCH={self.arch}", target]
        if verify_mode:
            build_cmd.append("VERIFY=1")
        elif profile_mode:
            build_cmd.append("NVTX_ENABLED=1")
        elif self.capture_spec is not None:
            build_cmd.append("NVTX_ENABLED=0")
        
        try:
            completed = _run_subprocess_capture(
                build_cmd,
                cwd=self.chapter_dir,
                timeout=60,  # 60 second timeout - CUDA compilation can take time for complex kernels
            )
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"Build timeout: {target} compilation exceeded 60 seconds")
        
        if completed.returncode != 0:
            raise RuntimeError(
                f"Failed to build {target} (arch={self.arch}).\n"
                f"stdout:\n{completed.stdout}\n"
                f"stderr:\n{completed.stderr}"
            )
        
        path = self.chapter_dir / target
        if not path.exists():
            raise FileNotFoundError(f"Built binary not found at {path}")
        
        if verify_mode:
            self._verify_exec_path = path
        elif profile_mode:
            self._profile_exec_path = path
        else:
            self.exec_path = path
            if self.require_tma_instructions:
                require_tma_instructions(self.exec_path)
        
        return path

    def get_ncu_profile_command(self) -> tuple[list[str], str]:
        """Build the explicitly marked child workload, preserving the timing binary."""
        selection = self.ncu_profile_nvtx_include
        if not isinstance(selection, str) or not selection.strip():
            raise RuntimeError(
                f"{self.binary_name} needs an explicit ncu_profile_nvtx_include "
                "and a separate NVTX-enabled _profile build; a Python parent "
                "range cannot select CUDA kernels in a compiled child process."
            )
        executable = self._build_binary(profile_mode=True)
        return [str(executable), *map(str, self.run_args)], selection
    
    def _build_binary_verify(self) -> Path:
        """Build the verify-mode binary with -DVERIFY=1.
        
        Returns:
            Path to the verify binary
        """
        return self._build_binary(verify_mode=True)
    
    def _run_verify(self) -> Optional[float]:
        """Run the verify binary and parse checksum from stdout.
        
        Returns:
            Parsed checksum, or None if not found
        """
        if self._verify_exec_path is None:
            raise RuntimeError("Verify binary not built (call _build_binary_verify first)")
        
        try:
            completed = _run_subprocess_capture(
                [str(self._verify_exec_path), *self.run_args],
                cwd=self.chapter_dir,
                timeout=self.timeout_seconds,
            )
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"Verify timeout: {self._verify_exec_path.name} exceeded {self.timeout_seconds} seconds")
        
        if completed.returncode != 0:
            skip_message = _extract_binary_skip_message(completed)
            if skip_message is not None:
                raise RuntimeError(skip_message)
            raise RuntimeError(
                f"Verify binary {self._verify_exec_path.name} exited with code {completed.returncode}.\n"
                f"stdout:\n{completed.stdout}\n"
                f"stderr:\n{completed.stderr}"
            )
        
        # Parse checksum from stdout
        match = self._verify_checksum_pattern.search(completed.stdout)
        if match:
            self._verify_checksum = float(match.group(1))
            return self._verify_checksum
        
        return None
    
    def check_perf_binary_clean(self) -> tuple[bool, Optional[str]]:
        """Check that perf binary doesn't contain VERIFY symbols.
        
        Uses nm to inspect the binary for VERIFY-related symbols.
        Perf binaries should NOT have any VERIFY code paths.
        
        Returns:
            Tuple of (is_clean, error_message)
        """
        if self.exec_path is None:
            return False, "Perf binary not built"
        
        try:
            # Use nm to list symbols
            completed = subprocess.run(
                ["nm", str(self.exec_path)],
                capture_output=True,
                text=True,
                timeout=10,
            )
            
            if completed.returncode != 0:
                # nm might fail on some binaries, skip check
                return True, None
            
            # Check for VERIFY-related symbols
            verify_patterns = [
                r"VERIFY",
                r"verify_checksum",
                r"_verify_sum",
            ]
            
            for pattern in verify_patterns:
                if re.search(pattern, completed.stdout, re.IGNORECASE):
                    return False, f"Found VERIFY symbol matching '{pattern}' in perf binary"
            
            return True, None
            
        except (subprocess.TimeoutExpired, FileNotFoundError):
            # If nm not available or times out, skip check
            return True, None
    
    @staticmethod
    def _sha256_file(path: Path) -> str:
        digest = sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _clear_native_capture(self) -> None:
        self._captured_inputs = None
        self._captured_outputs = None
        self._native_capture_receipt = None
        self._subprocess_native_capture_receipt = None
        if getattr(self, "_capture_tempdir", None) is not None:
            self._capture_tempdir.cleanup()
            self._capture_tempdir = None

    def _load_native_capture(
        self,
        *,
        capture_dir: Path,
        stdout: str,
        provenance: Literal["measured_invocation", "fresh_replay"],
        binary_sha256: str,
        time_ms: float,
    ) -> None:
        capture_spec = self.capture_spec
        if capture_spec is None:
            raise RuntimeError("Native capture was requested without a capture_spec")

        timed_repeats = self._workload_params.get("timed_iterations")
        if timed_repeats is not None:
            counts = re.findall(r"(?m)^AISP_TIMED_REPEATS: (\d+)$", stdout)
            if len(counts) != 1 or int(counts[0]) != timed_repeats or timed_repeats < 1:
                raise RuntimeError(
                    f"Native timed repeat count differs from the declared workload: "
                    f"reported={counts}, expected={timed_repeats}"
                )

        declared: dict[tuple[str, str], NativeTensorCaptureSpec] = {}
        for role, specs in (("input", capture_spec.inputs), ("output", capture_spec.outputs)):
            for spec in specs:
                declared[(role, spec.name)] = spec

        records: dict[tuple[str, str], dict[str, str]] = {}
        for line in stdout.splitlines():
            if not line.startswith("AISP_CAPTURE_V1 "):
                continue
            fields: dict[str, str] = {}
            for token in line.split()[1:]:
                if "=" not in token:
                    raise RuntimeError(f"Malformed native capture record: {line!r}")
                key, value = token.split("=", 1)
                if key in fields:
                    raise RuntimeError(f"Duplicate field in native capture record: {key!r}")
                fields[key] = value
            role = fields.get("role", "")
            name = fields.get("name", "")
            key = (role, name)
            if role not in {"input", "output"} or not name:
                raise RuntimeError(f"Malformed native capture role/name: {line!r}")
            if key in records:
                raise RuntimeError(f"Duplicate native capture record for {role} tensor {name!r}")
            records[key] = fields

        if set(records) != set(declared):
            missing = sorted(set(declared) - set(records))
            extra = sorted(set(records) - set(declared))
            raise RuntimeError(
                f"Native capture tensor set mismatch: missing={missing}, extra={extra}"
            )

        captured_inputs: dict[str, torch.Tensor] = {}
        captured_outputs: dict[str, torch.Tensor] = {}
        tensor_receipts: list[dict[str, object]] = []
        for (role, name), spec in declared.items():
            fields = records[(role, name)]
            expected_shape = ",".join(str(int(dim)) for dim in spec.shape)
            expected_file = f"{role}_{name}.bin"
            expected_fields = {
                "role": role,
                "name": name,
                "dtype": spec.dtype,
                "shape": expected_shape,
                "bytes": str(spec.byte_count),
                "file": expected_file,
                "phase": "post_timing",
                "build": "perf",
            }
            for field_name, expected_value in expected_fields.items():
                if fields.get(field_name) != expected_value:
                    raise RuntimeError(
                        f"Native capture {role} tensor {name!r} declared {field_name}="
                        f"{fields.get(field_name)!r}, expected {expected_value!r}"
                    )

            tensor_path = capture_dir / expected_file
            if not tensor_path.is_file():
                raise RuntimeError(f"Native capture file is missing: {tensor_path}")
            observed_bytes = tensor_path.stat().st_size
            if observed_bytes != spec.byte_count:
                raise RuntimeError(
                    f"Native capture {role} tensor {name!r} has {observed_bytes} bytes, "
                    f"expected {spec.byte_count}"
                )
            tensor_sha256 = self._sha256_file(tensor_path)
            tensor = torch.from_file(
                str(tensor_path),
                shared=False,
                size=spec.numel,
                dtype=spec.torch_dtype,
            ).clone().reshape(spec.shape)
            destination = captured_inputs if role == "input" else captured_outputs
            destination[name] = tensor
            tensor_receipts.append(
                {
                    "role": role,
                    "name": name,
                    "dtype": spec.dtype,
                    "shape": list(spec.shape),
                    "bytes": observed_bytes,
                    "sha256": tensor_sha256,
                }
            )

        self._captured_inputs = captured_inputs
        self._captured_outputs = captured_outputs
        self._native_capture_receipt = {
            "protocol": "fresh_perf_full_output_v1",
            "protocol_version": capture_spec.protocol_version,
            "provenance": provenance,
            "measured_invocation": provenance == "measured_invocation",
            "binary": str(self.exec_path),
            "binary_sha256": binary_sha256,
            "run_args": list(self.run_args),
            "reported_time_ms": float(time_ms),
            "timing_reported_before_capture": True,
            "output_scope": "final_state_per_invocation",
            "build_mode": "perf",
            "input_bytes": sum(spec.byte_count for spec in capture_spec.inputs),
            "output_bytes": sum(spec.byte_count for spec in capture_spec.outputs),
            "tensors": tensor_receipts,
        }
        if timed_repeats is not None:
            self._native_capture_receipt["timed_repeats"] = timed_repeats

    def _run_once(
        self,
        *,
        capture_provenance: Optional[Literal["measured_invocation", "fresh_replay"]] = None,
    ) -> BinaryRunResult:
        """Execute the performance binary and parse its reported device time."""
        if self.exec_path is None:
            raise RuntimeError("Executable path not set (build step missing)")

        capture_dir: Optional[Path] = None
        # Only this invocation can select the destination for captured tensors.
        env_overrides = {"AISP_CAPTURE_DIR": ""}
        binary_sha256_before: Optional[str] = None
        if capture_provenance is not None:
            if self.capture_spec is None:
                raise RuntimeError("Native capture provenance requested without a capture_spec")
            self._clear_native_capture()
            self._capture_tempdir = tempfile.TemporaryDirectory(
                prefix=f"aisp-{self.binary_name}-capture-"
            )
            capture_dir = Path(self._capture_tempdir.name)
            env_overrides["AISP_CAPTURE_DIR"] = str(capture_dir)
            binary_sha256_before = self._sha256_file(self.exec_path)

        try:
            completed = _run_subprocess_capture(
                [str(self.exec_path), *self.run_args],
                cwd=self.chapter_dir,
                timeout=self.timeout_seconds,
                env_overrides=env_overrides,
            )
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"Execution timeout: {self.exec_path.name} exceeded {self.timeout_seconds} seconds")
        
        if completed.returncode != 0:
            skip_message = _extract_binary_skip_message(completed)
            if skip_message is not None:
                raise RuntimeError(skip_message)
            raise RuntimeError(
                f"Native subprocess exited with code {completed.returncode}: {self.exec_path.name}\n"
                f"stdout:\n{completed.stdout}\n"
                f"stderr:\n{completed.stderr}"
            )
        
        time_ms = parse_kernel_time_ms(completed.stdout, self.time_regex)
        if time_ms is None:
            raise RuntimeError(
                f"Could not parse execution time from output of {self.exec_path.name}.\n"
                f"stdout:\n{completed.stdout}"
            )

        if capture_provenance is not None:
            if capture_dir is None or binary_sha256_before is None:
                raise RuntimeError("Native capture directory or binary identity was not initialized")
            capture_start = re.search(r"(?m)^AISP_CAPTURE_V1 ", completed.stdout)
            if capture_start is not None:
                try:
                    time_before_capture = parse_kernel_time_ms(
                        completed.stdout[:capture_start.start()], self.time_regex,
                    )
                except ValueError as exc:
                    raise RuntimeError("Native timing must be reported before capture records") from exc
                if time_before_capture != time_ms:
                    raise RuntimeError("Native timing must be reported before capture records")
            binary_sha256_after = self._sha256_file(self.exec_path)
            if binary_sha256_after != binary_sha256_before:
                raise RuntimeError(
                    "Native performance binary changed during capture: "
                    f"before={binary_sha256_before}, after={binary_sha256_after}"
                )
            self._load_native_capture(
                capture_dir=capture_dir,
                stdout=completed.stdout,
                provenance=capture_provenance,
                binary_sha256=binary_sha256_before,
                time_ms=time_ms,
            )

        return BinaryRunResult(time_ms=time_ms, raw_stdout=completed.stdout, raw_stderr=completed.stderr)
    
    # ------------------------------------------------------------------ Benchmark API
    def setup(self) -> None:
        """Build the executable once before benchmarking."""
        self._clear_native_capture()
        self._capture_next_invocation = False
        self._native_sample_times_ms.clear()
        if self.requires_pipeline_api:
            supported, reason = pipeline_runtime_allowed()
            if not supported:
                raise RuntimeError(f"SKIPPED: CUDA Pipeline API unavailable ({reason})")
        self._build_binary(verify_mode=False)
    
    def prepare_timed_iteration(self) -> None:
        """Request complete input and output capture on the next timed launch."""
        self._capture_next_invocation = self.capture_spec is not None

    def benchmark_fn(self) -> None:
        """Launch the executable and record its runtime."""
        capture = self._capture_next_invocation
        self._capture_next_invocation = False
        self._last_result = None
        if not capture:
            if self._native_capture_receipt is not None:
                self._clear_native_capture()
            self._native_sample_times_ms.clear()
            self._last_result = self._run_once()
            return

        previous = self._native_capture_receipt
        try:
            result = self._run_once(capture_provenance="measured_invocation")
            receipt = self._native_capture_receipt
            if receipt is None:
                raise RuntimeError("Timed native launch did not produce a capture receipt")
            if not math.isfinite(result.time_ms) or result.time_ms <= 0:
                raise RuntimeError("Timed native launch did not report a finite positive device time")
            if previous is not None and any(
                previous[field] != receipt[field]
                for field in ("binary_sha256", "run_args", "tensors")
            ):
                raise RuntimeError("Native binary, inputs, or outputs changed across timed samples")
            if (
                previous is not None
                and previous.get("transfer_cuda_devices") != receipt.get("transfer_cuda_devices")
            ):
                raise RuntimeError("Native CUDA transfer device identities changed across timed samples")
            self._native_sample_times_ms.append(result.time_ms)
            receipt["measured_times_ms"] = list(self._native_sample_times_ms)
            self._last_result = result
        except Exception:
            self._clear_native_capture()
            self._native_sample_times_ms.clear()
            raise

    def capture_verification_payload(self) -> None:
        """Require the opted-in native capture to exist at the end of timing."""
        if self.capture_spec is not None and not self._native_sample_times_ms:
            raise RuntimeError("Native outputs must be captured during the timed invocations")

    def replay_for_verification(self) -> None:
        """Capture diagnostic tensors from a replay outside the reported timing."""
        if self._last_result is None:
            raise RuntimeError("benchmark_fn() must run before native output capture")
        self._native_sample_times_ms.clear()
        self._run_once(capture_provenance="fresh_replay")
    
    def teardown(self) -> None:
        """No runtime resources to release."""
        if getattr(self, "_capture_tempdir", None) is not None:
            self._capture_tempdir.cleanup()
            self._capture_tempdir = None

    def get_verify_inputs(self) -> dict[str, torch.Tensor]:
        """Return captured native inputs, or a legacy checksum placeholder."""
        if getattr(self, "capture_spec", None) is not None:
            if getattr(self, "_captured_inputs", None) is None:
                raise RuntimeError("Native input tensors have not been captured")
            return dict(self._captured_inputs)
        return {"placeholder": torch.zeros(1, dtype=torch.float32)}

    def get_story_metadata(self) -> Optional[dict]:
        metadata = super().get_story_metadata() or {}
        receipt = getattr(self, "_native_capture_receipt", None)
        if receipt is not None and receipt.get("measured_times_ms"):
            devices = receipt.get("transfer_cuda_devices")
            if isinstance(devices, list):
                metadata["transfer_cuda_devices"] = _confirm_full_gpu_uuids(devices)
        return metadata or None

    def get_native_capture_receipt(self) -> Optional[dict[str, object]]:
        """Return custody metadata for the most recent full-tensor capture."""
        receipt = getattr(self, "_subprocess_native_capture_receipt", None)
        if receipt is None:
            receipt = getattr(self, "_native_capture_receipt", None)
        if receipt is None:
            return None
        public_receipt = dict(receipt)
        # Hardware identities travel in story metadata for the raw run only.
        public_receipt.pop("transfer_cuda_devices", None)
        return public_receipt
    
    def get_config(self) -> BenchmarkConfig:
        """Configure harness to use CPU timers (subprocess measures wall time)."""
        return BenchmarkConfig(
            iterations=self.iterations,
            warmup=self.warmup,
            timeout_seconds=self.timeout_seconds,
            device=torch.device("cuda"),
            enable_memory_tracking=False,
            enable_profiling=False,
            # External binaries report their own timing via TIME_MS.
            # The Python harness wraps a process launch, so:
            # - Adaptive iteration scaling would explode (reported TIME_MS is tiny vs process overhead)
            # - CUDA-event vs wall-clock cross-validation is not meaningful
            adaptive_iterations=False,
            cross_validate_timing=False,
        )
    
    def validate_result(self) -> Optional[str]:
        """Ensure we captured at least one timing measurement."""
        if self._last_result is None:
            return "Binary did not execute"
        if self._last_result.time_ms is None or self._last_result.time_ms <= 0:
            return f"Invalid runtime parsed: {self._last_result.time_ms} ms"
        return None
    
    def get_input_signature(self) -> dict:
        """MANDATORY: Return input signature for verification.
        
        CUDA binaries have workload parameters baked in at compile time.
        Subclasses MUST either:
        1. Pass workload_params to __init__, OR
        2. Override this method to return explicit parameters
        
        NO AUTO-INFERENCE. NO FALLBACKS. EVERYTHING EXPLICIT.
        
        Common parameters to include:
        - N, M, K: Matrix/vector sizes
        - batch_size, seq_len: Sequence dimensions
        - hidden_dim, num_heads: Model dimensions
        
        Returns:
            Dict with workload parameters (MUST be non-empty)
            
        Raises:
            NotImplementedError: If workload_params not provided and method not overridden
        """
        if self._workload_params:
            params = dict(self._workload_params)
            dtype = params.pop("dtype", "float32")
            batch_size = int(params.pop("batch_size", 1))
            normalized_dims = {k: int(v) for k, v in params.items()}
            return simple_signature(batch_size=batch_size, dtype=dtype, **normalized_dims)
        raise NotImplementedError(
            f"{self.__class__.__name__} must provide workload_params to __init__ or override "
            "get_input_signature(). NO AUTO-INFERENCE. NO FALLBACKS. "
            "Return a dict with workload parameters (e.g., {'M': 4096, 'N': 4096, 'K': 4096})."
        )
    
    def get_output_tolerance(self) -> tuple[float, float]:
        """Verification tolerance for native CUDA outputs.

        Reduced-precision implementations can differ slightly while remaining
        numerically valid. Use dtype-aware tolerances for captured outputs.
        """
        dtype = str(self._workload_params.get("dtype", "float32")).lower()
        if dtype in {"fp4", "nvfp4", "cuda_r_4f_e2m1"}:
            return (1e-1, 1e-2)
        if dtype in {
            "fp8",
            "nvfp8",
            "fp8_e4m3",
            "fp8_e5m2",
            "cuda_r_8f_e4m3",
            "cuda_r_8f_e5m2",
        }:
            return (1e-2, 1e-2)
        if dtype in {"tf32", "tfloat32"}:
            return (1e-2, 1e-2)
        if dtype in {"fp16", "float16", "half", "bf16", "bfloat16"}:
            return (1e-3, 1e-3)
        return (1e-5, 1e-5)
    
    def get_verify_output(self) -> "torch.Tensor | dict[str, torch.Tensor]":
        """Return the complete outputs from the measured invocation."""
        if self._last_result is None:
            raise RuntimeError(
                "get_verify_output() requires the CUDA binary to run before verification"
            )
        if getattr(self, "capture_spec", None) is None:
            raise RuntimeError(
                "Native benchmark has no measured output capture. "
                "The separate checksum build provides diagnostics."
            )
        if getattr(self, "_captured_outputs", None) is None:
            raise RuntimeError("Native output tensors have not been captured")
        if len(self._captured_outputs) == 1:
            return next(iter(self._captured_outputs.values()))
        return dict(self._captured_outputs)
    
    def run_verify(self) -> Optional[float]:
        """Build verify binary and run to get checksum.
        
        Convenience method that builds the verify binary (if not already built)
        and runs it to capture the checksum.
        
        Returns:
            Parsed checksum, or None if not found
        """
        if self._verify_exec_path is None:
            self._build_binary_verify()
        return self._run_verify()
    
    # Convenience accessors -----------------------------------------------------
    @property
    def last_time_ms(self) -> Optional[float]:
        return None if self._last_result is None else self._last_result.time_ms
    
    @property
    def last_stdout(self) -> Optional[str]:
        return None if self._last_result is None else self._last_result.raw_stdout
