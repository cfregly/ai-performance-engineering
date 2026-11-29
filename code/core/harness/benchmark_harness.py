"""Production-grade benchmarking harness with profiling integration.

Provides industry-standard benchmarking using Triton do_bench, PyTorch Timer,
and custom CUDA Events. Supports nsys, ncu, and PyTorch profiler integration.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import importlib
import inspect
import math
import os
import queue
import random
import re
import selectors
import shutil
import signal
import statistics
import shlex
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from contextvars import ContextVar, copy_context
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Literal,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
    cast,
)

import numpy as np
import psutil
import torch

from core.utils.compile_utils import enable_tf32
from core.benchmark.evaluation_provenance import (
    EvaluationFailure,
    EvaluationProvenance,
    finalize_evaluation as finalize_evaluation_provenance,
    start_evaluation,
)
from core.benchmark.skip_reason import extract_benchmark_skip_reason, extract_torchrun_skip_reason
from core.benchmark.verification import (
    OutputToleranceMap,
    get_output_tolerances,
    hash_verification_inputs,
    output_tolerances_from_dict,
    output_tolerances_to_dict,
)
from core.benchmark.verification_mixin import VerificationPayloadMixin
from core.harness.backend_policy import apply_backend_policy, normalize_backend_policy, restore_backend_policy
from core.harness.device_identity_contract import (
    DeviceIdentityContract,
    build_device_identity_expectation,
)
from core.harness.suite_deadline import SuiteDeadlineExceeded
from core.harness.verify_output_codec import deserialize_verify_tensor, snapshot_verify_output
from core.utils.cooperative_subprocess import (
    defer_process_signals,
    reset_child_termination_signals,
    unwind_on_process_termination,
)
from core.utils.exception_notes import add_exception_note
from core.utils.launch_ownership import (
    LAUNCH_OWNER_ENV as _TORCHRUN_OWNER_ENV,
    mark_launch_environment,
    reap_remaining_launch_processes,
    terminate_marked_launch_processes,
)
from core.utils.power_sampling import resolve_full_cuda_nvml_device

if TYPE_CHECKING:
    from core.benchmark.evaluation_provenance import EvaluationContract
    from core.benchmark.verification import VerifyResult
    from core.harness.validity_checks import EnvironmentProbe, EnvironmentValidationResult

# Pydantic is required - fail fast if not available
from core.benchmark.models import (
    BenchmarkResult as PydanticBenchmarkResult,
    BenchmarkRun,
    MemoryStats,
    TimingStats,
    InferenceTimingStats,
    ProfilerArtifacts,
    ProfilerMetrics,
    NsysMetrics,
    NcuMetrics,
    ProtonMetrics,
    TorchMetrics,
    ThroughputStats,
    WorkerExitCleanup,
)
from core.harness.validity_checks import (
    EnvironmentProbe,
    GraphCaptureCheatDetector,
    audit_streams,
    check_rank_execution,
    check_stream_sync_completeness,
)
from core.utils.python_entrypoints import build_repo_python_env, find_repo_root

# Import unified profiling runner
try:
    from core.profiling.profiling_runner import (
        run_nsys_profiling,
        run_ncu_profiling,
        check_nsys_available,
        check_ncu_available,
        run_proton_profiling,
        check_proton_available,
    )
    PROFILING_RUNNER_AVAILABLE = True
except ImportError:
    PROFILING_RUNNER_AVAILABLE = False
    def run_nsys_profiling(
        benchmark: Any,
        benchmark_module: Any,
        benchmark_class: str,
        output_dir: Path,
        config: Any,
        profiler_config: Optional[Any] = None,
        timeout_seconds: Optional[int] = None,
        metrics: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        raise ImportError("profiling_runner not available")
    
    def run_ncu_profiling(
        benchmark: Any,
        benchmark_module: Any,
        benchmark_class: str,
        output_dir: Path,
        config: Any,
        profiler_config: Optional[Any] = None,
        timeout_seconds: Optional[int] = None,
        metrics: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        raise ImportError("profiling_runner not available")
    
    def check_nsys_available() -> bool:
        return False
    
    def check_ncu_available() -> bool:
        return False
    
    def run_proton_profiling(
        benchmark: Any,
        benchmark_module: Any,
        benchmark_class: str,
        output_dir: Path,
        config: Any,
        profiler_config: Optional[Any] = None,
        timeout_seconds: Optional[int] = None,
        metrics: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        raise ImportError("profiling_runner not available")
    
    def check_proton_available() -> bool:
        return False

# Import profiler wrapper
try:
    from core.profiling.profiler_wrapper import create_benchmark_wrapper
    PROFILER_WRAPPER_AVAILABLE = True
except ImportError:
    PROFILER_WRAPPER_AVAILABLE = False

# Import logger
try:
    from core.utils.logger import get_logger
    logger = get_logger(__name__)
    LOGGER_AVAILABLE = True
except ImportError:
    LOGGER_AVAILABLE = False


_NCU_FIRST_CLASS_METRIC_PREFIXES = (
    "ncu_kernel_time_ms",
    "ncu_range_time_ms",
    "ncu_sm_throughput_pct",
    "ncu_dram_throughput_pct",
    "ncu_l2_throughput_pct",
    "ncu_occupancy_pct",
)



def _parse_subprocess_output_tolerances(
    result_dict: Dict[str, Any],
    *,
    declared_output_tolerances: Optional[OutputToleranceMap],
) -> Tuple[bool, Optional[OutputToleranceMap]]:
    """Read a child policy receipt and bind it to any pre-dispatch declaration."""
    if "output_tolerances" not in result_dict:
        if declared_output_tolerances is not None:
            raise ValueError(
                "Subprocess omitted output_tolerances required by the benchmark's "
                "pre-dispatch declaration"
            )
        return False, None

    captured = output_tolerances_from_dict(
        result_dict["output_tolerances"],
        source="subprocess output_tolerances",
    )
    if declared_output_tolerances is not None and captured != declared_output_tolerances:
        raise ValueError(
            "Subprocess output_tolerances do not match the benchmark's pre-dispatch "
            "declaration "
            f"(declared={output_tolerances_to_dict(declared_output_tolerances)!r}, "
            f"captured={output_tolerances_to_dict(captured)!r})"
        )
    return True, captured


def _ncu_metrics_from_flat(ncu_metrics: Dict[str, Any]) -> NcuMetrics:
    """Restore structured NCU metrics without leaking them into raw counters."""
    return NcuMetrics(
        kernel_time_ms=ncu_metrics.get("ncu_kernel_time_ms"),
        range_time_ms=ncu_metrics.get("ncu_range_time_ms"),
        sm_throughput_pct=ncu_metrics.get("ncu_sm_throughput_pct"),
        dram_throughput_pct=ncu_metrics.get("ncu_dram_throughput_pct"),
        l2_throughput_pct=ncu_metrics.get("ncu_l2_throughput_pct"),
        occupancy_pct=ncu_metrics.get("ncu_occupancy_pct"),
        raw_metrics={
            key.replace("ncu_", ""): value
            for key, value in ncu_metrics.items()
            if not key.startswith(_NCU_FIRST_CLASS_METRIC_PREFIXES)
        },
        schemaVersion="1.0",
    )


def _live_process_group_members(pgid: int) -> tuple[list[psutil.Process], bool]:
    """Return non-zombie members and whether the group scan was complete."""
    members: list[psutil.Process] = []
    complete = True
    for process in psutil.process_iter(["pid", "status"]):
        try:
            if os.getpgid(process.pid) != int(pgid):
                continue
            if process.info.get("status") in {psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD}:
                continue
            members.append(process)
        except (psutil.NoSuchProcess, ProcessLookupError):
            continue
        except (PermissionError, psutil.AccessDenied, OSError):
            complete = False
    return members, complete


def _process_group_has_live_members(pgid: int) -> bool:
    members, complete = _live_process_group_members(pgid)
    if members:
        return True
    if complete:
        return False
    try:
        os.killpg(int(pgid), 0)
    except (ProcessLookupError, PermissionError, OSError):
        return False
    return True


def _cleanup_process_group(pgid: Optional[int], *, grace_seconds: float = 2.0) -> None:
    """Terminate any descendants left behind by a subprocess benchmark worker.

    Some runtimes (notably TRT-LLM/OpenMPI helpers) react badly when they are reaped
    from inside the worker process itself. The isolated worker is started in its own
    process group, so the parent harness can clean up that group after stdout/stderr
    have been collected without risking loss of the serialized result payload.
    """
    if pgid is None:
        return

    try:
        os.killpg(int(pgid), signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        return

    grace = max(float(grace_seconds), 0.0)
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline:
        if not _process_group_has_live_members(int(pgid)):
            return
        time.sleep(0.05)

    if not _process_group_has_live_members(int(pgid)):
        return

    try:
        os.killpg(int(pgid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        return

    deadline = time.monotonic() + grace
    while time.monotonic() < deadline:
        if not _process_group_has_live_members(int(pgid)):
            return
        time.sleep(0.05)


def _terminate_process_group(
    process: subprocess.Popen,
    pgid: Optional[int],
    *,
    grace_seconds: float = 2.0,
) -> None:
    """Terminate a timed-out worker group and reap its direct child.

    Reaping only the worker is insufficient: the worker can exit on SIGTERM while
    a compiler, launcher, or benchmark descendant ignores it. Always inspect and
    terminate the entire dedicated process group before collecting the worker.
    """
    _cleanup_process_group(pgid, grace_seconds=grace_seconds)
    try:
        process.wait(timeout=max(float(grace_seconds), 0.1))
    except subprocess.TimeoutExpired:
        try:
            process.kill()
        except (ProcessLookupError, PermissionError, OSError):
            pass
        try:
            process.wait(timeout=max(float(grace_seconds), 0.1))
        except subprocess.TimeoutExpired:
            _emit_harness_warning(
                f"Timed-out benchmark worker {getattr(process, 'pid', 'unknown')} could not be reaped"
            )


def _snapshot_descendant_processes(
    root_pid: int,
    *,
    owner_label: str,
) -> tuple[list[psutil.Process], list[str]]:
    """Retain recursive descendant identities before their parent can exit."""
    errors: list[str] = []
    try:
        descendants = psutil.Process(int(root_pid)).children(recursive=True)
    except psutil.NoSuchProcess:
        descendants = []
    except psutil.AccessDenied:
        descendants = []
        errors.append(f"Could not inspect {owner_label} descendants of PID {root_pid}")
    return descendants, errors


def _terminate_snapshotted_descendants(
    descendants: Sequence[psutil.Process],
    *,
    grace_seconds: float,
    owner_label: str,
) -> list[str]:
    """Terminate previously observed descendants without trusting a reused PID."""
    errors: list[str] = []
    active: list[psutil.Process] = []
    for child in descendants:
        try:
            child.terminate()
            active.append(child)
        except psutil.NoSuchProcess:
            continue
        except psutil.AccessDenied:
            errors.append(f"Could not terminate {owner_label} descendant PID {child.pid}")

    _, remaining = psutil.wait_procs(active, timeout=max(float(grace_seconds), 0.0))
    for child in remaining:
        try:
            child.kill()
        except psutil.NoSuchProcess:
            continue
        except psutil.AccessDenied:
            errors.append(f"Could not kill {owner_label} descendant PID {child.pid}")

    _, remaining = psutil.wait_procs(remaining, timeout=max(float(grace_seconds), 0.0))
    for child in remaining:
        try:
            if child.is_running() and child.status() != psutil.STATUS_ZOMBIE:
                errors.append(
                    f"{owner_label} descendant PID {child.pid} is still running after cleanup"
                )
        except psutil.NoSuchProcess:
            continue
        except psutil.AccessDenied:
            errors.append(f"Could not verify exit of {owner_label} descendant PID {child.pid}")
    return errors


def _process_launch_owner_marker(process: subprocess.Popen) -> str | None:
    """Read the launch marker before terminating a child process."""
    try:
        owner_marker = str(psutil.Process(process.pid).environ().get(_TORCHRUN_OWNER_ENV, "")).strip()
        return owner_marker or None
    except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess, OSError):
        return None


def _terminate_torchrun(
    process: subprocess.Popen,
    *,
    grace_seconds: float,
    owner_marker: Optional[str] = None,
) -> list[str]:
    """Retain owned rank identities before the elastic agent can exit."""
    owner_marker = owner_marker or _process_launch_owner_marker(process)
    descendants, cleanup_errors = _snapshot_descendant_processes(
        process.pid,
        owner_label="torchrun",
    )

    # The launcher forwards SIGTERM to the ranks, each in its own session.
    # Preserve their identities so forced launcher exit cannot orphan a live rank.
    _terminate_process_group(process, process.pid, grace_seconds=grace_seconds)
    cleanup_errors.extend(
        _terminate_snapshotted_descendants(
            descendants,
            grace_seconds=grace_seconds,
            owner_label="Torchrun",
        )
    )
    if owner_marker:
        cleanup_errors.extend(
            terminate_marked_launch_processes(
                owner_marker,
                excluded_pids={process.pid, os.getpid()},
                grace_seconds=grace_seconds,
                owner_label="Torchrun-owned rank",
            )
        )
    return cleanup_errors


def _terminate_isolated_worker(
    process: subprocess.Popen,
    pgid: Optional[int],
    *,
    grace_seconds: float,
    owner_marker: str | None = None,
) -> list[str]:
    """Stop an isolated worker and descendants that created their own sessions."""
    owner_marker = owner_marker or _process_launch_owner_marker(process)
    descendants, cleanup_errors = _snapshot_descendant_processes(
        process.pid,
        owner_label="isolated benchmark worker",
    )
    _terminate_process_group(process, pgid, grace_seconds=grace_seconds)
    cleanup_errors.extend(
        _terminate_snapshotted_descendants(
            descendants,
            grace_seconds=grace_seconds,
            owner_label="Isolated benchmark worker",
        )
    )
    if owner_marker:
        cleanup_errors.extend(
            terminate_marked_launch_processes(
                owner_marker,
                excluded_pids={process.pid, os.getpid()},
                grace_seconds=grace_seconds,
                owner_label="isolated benchmark worker",
            )
        )
    return cleanup_errors


def _benchmark_child_preexec() -> None:
    """Start benchmark workers with their own session and signal policy.

    The top-level bench CLI installs a suite-wide SIGALRM timeout. Benchmark
    workers launched via subprocess/torchrun must clear that inherited timer or
    a long-running parent suite can kill a later child immediately with the
    parent's timeout message.
    """
    os.setsid()
    reset_child_termination_signals()
    sigalrm = getattr(signal, "SIGALRM", None)
    if sigalrm is None:
        return
    try:
        signal.alarm(0)
    except Exception:
        pass
    try:
        signal.signal(sigalrm, signal.SIG_DFL)
    except Exception:
        pass


_QUICK_WINS_CONFIGURED = False
_SDPA_KERNEL_CONTEXT = None


def _emit_harness_warning(message: str, *, exc: Optional[BaseException] = None) -> None:
    """Surface degraded harness behavior through logs and runtime warnings."""
    detail = f"{message}: {exc}" if exc is not None else message
    if LOGGER_AVAILABLE:
        logger.warning(detail)
    warnings.warn(detail, RuntimeWarning, stacklevel=2)


def _normalize_target_override_chapter(label: str) -> str:
    return label.replace("\\", "/").replace("/", "_")


def _lookup_target_extra_args(
    overrides_map: Dict[str, Union[str, Sequence[str]]],
    target_label: Optional[str],
) -> Optional[Union[str, Sequence[str]]]:
    """Resolve per-target overrides across slash/underscore chapter labels."""
    if not target_label:
        return None
    if target_label in overrides_map:
        return overrides_map[target_label]

    target_chapter, target_sep, target_example = target_label.partition(":")
    normalized_target_chapter = _normalize_target_override_chapter(target_chapter)
    for candidate_label, overrides in overrides_map.items():
        candidate_chapter, candidate_sep, candidate_example = str(candidate_label).partition(":")
        if bool(candidate_sep) != bool(target_sep):
            continue
        if target_sep and candidate_example != target_example:
            continue
        if _normalize_target_override_chapter(candidate_chapter) == normalized_target_chapter:
            return overrides
    return None


def _format_environment_invalid_message(errors: Sequence[str]) -> str:
    """Build a consistent environment failure message."""
    return "ENVIRONMENT INVALID: " + " | ".join(errors)


_FOREIGN_GPU_PROCESS_ERROR_PREFIX = (
    "Foreign CUDA compute process(es) detected on benchmark GPU before run: "
)


def _contains_only_foreign_gpu_process_errors(errors: Sequence[str]) -> bool:
    """Return True when every environment error is the strict foreign-process gate."""
    return bool(errors) and all(
        str(error).startswith(_FOREIGN_GPU_PROCESS_ERROR_PREFIX) for error in errors
    )


def _is_nvidia_smi_permission_error(exc: subprocess.CalledProcessError) -> bool:
    # Common failure mode when not root: `nvidia-smi` returns exit status 4 and
    # prints "Insufficient Permissions" in stdout/stderr (we redirect stderr).
    try:
        out = exc.output or b""
        out_s = out.decode(errors="ignore")
    except Exception:
        out_s = ""
    return exc.returncode == 4 or ("Insufficient Permissions" in out_s)


def _nvidia_smi(args: Sequence[str]) -> bytes:
    """Run `nvidia-smi` and retry once with `sudo -n` on permission failure."""
    cmd = ["nvidia-smi", *args]
    try:
        return subprocess.check_output(cmd, stderr=subprocess.STDOUT, start_new_session=os.name == "posix")
    except subprocess.CalledProcessError as exc:
        if not _is_nvidia_smi_permission_error(exc):
            raise
        try:
            sudo_cmd = ["sudo", "-n", "nvidia-smi", *args]
            out = subprocess.check_output(sudo_cmd, stderr=subprocess.STDOUT, start_new_session=os.name == "posix")
            if LOGGER_AVAILABLE:
                logger.info("nvidia-smi required sudo for: %s", " ".join(shlex.quote(x) for x in cmd))
            return out
        except (FileNotFoundError, subprocess.CalledProcessError):
            # Keep the original error so callers see the true underlying failure.
            raise


def _resolve_physical_device_index(device_index: int) -> int:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not visible:
        return device_index
    tokens = [tok.strip() for tok in visible.split(",") if tok.strip()]
    if not tokens:
        return device_index
    if device_index < 0 or device_index >= len(tokens):
        raise RuntimeError(
            f"CUDA_VISIBLE_DEVICES={visible!r} does not include index {device_index}"
        )
    token = tokens[device_index]
    if token.isdigit():
        return int(token)
    if token.startswith("GPU-"):
        try:
            import pynvml
        except ImportError as exc:
            raise RuntimeError("CUDA_VISIBLE_DEVICES uses UUIDs but pynvml is unavailable") from exc
        try:
            pynvml.nvmlInit()
            count = pynvml.nvmlDeviceGetCount()
            for idx in range(count):
                handle = pynvml.nvmlDeviceGetHandleByIndex(idx)
                uuid = pynvml.nvmlDeviceGetUUID(handle)
                if isinstance(uuid, bytes):
                    uuid = uuid.decode()
                if uuid == token:
                    return idx
        finally:
            try:
                pynvml.nvmlShutdown()
            except Exception as exc:
                _emit_harness_warning(
                    "Failed to shut down NVML after resolving physical device index",
                    exc=exc,
                )
        raise RuntimeError(f"Unable to map CUDA_VISIBLE_DEVICES entry {token!r} to a GPU index")
    raise RuntimeError(f"Unsupported CUDA_VISIBLE_DEVICES entry {token!r}")


_SUDO_NONINTERACTIVE_OK: Optional[bool] = None


@dataclass(frozen=True)
class _GpuClockControlState:
    """NVML state that the application-clock context can query and restore."""

    application_sm_mhz: int
    application_memory_mhz: int
    current_sm_mhz: int
    current_memory_mhz: int
    persistence_enabled: bool


_CLOCK_RESTORE_RECORDER: ContextVar[Callable[[dict[str, Any]], None] | None] = ContextVar(
    "clock_restore_recorder", default=None,
)


@contextmanager
def record_gpu_clock_restorations(record: Callable[[dict[str, Any]], None] | None):
    """Record completed clock cleanup in the current benchmark unit."""
    token = _CLOCK_RESTORE_RECORDER.set(record)
    try:
        yield
    finally:
        _CLOCK_RESTORE_RECORDER.reset(token)


def _sudo_noninteractive_ok() -> bool:
    """Return True if `sudo -n` is available for this process.

    We use this to optionally run `nvidia-smi` as root for clock locking on
    managed systems where unprivileged users can't change clocks.
    """
    global _SUDO_NONINTERACTIVE_OK
    if _SUDO_NONINTERACTIVE_OK is not None:
        return _SUDO_NONINTERACTIVE_OK
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        _SUDO_NONINTERACTIVE_OK = False
        return False
    if shutil.which("sudo") is None:
        _SUDO_NONINTERACTIVE_OK = False
        return False
    try:
        subprocess.check_output(["sudo", "-n", "true"], stderr=subprocess.STDOUT)
        _SUDO_NONINTERACTIVE_OK = True
    except Exception:
        _SUDO_NONINTERACTIVE_OK = False
    return _SUDO_NONINTERACTIVE_OK


def ramp_gpu_clocks(device: int = 0, duration_ms: float = 50.0, max_iters: int = 200) -> None:
    """Run a short GPU workload to ramp clocks before measurement."""
    if not torch.cuda.is_available():
        raise RuntimeError("ramp_gpu_clocks requires CUDA")
    torch.cuda.set_device(device)
    dev = torch.device("cuda", device)
    size = 2048
    dtype = torch.float16
    a = torch.ones((size, size), device=dev, dtype=dtype)
    b = torch.ones((size, size), device=dev, dtype=dtype)
    c = torch.empty((size, size), device=dev, dtype=dtype)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize(device)
    start.record()
    iters = 0
    while iters < max_iters:
        torch.matmul(a, b, out=c)
        iters += 1
        if iters % 4 == 0:
            end.record()
            torch.cuda.synchronize(device)
            if start.elapsed_time(end) >= duration_ms:
                break
    torch.cuda.synchronize(device)


@contextmanager
def lock_gpu_clocks(
    device: int = 0,
    sm_clock_mhz: Optional[int] = None,
    mem_clock_mhz: Optional[int] = None,
    *,
    borrow_only: bool = False,
):
    """Hold verified application clocks while preserving an enclosing lock.

    Matching nested contexts borrow the application-clock state. A context that
    changes application clocks or persistence mode restores the exact queryable
    entry state when it exits. Hard-clock commands are deliberately not used:
    their prior ranges cannot be queried here and therefore cannot be restored.
    A managed child verifies its coordinator's lock without changing it.
    """
    with unwind_on_process_termination():
        yield from _hold_gpu_clocks(device, sm_clock_mhz, mem_clock_mhz, borrow_only=borrow_only)


def _hold_gpu_clocks(
    device: int,
    sm_clock_mhz: Optional[int],
    mem_clock_mhz: Optional[int],
    *,
    borrow_only: bool,
):
    if not torch.cuda.is_available():
        raise RuntimeError("lock_gpu_clocks requires CUDA")
    props = torch.cuda.get_device_properties(device)
    cuda_uuid = normalize_gpu_uuid(getattr(props, "uuid", None))
    if cuda_uuid is None:
        gpu_selector = str(_resolve_physical_device_index(device))
    else:
        try:
            import pynvml
        except ImportError as exc:
            raise RuntimeError("lock_gpu_clocks requires pynvml for clock verification") from exc
        initialized = False
        try:
            pynvml.nvmlInit()
            initialized = True
            _, gpu_selector = resolve_full_cuda_nvml_device(pynvml, device)
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError(
                f"Failed to resolve the selected CUDA device through NVML: {exc}"
            ) from exc
        finally:
            if initialized:
                try:
                    pynvml.nvmlShutdown()
                except Exception as exc:
                    _emit_harness_warning(
                        "Failed to shut down NVML after resolving the clock-control device",
                        exc=exc,
                    )

    if borrow_only:
        from core.harness.torchrun_runtime_provenance import (
            COORDINATOR_LOCKED_GPU_UUIDS_ENV,
            parse_coordinator_locked_gpu_uuids,
        )

        lock_roster = parse_coordinator_locked_gpu_uuids(
            os.environ.get(COORDINATOR_LOCKED_GPU_UUIDS_ENV), required=True,
        )
        if gpu_selector not in lock_roster:
            raise RuntimeError("The borrowed clock device is outside the coordinator GPU UUID roster")

    def _query_nvml_state() -> _GpuClockControlState:
        """Return the application-clock and persistence state visible via NVML."""
        try:
            import pynvml
        except ImportError as exc:
            raise RuntimeError("lock_gpu_clocks requires pynvml for clock verification") from exc
        initialized = False
        try:
            pynvml.nvmlInit()
            initialized = True
            if gpu_selector.startswith("GPU-"):
                handle = resolve_nvml_device_handle(
                    pynvml,
                    device,
                    cuda_device_uuid=gpu_selector,
                )
            else:
                handle = pynvml.nvmlDeviceGetHandleByIndex(int(gpu_selector))
            app_sm = int(pynvml.nvmlDeviceGetApplicationsClock(handle, pynvml.NVML_CLOCK_SM))
            app_mem = int(pynvml.nvmlDeviceGetApplicationsClock(handle, pynvml.NVML_CLOCK_MEM))
            cur_sm = int(pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM))
            cur_mem = int(pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_MEM))
            persistence = int(pynvml.nvmlDeviceGetPersistenceMode(handle))
            enabled = int(getattr(pynvml, "NVML_FEATURE_ENABLED", 1))
            disabled = int(getattr(pynvml, "NVML_FEATURE_DISABLED", 0))
            if persistence not in {enabled, disabled}:
                raise RuntimeError(f"NVML returned invalid persistence mode {persistence}")
            return _GpuClockControlState(
                application_sm_mhz=app_sm,
                application_memory_mhz=app_mem,
                current_sm_mhz=cur_sm,
                current_memory_mhz=cur_mem,
                persistence_enabled=persistence == enabled,
            )
        except Exception as exc:
            if isinstance(exc, RuntimeError) and str(exc).startswith("NVML returned invalid"):
                raise
            raise RuntimeError(f"Failed to query NVML clock control state: {exc}") from exc
        finally:
            if initialized:
                try:
                    pynvml.nvmlShutdown()
                except Exception as exc:
                    _emit_harness_warning(
                        "Failed to shut down NVML after querying GPU clock control state",
                        exc=exc,
                    )

    def _set_persistence(enabled: bool) -> None:
        try:
            _nvidia_smi(["-i", gpu_selector, "-pm", "1" if enabled else "0"])
        except (subprocess.CalledProcessError, FileNotFoundError) as exc:
            raise RuntimeError(
                f"Failed to set GPU {gpu_selector} persistence mode to {int(enabled)}: {exc}"
            ) from exc

    def _set_application_clocks(target_sm: int, target_mem: int, *, action: str) -> None:
        try:
            _nvidia_smi(
                [
                    "-i",
                    gpu_selector,
                    f"--applications-clocks={target_mem},{target_sm}",
                ]
            )
        except (subprocess.CalledProcessError, FileNotFoundError) as exc:
            raise RuntimeError(
                f"Failed to {action} GPU {gpu_selector} application clocks to "
                f"SM={target_sm}MHz Mem={target_mem}MHz; hard-clock fallback is not "
                "restorable and is unsupported"
            ) from exc

    def _application_clocks_match(state: _GpuClockControlState, target_sm: int, target_mem: int) -> bool:
        return (
            state.application_sm_mhz == target_sm
            and state.application_memory_mhz == target_mem
        )

    def _verify_target(state: _GpuClockControlState, target_sm: int, target_mem: int) -> None:
        if not state.persistence_enabled:
            raise RuntimeError("GPU persistence mode is disabled after clock-lock setup")
        if not _application_clocks_match(state, target_sm, target_mem):
            raise RuntimeError(
                f"GPU clock lock mismatch: requested SM={target_sm}MHz Mem={target_mem}MHz, "
                f"applications SM={state.application_sm_mhz}MHz "
                f"Mem={state.application_memory_mhz}MHz"
            )
        if LOGGER_AVAILABLE and (
            abs(state.current_sm_mhz - target_sm) > 50
            or abs(state.current_memory_mhz - target_mem) > 50
        ):
            logger.info(
                "GPU current clocks below locked target (idle/throttled): "
                "current SM=%dMHz Mem=%dMHz, target SM=%dMHz Mem=%dMHz",
                state.current_sm_mhz,
                state.current_memory_mhz,
                target_sm,
                target_mem,
            )

    # Resolve targets before taking ownership of any device state.
    if sm_clock_mhz is None or mem_clock_mhz is None:
        try:
            out = _nvidia_smi(
                [
                    "-i",
                    gpu_selector,
                    "--query-gpu=clocks.max.sm,clocks.max.memory",
                    "--format=csv,noheader,nounits",
                ]
            )
            max_sm, max_mem = [int(x.strip()) for x in out.decode().split(",")]
        except (subprocess.CalledProcessError, FileNotFoundError, UnicodeDecodeError, ValueError) as exc:
            raise RuntimeError(f"Failed to resolve maximum GPU clocks: {exc}") from exc
        if sm_clock_mhz is None:
            sm_clock_mhz = max_sm
        if mem_clock_mhz is None:
            mem_clock_mhz = max_mem

    target_sm = int(sm_clock_mhz)
    target_mem = int(mem_clock_mhz)
    if target_sm <= 0 or target_mem <= 0:
        raise RuntimeError(
            f"GPU application clocks must be positive, got SM={target_sm}MHz Mem={target_mem}MHz"
        )

    entry_state = _query_nvml_state()
    persistence_mutation_attempted = False
    clock_mutation_attempted = False
    primary_error: BaseException | None = None

    try:
        if not borrow_only and not entry_state.persistence_enabled:
            persistence_mutation_attempted = True
            _set_persistence(True)

        active_state = _query_nvml_state()
        if not borrow_only and not _application_clocks_match(active_state, target_sm, target_mem):
            # Mark ownership before the command because nvidia-smi can change the
            # state and still report an error. Cleanup must cover that case.
            clock_mutation_attempted = True
            _set_application_clocks(target_sm, target_mem, action="set")
            active_state = _query_nvml_state()

        _verify_target(active_state, target_sm, target_mem)

        # Calculate theoretical performance at these clocks using device properties
        sm_count = props.multi_processor_count
        # memory_clock_rate is reported in kHz, memory_bus_width in bits
        mem_clock_hz = getattr(props, "memory_clock_rate", 0) * 1000
        bus_width_bits = getattr(props, "memory_bus_width", 0)
        theoretical_tflops = 1e-6 * 2 * sm_count * 4 * 256 * target_sm
        theoretical_gbps = 0.0
        if mem_clock_hz > 0 and bus_width_bits > 0:
            # DDR: multiply by 2
            theoretical_gbps = mem_clock_hz * (bus_width_bits / 8) * 2 / 1e9

        ownership = "owned" if clock_mutation_attempted else "borrowed"
        logger.info(
            "GPU application clocks %s: SM=%dMHz, Mem=%dMHz",
            ownership,
            target_sm,
            target_mem,
        )
        if theoretical_tflops > 0:
            logger.info(
                "Theoretical peak: %.1f TFLOPS (FP16), %.0f GB/s (bus=%dbit)",
                theoretical_tflops,
                theoretical_gbps,
                bus_width_bits,
            )

        yield theoretical_tflops, theoretical_gbps

    except BaseException as exc:
        primary_error = exc
        raise
    finally:
        with defer_process_signals():
            cleanup_started = time.monotonic()
            cleanup_errors: list[str] = []

            def restore_owned_setting(
                restore: Callable[[], None],
                matches_entry: Callable[[_GpuClockControlState], bool],
                setting_name: str,
            ) -> None:
                attempts: list[str] = []
                # Recheck the device after each command before repeating a write.
                for _ in range(2):
                    try:
                        restore()
                    except Exception as exc:
                        attempts.append(str(exc))
                    try:
                        if matches_entry(_query_nvml_state()):
                            if attempts and LOGGER_AVAILABLE:
                                logger.warning("Recovered %s restore after: %s", setting_name, " | ".join(attempts))
                            return
                    except Exception as exc:
                        attempts.append(f"could not query {setting_name} after restore: {exc}")
                cleanup_errors.extend(attempts)
                cleanup_errors.append(f"{setting_name} did not return to the entry state after two restore attempts")

            def clocks_match_entry(state: _GpuClockControlState) -> bool:
                return _application_clocks_match(
                    state,
                    entry_state.application_sm_mhz,
                    entry_state.application_memory_mhz,
                )

            observed: _GpuClockControlState | None = None
            try:
                observed = _query_nvml_state()
            except Exception as exc:
                cleanup_errors.append(f"could not query exit state: {exc}")

            if clock_mutation_attempted:
                if observed is None or not clocks_match_entry(observed):
                    restore_owned_setting(
                        lambda: _set_application_clocks(
                            entry_state.application_sm_mhz,
                            entry_state.application_memory_mhz,
                            action="restore",
                        ),
                        clocks_match_entry,
                        "application clocks",
                    )
            elif observed is not None and not clocks_match_entry(observed):
                cleanup_errors.append(
                    "borrowed GPU application clocks changed while the context was active: "
                    f"entry SM={entry_state.application_sm_mhz}MHz "
                    f"Mem={entry_state.application_memory_mhz}MHz, "
                    f"exit SM={observed.application_sm_mhz}MHz "
                    f"Mem={observed.application_memory_mhz}MHz"
                )

            try:
                observed = _query_nvml_state()
            except Exception as exc:
                cleanup_errors.append(f"could not query state before persistence restore: {exc}")
                observed = None

            if persistence_mutation_attempted:
                if observed is None or observed.persistence_enabled != entry_state.persistence_enabled:
                    restore_owned_setting(
                        lambda: _set_persistence(entry_state.persistence_enabled),
                        lambda state: state.persistence_enabled == entry_state.persistence_enabled,
                        "persistence mode",
                    )
            elif observed is not None and observed.persistence_enabled != entry_state.persistence_enabled:
                cleanup_errors.append(
                    "borrowed GPU persistence mode changed while the context was active: "
                    f"entry={int(entry_state.persistence_enabled)} "
                    f"exit={int(observed.persistence_enabled)}"
                )

            restored: _GpuClockControlState | None = None
            try:
                restored = _query_nvml_state()
                if not _application_clocks_match(
                    restored,
                    entry_state.application_sm_mhz,
                    entry_state.application_memory_mhz,
                ):
                    cleanup_errors.append(
                        "application-clock restore mismatch: "
                        f"expected SM={entry_state.application_sm_mhz}MHz "
                        f"Mem={entry_state.application_memory_mhz}MHz, "
                        f"observed SM={restored.application_sm_mhz}MHz "
                        f"Mem={restored.application_memory_mhz}MHz"
                    )
                if restored.persistence_enabled != entry_state.persistence_enabled:
                    cleanup_errors.append(
                        "persistence restore mismatch: "
                        f"expected={int(entry_state.persistence_enabled)} "
                        f"observed={int(restored.persistence_enabled)}"
                    )
            except Exception as exc:
                cleanup_errors.append(f"could not verify restored GPU clock state: {exc}")

            cleanup_duration = time.monotonic() - cleanup_started
            record_restore = _CLOCK_RESTORE_RECORDER.get()
            if record_restore is not None:
                record_restore({
                    "cuda_ordinal": device,
                    "gpu_selector": gpu_selector,
                    "owner_pid": os.getpid(),
                    "restore_elapsed_seconds": cleanup_duration,
                    "clock_mutation_attempted": clock_mutation_attempted,
                    "persistence_mutation_attempted": persistence_mutation_attempted,
                    "entry": asdict(entry_state),
                    "readback": asdict(restored) if restored is not None else None,
                    "cleanup_errors": cleanup_errors,
                })
            if cleanup_errors:
                cleanup_error = RuntimeError(
                    f"GPU clock state cleanup failed after {cleanup_duration:.3f}s: "
                    + " | ".join(cleanup_errors)
                )
                if primary_error is None:
                    raise cleanup_error
                add_exception_note(primary_error, str(cleanup_error))
                if LOGGER_AVAILABLE:
                    logger.warning("GPU clock cleanup failed while handling another error: %s", cleanup_error)
            elif clock_mutation_attempted or persistence_mutation_attempted:
                logger.info(
                    "GPU clock control state restored in %.3fs: application SM=%dMHz Mem=%dMHz, persistence=%d",
                    cleanup_duration,
                    entry_state.application_sm_mhz,
                    entry_state.application_memory_mhz,
                    int(entry_state.persistence_enabled),
                )


def _worker_parent_cuda_ordinals(env: Mapping[str, str], child_ordinals: Sequence[int]) -> list[int]:
    """Map the child device mask back to the coordinator CUDA ordinals."""
    parent_mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    child_mask = env.get("CUDA_VISIBLE_DEVICES")
    if env.get("CUDA_DEVICE_ORDER") != os.environ.get("CUDA_DEVICE_ORDER"):
        raise RuntimeError("A CUDA worker must inherit the coordinator's CUDA device order")

    device_count = torch.cuda.device_count()
    if child_mask == parent_mask:
        parent_ordinals = list(child_ordinals)
    else:
        parent_tokens = (
            parent_mask.split(",") if parent_mask else [str(index) for index in range(device_count)]
        )
        parent_devices = {token.strip(): index for index, token in enumerate(parent_tokens)}
        for index in range(device_count):
            uuid = normalize_gpu_uuid(getattr(torch.cuda.get_device_properties(index), "uuid", None))
            if uuid is not None:
                parent_devices[uuid] = index
        if child_mask is None:
            raise RuntimeError("A CUDA worker cannot remove the coordinator's CUDA device mask")
        child_tokens = [token.strip() for token in child_mask.split(",")]
        try:
            parent_ordinals = [
                parent_devices[normalize_gpu_uuid(child_tokens[index]) or child_tokens[index]]
                for index in child_ordinals
            ]
        except (IndexError, KeyError) as exc:
            raise RuntimeError("A CUDA worker selected a device outside the coordinator's mask") from exc

    if any(index < 0 or index >= device_count for index in parent_ordinals):
        raise RuntimeError("A CUDA worker selected an unavailable CUDA ordinal")
    return list(dict.fromkeys(parent_ordinals))


@contextmanager
def _subprocess_clock_scope(
    env: Dict[str, str],
    child_ordinals: Sequence[int],
    *,
    sm_clock_mhz: Optional[int],
    mem_clock_mhz: Optional[int],
    portable: bool = False,
):
    """Own each selected clock in the coordinator until the child has exited."""
    from core.harness.torchrun_runtime_provenance import (
        COORDINATOR_LOCKED_GPU_UUIDS_ENV,
        parse_coordinator_locked_gpu_uuids,
    )

    env.pop("AISP_BORROW_GPU_CLOCKS", None)
    env.pop(COORDINATOR_LOCKED_GPU_UUIDS_ENV, None)
    clocks = ExitStack()
    scope_error: BaseException | None = None
    try:
        try:
            unique_parent_ordinals = _worker_parent_cuda_ordinals(env, child_ordinals)
            locked_uuids = [
                normalize_gpu_uuid(getattr(torch.cuda.get_device_properties(index), "uuid", None))
                for index in unique_parent_ordinals
            ]
            if any(uuid is None for uuid in locked_uuids):
                raise RuntimeError("The clock coordinator requires a full-GPU UUID for every selected device")
            roster = json.dumps(locked_uuids, separators=(",", ":"))
            parse_coordinator_locked_gpu_uuids(roster, required=True)
            with defer_process_signals():
                for index in unique_parent_ordinals:
                    clocks.enter_context(lock_gpu_clocks(index, sm_clock_mhz, mem_clock_mhz))
            env[COORDINATOR_LOCKED_GPU_UUIDS_ENV] = roster
        except (RuntimeError, ValueError) as exc:
            with defer_process_signals():
                clocks.close()
            if not portable:
                raise
            _emit_harness_warning("Portable worker will run without locked clocks", exc=exc)
            yield False
            return

        env["AISP_BORROW_GPU_CLOCKS"] = "1"
        yield True
    except BaseException as exc:
        scope_error = exc
        raise
    finally:
        with defer_process_signals():
            if scope_error is None:
                clocks.close()
            else:
                clocks.__exit__(type(scope_error), scope_error, scope_error.__traceback__)


def _configure_quick_wins() -> None:
    """Apply global TF32 configuration once per process."""
    global _QUICK_WINS_CONFIGURED
    if _QUICK_WINS_CONFIGURED:
        return
    if torch.cuda.is_available():
        try:
            enable_tf32()
        except Exception as exc:  # pragma: no cover - defensive
            if LOGGER_AVAILABLE:
                logger.warning("TF32 enablement failed: %s", exc)
        _configure_attention_kernels()
        _configure_matmul_reduction()
    _QUICK_WINS_CONFIGURED = True


def _configure_attention_kernels() -> None:
    """Prefer flash/efficient SDPA backends when available."""
    global _SDPA_KERNEL_CONTEXT
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
    except Exception:  # pragma: no cover - API availability differs by PyTorch
        sdpa_kernel = None  # type: ignore[assignment]
        SDPBackend = None  # type: ignore[assignment]

    if sdpa_kernel is not None and SDPBackend is not None:
        preferred = [
            getattr(SDPBackend, name)
            for name in ("TRANSFORMER_ENGINE", "FLASH_ATTENTION", "EFFICIENT_ATTENTION", "CUDNN")
            if hasattr(SDPBackend, name)
        ]
        if preferred:
            try:
                ctx = sdpa_kernel(preferred)
                ctx.__enter__()  # keep context active for process lifetime
                _SDPA_KERNEL_CONTEXT = ctx
                return
            except Exception as exc:  # pragma: no cover - fallback below
                if LOGGER_AVAILABLE:
                    logger.debug("SDPA kernel preference failed: %s", exc)

    if hasattr(torch.backends.cuda, 'enable_flash_sdp'):
        torch.backends.cuda.enable_flash_sdp(True)  # type: ignore[attr-defined]
        torch.backends.cuda.enable_mem_efficient_sdp(True)  # type: ignore[attr-defined]
        torch.backends.cuda.enable_math_sdp(False)  # type: ignore[attr-defined]


def _configure_matmul_reduction() -> None:
    """Enable reduced-precision reductions to hit fused matmul fast paths."""
    try:
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True  # type: ignore[attr-defined]
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True  # type: ignore[attr-defined]
    except Exception:
        return


def _is_chapter_or_labs_benchmark(benchmark: Any) -> bool:
    """Return True if the benchmark originates from any chapter directory (chXX/) or labs/."""
    file_path = getattr(benchmark, "_module_file_override", None)
    if not file_path:
        try:
            file_path = inspect.getfile(benchmark.__class__)
        except (TypeError, OSError):
            return False
    source_path = Path(file_path).resolve()
    code_root = Path(__file__).resolve().parents[2]
    if source_path.is_relative_to(code_root):
        source_path = source_path.relative_to(code_root)
    normalized = str(source_path).replace("\\", "/")
    return re.search(r"(?:^|/)(?:ch[0-9]+|labs)/", normalized) is not None


_configure_quick_wins()

_VERIFY_OUTPUT_MAX_BYTES = 64 * 1024 * 1024
"""Maximum verify_output payload size (bytes) before spilling to file."""
_RUNTIME_PROVENANCE_TIMEOUT_SECONDS = 15.0


@dataclass(frozen=True)
class _StageTimeoutReceipt:
    """A phase deadline observed by the thread or subprocess supervisor."""

    stage: str
    duration: float
    limit: float
    budget_stage: str


class _PhaseDeadlineTracker:
    """Track configured lifecycle budgets continuously through worker exit.

    Setup, warmup, and measurement are sequential budget owners. A completed
    receipt does not stop its owner because preparation, finalization, and result
    delivery still belong to that configured budget. Profiling and runtime
    provenance are independent phases. They normally pause the current lifecycle
    owner while their own configured deadline is active. A profiler loop that
    supplies reported timing keeps the measurement and profiling budgets active
    together.
    """

    _LIFECYCLE_STAGES = frozenset({"setup", "warmup", "measurement"})
    _INDEPENDENT_STAGES = frozenset({"profiling", "runtime_provenance"})
    _DELIVERY_STAGES = frozenset({"finalization", "serialization", "client_exit"})

    def __init__(
        self,
        *,
        limits: Dict[str, Optional[float]],
        watchdog: Dict[str, Dict[str, Any]],
    ) -> None:
        self._limits = limits
        self._watchdog = watchdog
        self._owner_stage: Optional[str] = None
        self._owner_label: Optional[str] = None
        self._owner_started: Optional[float] = None
        self._owner_elapsed = 0.0
        self._label_started: Optional[float] = None
        self._independent_active: Dict[str, Tuple[float, bool]] = {}
        self._observed_timeout: Optional[_StageTimeoutReceipt] = None

    def _owner_duration(self, now: float) -> float:
        duration = self._owner_elapsed
        if self._owner_started is not None:
            duration += max(0.0, now - self._owner_started)
        return duration

    def _observe_timeout(
        self,
        *,
        stage: str,
        budget_stage: str,
        duration: float,
        limit: float,
    ) -> None:
        if self._observed_timeout is not None:
            return
        self._watchdog[stage] = {
            "status": "timeout",
            "duration": duration,
            "budget_stage": budget_stage,
        }
        self._observed_timeout = _StageTimeoutReceipt(
            stage=stage,
            duration=duration,
            limit=limit,
            budget_stage=budget_stage,
        )

    def _observe_owner_timeout(self, now: float, *, force: bool = False) -> None:
        if self._owner_stage is None:
            return
        limit = self._limits.get(self._owner_stage)
        if limit is None:
            return
        duration = self._owner_duration(now)
        if force or duration >= float(limit):
            self._observe_timeout(
                stage=self._owner_label or self._owner_stage,
                budget_stage=self._owner_stage,
                duration=duration,
                limit=float(limit),
            )

    def _pause_owner(self, at: float) -> None:
        if self._owner_started is None:
            return
        self._owner_elapsed += max(0.0, at - self._owner_started)
        self._owner_started = None

    def _resume_owner(self, at: float) -> None:
        if self._owner_stage is not None and self._owner_started is None:
            self._owner_started = at

    def _transition_owner(self, stage: str, started: float) -> None:
        if self._owner_stage == stage:
            # Setup starts at worker launch. Its in-worker receipt must not reset
            # the launch-inclusive budget.
            self._watchdog[stage] = {"status": "running"}
            return
        self._observe_owner_timeout(started)
        self._owner_stage = stage
        self._owner_label = stage
        self._owner_elapsed = 0.0
        self._owner_started = (
            None
            if any(pauses_owner for _, pauses_owner in self._independent_active.values())
            else started
        )
        self._label_started = started
        self._watchdog[stage] = {"status": "running"}

    def _transition_label(self, stage: str, started: float) -> None:
        self._observe_owner_timeout(started)
        previous_label = self._owner_label
        if (
            previous_label in self._DELIVERY_STAGES
            and previous_label != stage
            and self._watchdog.get(previous_label, {}).get("status") == "running"
        ):
            previous_started = self._label_started
            self._watchdog[previous_label] = {
                "status": "completed",
                "duration": (
                    max(0.0, started - previous_started)
                    if previous_started is not None
                    else 0.0
                ),
                "budget_stage": self._owner_stage,
            }
        self._owner_label = stage
        self._label_started = started
        self._watchdog[stage] = {
            "status": "running",
            "budget_stage": self._owner_stage,
        }

    def record(self, event: Dict[str, Any]) -> None:
        stage = str(event.get("stage", ""))
        status = str(event.get("status", ""))
        if stage not in self._limits:
            raise ValueError(f"Unknown benchmark phase receipt: {stage!r}")
        if status == "running":
            started = float(event.get("started_monotonic", time.monotonic()))
            if stage in self._LIFECYCLE_STAGES:
                self._transition_owner(stage, started)
            elif stage in self._INDEPENDENT_STAGES:
                if stage not in self._independent_active:
                    pauses_owner = bool(event.get("pauses_owner", True))
                    self._observe_owner_timeout(started)
                    if pauses_owner and not any(
                        active_pauses
                        for _, active_pauses in self._independent_active.values()
                    ):
                        self._pause_owner(started)
                    self._independent_active[stage] = (started, pauses_owner)
                self._watchdog[stage] = {"status": "running"}
            elif stage in self._DELIVERY_STAGES:
                self._transition_label(stage, started)
            else:
                raise ValueError(f"Unsupported benchmark phase receipt: {stage!r}")
            return
        if status not in {"completed", "skipped", "error", "timeout"}:
            raise ValueError(f"Unknown benchmark phase status: {status!r}")
        finished = float(event.get("finished_monotonic", time.monotonic()))
        duration_value = event.get("duration")
        reported_duration = float(duration_value) if duration_value is not None else 0.0

        if stage in self._LIFECYCLE_STAGES:
            if stage == self._owner_stage:
                duration = self._owner_duration(finished)
                self._watchdog[stage] = {"status": status, "duration": duration}
                self._observe_owner_timeout(finished, force=status == "timeout")
            else:
                self._watchdog[stage] = {
                    "status": status,
                    "duration": reported_duration,
                }
            return

        if stage in self._INDEPENDENT_STAGES:
            active = self._independent_active.pop(stage, None)
            started = active[0] if active is not None else None
            paused_owner = active[1] if active is not None else False
            duration = (
                max(0.0, finished - started)
                if started is not None
                else reported_duration
            )
            self._watchdog[stage] = {"status": status, "duration": duration}
            limit = self._limits.get(stage)
            if limit is not None and (status == "timeout" or duration >= float(limit)):
                self._observe_timeout(
                    stage=stage,
                    budget_stage=stage,
                    duration=duration,
                    limit=float(limit),
                )
            if paused_owner and not any(
                active_pauses
                for _, active_pauses in self._independent_active.values()
            ):
                self._resume_owner(finished)
            return

        if stage in self._DELIVERY_STAGES:
            duration = (
                max(0.0, finished - self._label_started)
                if self._owner_label == stage and self._label_started is not None
                else reported_duration
            )
            self._watchdog[stage] = {
                "status": status,
                "duration": duration,
                "budget_stage": self._owner_stage,
            }
            self._observe_owner_timeout(finished, force=status == "timeout")
            return

        raise ValueError(f"Unsupported benchmark phase receipt: {stage!r}")

    def seconds_until_deadline(self, now: Optional[float] = None) -> Optional[float]:
        current = time.monotonic() if now is None else now
        if self._observed_timeout is not None:
            return 0.0
        deadlines = []
        for stage, (started, _) in self._independent_active.items():
            limit = self._limits.get(stage)
            if limit is not None:
                deadlines.append(started + float(limit))
        if self._owner_stage is not None and self._owner_started is not None:
            limit = self._limits.get(self._owner_stage)
            if limit is not None:
                remaining = float(limit) - self._owner_elapsed
                deadlines.append(self._owner_started + max(0.0, remaining))
        if not deadlines:
            return None
        return max(0.0, min(deadlines) - current)

    def expired(self, now: Optional[float] = None) -> Optional[_StageTimeoutReceipt]:
        if self._observed_timeout is not None:
            return self._observed_timeout
        current = time.monotonic() if now is None else now
        expired: List[Tuple[float, str, float, float]] = []
        for stage, (started, _) in self._independent_active.items():
            limit = self._limits.get(stage)
            if limit is None:
                continue
            deadline = started + float(limit)
            if current >= deadline:
                expired.append((deadline, stage, started, float(limit)))
        if expired:
            _, stage, started, limit = min(expired)
            self._observe_timeout(
                stage=stage,
                budget_stage=stage,
                duration=max(0.0, current - started),
                limit=limit,
            )
            return self._observed_timeout
        self._observe_owner_timeout(current)
        return self._observed_timeout


def _phase_timeout_limits(
    config: Any,
    *,
    measurement_timeout: float,
) -> Dict[str, Optional[float]]:
    """Return phase budgets without replacing an explicit unbounded setting."""

    return {
        "setup": config.get_effective_timeout("setup"),
        "warmup": config.get_effective_timeout("warmup"),
        "measurement": measurement_timeout,
        "profiling": config.get_effective_timeout("profiling"),
        "runtime_provenance": _RUNTIME_PROVENANCE_TIMEOUT_SECONDS,
        "finalization": None,
        "serialization": None,
        "client_exit": None,
    }


def _supervise_benchmark_subprocess(
    process: subprocess.Popen[str],
    progress_fd: int,
    *,
    config: Any,
    measurement_timeout: float,
    watchdog: Dict[str, Dict[str, Any]],
    launched_monotonic: float,
) -> Optional[_StageTimeoutReceipt]:
    """Wait for a worker while enforcing budgets from its phase transition pipe."""

    tracker = _PhaseDeadlineTracker(
        limits=_phase_timeout_limits(config, measurement_timeout=measurement_timeout),
        watchdog=watchdog,
    )
    tracker.record(
        {
            "stage": "setup",
            "status": "running",
            "started_monotonic": launched_monotonic,
        }
    )
    decoder = json.JSONDecoder()
    pending = ""
    os.set_blocking(progress_fd, False)
    exit_read_fd, exit_write_fd = os.pipe()
    os.set_blocking(exit_read_fd, False)
    worker_exit_observed: List[Optional[float]] = [None]

    def _signal_worker_exit() -> None:
        try:
            process.wait()
            worker_exit_observed[0] = time.monotonic()
            os.write(exit_write_fd, b"1")
        except (BrokenPipeError, OSError):
            pass
        finally:
            try:
                os.close(exit_write_fd)
            except OSError:
                pass

    exit_waiter = threading.Thread(
        target=_signal_worker_exit,
        name=f"benchmark-worker-{process.pid}-exit",
        daemon=True,
    )
    exit_waiter.start()
    selector = selectors.DefaultSelector()
    selector.register(progress_fd, selectors.EVENT_READ, data="progress")
    selector.register(exit_read_fd, selectors.EVENT_READ, data="exit")
    try:
        while True:
            ready = selector.select(tracker.seconds_until_deadline())
            if not ready:
                timeout = tracker.expired(now=worker_exit_observed[0])
                if timeout is not None:
                    return timeout
                continue

            worker_exited = False
            for key, _ in ready:
                if key.data == "exit":
                    try:
                        os.read(key.fd, 1)
                    except BlockingIOError:
                        pass
                    worker_exited = True
                    continue
                try:
                    chunk = os.read(key.fd, 64 * 1024)
                except BlockingIOError:
                    continue
                if not chunk:
                    selector.unregister(progress_fd)
                    continue
                pending += chunk.decode("utf-8", errors="strict")

            if worker_exited:
                # Drain receipts already written by the launched worker. A forked
                # descendant may still own progress_fd, so exit does not require EOF.
                while True:
                    try:
                        chunk = os.read(progress_fd, 64 * 1024)
                    except BlockingIOError:
                        break
                    if not chunk:
                        break
                    pending += chunk.decode("utf-8", errors="strict")

            lines = pending.split("\n")
            pending = lines.pop()
            for line in lines:
                if not line:
                    continue
                event, end = decoder.raw_decode(line)
                if line[end:].strip():
                    raise ValueError("Unexpected trailing data in benchmark phase receipt")
                if not isinstance(event, dict):
                    raise TypeError("Benchmark phase receipt must be a JSON object")
                tracker.record(event)

            timeout = tracker.expired(now=worker_exit_observed[0])
            if timeout is not None:
                return timeout
            if worker_exited:
                if pending.strip():
                    event, end = decoder.raw_decode(pending)
                    if pending[end:].strip() or not isinstance(event, dict):
                        raise ValueError("Invalid final benchmark phase receipt")
                    tracker.record(event)
                    timeout = tracker.expired(now=worker_exit_observed[0])
                    if timeout is not None:
                        return timeout
                return None
    finally:
        selector.close()
        try:
            os.close(exit_read_fd)
        except OSError:
            pass


from core.profiling.gpu_memory_logger import (
    GpuMemoryLogger,
    resolve_gpu_log_interval,
    resolve_gpu_log_path,
    should_enable_gpu_memory_logging,
)
from core.profiling.gpu_telemetry import (
    normalize_gpu_uuid,
    query_gpu_telemetry,
    resolve_nvml_device_handle,
)


class BenchmarkMode(Enum):
    """Benchmarking mode selection."""
    TRITON = "triton"  # Use triton.testing.do_bench
    PYTORCH = "pytorch"  # Use torch.utils.benchmark.Timer
    CUSTOM = "custom"  # Use CUDA Events / time.perf_counter


class _ObservedTimings(list):
    """Internal timing samples with their observation unit, preserved in results."""

    def __init__(self, values, *, sample_scope: Optional[str], iterations_per_sample: Optional[int]):
        super().__init__(values)
        self.sample_scope = sample_scope
        self.iterations_per_sample = iterations_per_sample


class ExecutionMode(str, Enum):
    """How the harness executes benchmarks."""
    SUBPROCESS = "subprocess"
    THREAD = "thread"


class LaunchVia(str, Enum):
    """Which launcher to use for running a benchmark."""
    PYTHON = "python"
    TORCHRUN = "torchrun"


def resolve_torchrun_nproc_per_node(configured_count: Optional[int]) -> int:
    """Use one local worker when the configuration omits a count."""
    return configured_count or 1


# Import BenchmarkDefaults to use as source of truth for defaults
try:
    from core.benchmark.defaults import BenchmarkDefaults, get_defaults
    _get_defaults_fn: Optional[Callable[[], BenchmarkDefaults]] = get_defaults
except ImportError:
    # Fallback if benchmark defaults are unavailable (docs builds)
    _get_defaults_fn = None


def _get_default_value(attr_name: str, fallback):
    """Get default value from BenchmarkDefaults, with fallback."""
    if _get_defaults_fn is None:
        return fallback
    defaults = _get_defaults_fn()
    return getattr(defaults, attr_name, fallback)


@dataclass
class BenchmarkConfig:
    """Configuration for a benchmark run.
    
    Default values are loaded from BenchmarkDefaults, which provides hardcoded defaults.
    This ensures a single source of truth for all configuration defaults.
    Configuration can be overridden via CLI flags or by passing values directly.
    
    Reproducibility Notes:
        - deterministic=True: Enables deterministic algorithms (torch.use_deterministic_algorithms).
          This ensures bitwise reproducibility but may impact performance:
          * cuDNN algorithms may be slower (no autotuning)
          * Some operations may use less efficient deterministic implementations
          * Operations without deterministic implementations may raise errors at runtime
          * Performance impact typically 5-20% depending on workload
          * Use only when reproducibility is more important than performance
        
        - seed: Sets random seeds for Python random, numpy, torch, and CUDA.
          When combined with deterministic=True, ensures reproducible results.
          Without deterministic=True, results may still vary due to non-deterministic algorithms.
    """
    # Use field(default_factory=...) to get defaults from BenchmarkDefaults at instance creation time
    # Each lambda calls _get_default_value() which calls get_defaults() to get current defaults
    iterations: int = field(default_factory=lambda: _get_default_value("iterations", 100))
    warmup: int = field(default_factory=lambda: _get_default_value("warmup", 10))
    min_run_time_ms: float = field(default_factory=lambda: _get_default_value("min_run_time_ms", 100.0))
    percentiles: List[float] = field(default_factory=lambda: (_get_default_value("percentiles", [25, 50, 75, 90, 99]) or [25, 50, 75, 90, 99]).copy())
    enable_memory_tracking: bool = field(default_factory=lambda: _get_default_value("enable_memory_tracking", False))
    deterministic: bool = field(default_factory=lambda: _get_default_value("deterministic", False))
    seed: Optional[int] = field(default_factory=lambda: _get_default_value("seed", None))
    capture_input_hashes: bool = False
    capture_verify_output: bool = False
    """Capture Python input values outside timing for a measured comparison."""
    device: Optional[torch.device] = None  # Not in BenchmarkDefaults (runtime-specific)
    expected_device_uuid: Optional[str] = None
    """Expected full-device GPU UUID. Configure together with expected_compute_capability."""
    expected_compute_capability: Optional[str] = None
    """Expected CUDA compute capability, normalized to ``major.minor``."""
    enable_profiling: bool = field(default_factory=lambda: _get_default_value("enable_profiling", False))
    enable_nsys: bool = field(default_factory=lambda: _get_default_value("enable_nsys", False))
    enable_ncu: bool = field(default_factory=lambda: _get_default_value("enable_ncu", False))
    enable_proton: bool = field(default_factory=lambda: _get_default_value("enable_proton", False))
    profiling_output_dir: Optional[str] = field(default_factory=lambda: _get_default_value("profiling_output_dir", None))
    subprocess_stderr_dir: Optional[str] = field(default_factory=lambda: _get_default_value("subprocess_stderr_dir", None))
    profile_mode: Optional[str] = field(default_factory=lambda: _get_default_value("profile_mode", "none"))
    profile_type: str = field(default_factory=lambda: _get_default_value("profile_type", "minimal"))
    nsys_preset_override: Optional[str] = field(default_factory=lambda: _get_default_value("nsys_preset_override", None))
    nsys_nvtx_include: Optional[List[str]] = field(default_factory=lambda: _get_default_value("nsys_nvtx_include", None))
    backend_policy: str = field(default_factory=lambda: _get_default_value("backend_policy", "performance"))
    enable_nvtx: Optional[bool] = field(default_factory=lambda: _get_default_value("enable_nvtx", None))
    enable_cleanup: bool = field(default_factory=lambda: _get_default_value("enable_cleanup", False))
    use_subprocess: bool = field(default_factory=lambda: _get_default_value("use_subprocess", True))
    execution_mode: Union[ExecutionMode, str, None] = field(default_factory=lambda: _get_default_value("execution_mode", None))
    launch_via: Union[LaunchVia, str] = field(default_factory=lambda: _get_default_value("launch_via", "python"))
    nproc_per_node: Optional[int] = field(default_factory=lambda: _get_default_value("nproc_per_node", None))
    nnodes: Optional[str] = field(default_factory=lambda: _get_default_value("nnodes", None))
    rdzv_backend: Optional[str] = field(default_factory=lambda: _get_default_value("rdzv_backend", None))
    rdzv_endpoint: Optional[str] = field(default_factory=lambda: _get_default_value("rdzv_endpoint", None))
    env_passthrough: List[str] = field(default_factory=lambda: (_get_default_value("env_passthrough", ["CUDA_VISIBLE_DEVICES"]) or []).copy())
    target_extra_args: Dict[str, List[str]] = field(default_factory=lambda: (_get_default_value("target_extra_args", {}) or {}).copy())
    multi_gpu_required: bool = field(default_factory=lambda: bool(_get_default_value("multi_gpu_required", False)))
    required_world_size: Optional[int] = field(default_factory=lambda: _get_default_value("required_world_size", None))
    minimum_visible_gpus: Optional[int] = None
    """Set when the number of visible devices differs from the process count."""
    single_gpu: bool = field(default_factory=lambda: bool(_get_default_value("single_gpu", False)))
    target_label: Optional[str] = None
    locked_fields: List[str] = field(default_factory=list)
    """Run-level settings that benchmark-provided configs may not replace."""
    _execution_mode_overridden: bool = field(init=False, repr=False, default=False)
    
    # Per-stage timeouts (in seconds)
    setup_timeout_seconds: Optional[float] = field(default_factory=lambda: _get_default_value("setup_timeout_seconds", 60))
    warmup_timeout_seconds: Optional[float] = field(default_factory=lambda: _get_default_value("warmup_timeout_seconds", None))
    measurement_timeout_seconds: float = field(default_factory=lambda: _get_default_value("measurement_timeout_seconds", 180))
    enable_gpu_memory_logging: bool = field(default_factory=lambda: _get_default_value("enable_gpu_memory_logging", False))
    gpu_memory_log_interval_seconds: float = field(default_factory=lambda: _get_default_value("gpu_memory_log_interval_seconds", 5.0))
    gpu_memory_log_path: Optional[str] = field(default_factory=lambda: _get_default_value("gpu_memory_log_path", None))
    profiling_timeout_seconds: Optional[float] = field(default_factory=lambda: _get_default_value("profiling_timeout_seconds", None))
    ncu_metric_set: str = field(default_factory=lambda: _get_default_value("ncu_metric_set", "auto"))
    pm_sampling_interval: Optional[int] = field(default_factory=lambda: _get_default_value("pm_sampling_interval", None))
    ncu_replay_mode: str = field(default_factory=lambda: _get_default_value("ncu_replay_mode", "application"))
    ncu_replay_mode_override: bool = field(default_factory=lambda: _get_default_value("ncu_replay_mode_override", False))
    profiling_warmup: Optional[int] = field(default_factory=lambda: _get_default_value("profiling_warmup", None))
    """Warmup iterations used by wrapper-based profiler runs (nsys/ncu/proton)."""
    profiling_iterations: Optional[int] = field(default_factory=lambda: _get_default_value("profiling_iterations", None))
    """Iteration count used by wrapper-based profiler runs (nsys/ncu/proton)."""
    profile_env_overrides: Optional[Dict[str, str]] = field(default_factory=lambda: _get_default_value("profile_env_overrides", None))
    """Optional environment overrides applied only to profiler subprocesses."""

    # Triton-style best practices (based on triton/testing.py)
    # See: https://github.com/triton-lang/triton/blob/main/python/triton/testing.py
    clear_l2_cache: bool = field(default_factory=lambda: _get_default_value("clear_l2_cache", True))
    """Clear L2 cache before each iteration to ensure fair memory-bound comparisons."""
    
    full_device_sync: bool = field(default_factory=lambda: _get_default_value("full_device_sync", True))
    """Use torch.cuda.synchronize() instead of event.synchronize() for stream-safe timing.
    Critical for protecting against multi-stream timing exploits (see Locus/KernelBench 2025)."""

    force_synchronize: bool = field(default_factory=lambda: _get_default_value("force_synchronize", False))
    """Force a device-wide synchronize immediately after benchmark_fn() (opt-in safeguard)."""

    timing_method: str = field(default_factory=lambda: _get_default_value("timing_method", "cuda_event"))
    """Timing method for CUDA benchmarks.

    - "cuda_event" (default): Use CUDA events for device-side timing.
    - "wall_clock": Use host wall clock timing + full device sync. Prefer this for
      workloads that launch work on non-default streams (e.g., framework runtimes).
    """
    
    grad_to_none: Optional[List[str]] = field(default_factory=lambda: _get_default_value("grad_to_none", None))
    """List of tensor attribute names to clear gradients for between iterations."""
    
    lock_gpu_clocks: bool = field(default_factory=lambda: _get_default_value("lock_gpu_clocks", False))
    """Lock GPU clocks for consistent benchmarking (requires nvidia-smi permissions)."""
    
    gpu_sm_clock_mhz: Optional[int] = field(default_factory=lambda: _get_default_value("gpu_sm_clock_mhz", None))
    """Target SM clock rate in MHz when lock_gpu_clocks=True."""
    
    gpu_mem_clock_mhz: Optional[int] = field(default_factory=lambda: _get_default_value("gpu_mem_clock_mhz", None))
    """Target memory clock rate in MHz when lock_gpu_clocks=True."""
    
    isolate_warmup_cache: bool = field(default_factory=lambda: _get_default_value("isolate_warmup_cache", True))
    """Clear L2 cache after warmup to prevent warmup from pre-populating caches for measurement.
    This ensures measurement iterations start with a cold L2 cache (Triton best practice)."""
    
    cross_validate_timing: bool = field(default_factory=lambda: _get_default_value("cross_validate_timing", True))
    """Cross-validate CUDA event timing against wall clock timing.
    Warns if CUDA events report significantly less time than wall clock,
    which could indicate timing manipulation or missing stream sync."""
    
    timing_cross_validation_threshold: float = field(default_factory=lambda: _get_default_value("timing_cross_validation_threshold", 0.5))
    """Threshold for timing cross-validation. If CUDA timing / wall clock < this value,
    a warning is issued. Default 0.5 means warn if CUDA reports < 50% of wall time."""
    
    enforce_config_immutability: bool = field(default_factory=lambda: _get_default_value("enforce_config_immutability", True))
    """Enforce that critical timing config (warmup, iterations) cannot be modified by benchmarks.
    If enabled, raises an error if these values change during benchmark execution."""
    
    # Adaptive iterations (Triton-style best practice)
    adaptive_iterations: bool = field(default_factory=lambda: _get_default_value("adaptive_iterations", True))
    """Enable adaptive iteration count to ensure statistically significant measurements.
    When enabled, iterations will be dynamically adjusted to achieve min_total_duration_ms.
    This is a Triton best practice for reliable benchmarking."""
    
    min_total_duration_ms: float = field(default_factory=lambda: _get_default_value("min_total_duration_ms", 100.0))
    """Minimum total duration for all measurement iterations (in ms).
    Only used when adaptive_iterations=True. Iterations continue until this duration is reached.
    Default 100ms provides a good balance of speed and statistical significance."""
    
    max_adaptive_iterations: int = field(default_factory=lambda: _get_default_value("max_adaptive_iterations", 10000))
    """Maximum iterations when using adaptive mode. Prevents runaway if kernels are very fast.
    Default 10000 should handle even microsecond-level kernels."""
    
    # CUDA Graph mode (Triton-style best practice)
    enable_cuda_graph: bool = field(default_factory=lambda: _get_default_value("enable_cuda_graph", False))
    """Enable CUDA Graph capture and replay for benchmarking.
    This can significantly reduce CPU overhead for repetitive kernel launches.
    The benchmark function is captured once, then replayed for all iterations.
    
    Requirements:
    - Benchmark must be deterministic (no data-dependent control flow)
    - All allocations must happen outside the graph
    - No CPU work inside benchmark_fn()
    
    Not compatible with:
    - Dynamic shapes
    - CPU-GPU synchronization inside benchmark_fn()
    - Host-side callbacks
    """
    
    cuda_graph_warmup_iters: int = field(default_factory=lambda: _get_default_value("cuda_graph_warmup_iters", 3))
    """Number of warmup iterations before CUDA graph capture.
    Graph capture requires a warm state for optimal performance."""
    
    # Additional Validity Protections (addressing remaining 49 issues)
    reset_memory_pool: bool = field(default_factory=lambda: _get_default_value("reset_memory_pool", True))
    """Reset CUDA memory pool before each benchmark to prevent memory reuse gaming."""
    
    disable_gc_during_timing: bool = field(default_factory=lambda: _get_default_value("disable_gc_during_timing", True))
    """Disable Python garbage collection during timing to prevent GC interference."""
    
    check_input_output_aliasing: bool = field(default_factory=lambda: _get_default_value("check_input_output_aliasing", True))
    """Verify output tensors don't alias input tensors (prevent pre-filled results)."""
    
    clear_compile_cache: bool = field(default_factory=lambda: _get_default_value("clear_compile_cache", True))
    """Clear torch.compile cache before benchmark to ensure consistent compilation state."""

    audit_stream_sync: bool = field(default_factory=lambda: _get_default_value("audit_stream_sync", True))
    """Enable CUDA stream auditing to catch missing synchronizations by default."""
    
    detect_setup_precomputation: bool = field(default_factory=lambda: _get_default_value("detect_setup_precomputation", True))
    """Hash inputs before/after setup() to detect pre-computation during setup."""

    detect_benchmark_fn_sync: bool = field(
        default_factory=lambda: _get_default_value("detect_benchmark_fn_sync", True)
    )
    """Statically inspect benchmark_fn() for explicit CUDA synchronization calls."""

    benchmark_fn_sync_policy: str = field(
        default_factory=lambda: _get_default_value("benchmark_fn_sync_policy", "warn")
    )
    """Policy for explicit synchronization inside benchmark_fn(): ignore, warn, or error."""

    detect_benchmark_fn_antipatterns: bool = field(
        default_factory=lambda: _get_default_value("detect_benchmark_fn_antipatterns", True)
    )
    """Statically inspect benchmark_fn() for hot-path performance anti-patterns."""

    benchmark_fn_antipattern_policy: str = field(
        default_factory=lambda: _get_default_value("benchmark_fn_antipattern_policy", "warn")
    )
    """Policy for hot-path anti-patterns inside benchmark_fn(): ignore, warn, or error."""
    
    monitor_gpu_state: bool = field(default_factory=lambda: _get_default_value("monitor_gpu_state", True))
    """Monitor GPU temperature, frequency, and power during benchmark."""

    monitor_backend_policy: bool = field(default_factory=lambda: _get_default_value("monitor_backend_policy", True))
    """Monitor backend precision policy flags for mutation during timing."""

    enforce_backend_policy_immutability: bool = field(
        default_factory=lambda: _get_default_value("enforce_backend_policy_immutability", True)
    )
    """Fail-fast when backend precision policy flags change during timing."""
    
    track_memory_allocations: bool = field(default_factory=lambda: _get_default_value("track_memory_allocations", True))
    """Track memory allocations during benchmark to detect suspicious patterns."""
    
    force_tensor_evaluation: bool = field(default_factory=lambda: _get_default_value("force_tensor_evaluation", True))
    """Force evaluation of lazy tensors by calling sync after operations."""

    enforce_environment_validation: bool = field(
        default_factory=lambda: _get_default_value("enforce_environment_validation", True)
    )
    """Fail-fast when validate_environment() reports errors.

    This should remain enabled for performance benchmarking. Virtualization is
    warning-only; disabling this gate is still useful only for correctness/unit
    test contexts where other host policy checks are intentionally bypassed.
    """

    validity_profile: str = field(default_factory=lambda: _get_default_value("validity_profile", "strict"))
    """Benchmark validity profile: strict (default) or portable.

    strict: fail-fast on environment and hardware capability requirements.
    portable: explicit opt-in mode for broader hardware support with loud warnings.
    """

    allow_virtualization: bool = field(default_factory=lambda: _get_default_value("allow_virtualization", False))
    """Compatibility flag retained for profile behavior wiring.

    Virtualization is warning-only in all profiles; this flag remains for
    profile-level compatibility semantics (for example telemetry relaxations).
    """

    allow_foreign_gpu_processes: bool = field(
        default_factory=lambda: _get_default_value("allow_foreign_gpu_processes", False)
    )
    """Warn instead of fail when unrelated CUDA compute processes are active on the benchmark GPU."""

    # Legacy timeout field (deprecated, use measurement_timeout_seconds)
    timeout_seconds: float = field(default_factory=lambda: _get_default_value("timeout_seconds", 180))

    # Graph capture cheat detection thresholds
    graph_capture_cheat_ratio_threshold: float = field(default_factory=lambda: _get_default_value("graph_capture_cheat_ratio_threshold", 10.0))
    """Max allowed capture/replay ratio before flagging a cheat (higher is more permissive)."""
    
    graph_capture_memory_threshold_mb: float = field(default_factory=lambda: _get_default_value("graph_capture_memory_threshold_mb", 100.0))
    """Memory allocated during capture above this threshold is considered suspicious."""
    
    # Profiler-specific timeouts
    nsys_timeout_seconds: float = field(default_factory=lambda: _get_default_value("nsys_timeout_seconds", 120))
    ncu_timeout_seconds: float = field(default_factory=lambda: _get_default_value("ncu_timeout_seconds", 3600))
    proton_timeout_seconds: float = field(default_factory=lambda: _get_default_value("proton_timeout_seconds", 120))
    
    # Timeout multiplier
    timeout_multiplier: float = field(default_factory=lambda: _get_default_value("timeout_multiplier", 1.0))
    
    def __post_init__(self):
        """Set enable_nvtx based on profiling if not explicitly set, apply timeout multiplier, and ensure percentiles is never None."""
        # CRITICAL: Ensure percentiles is always a list, never None (fixes comparison errors)
        if self.percentiles is None:
            self.percentiles = [25, 50, 75, 99]
        if self.env_passthrough is None:
            self.env_passthrough = []
        if self.target_extra_args is None:
            self.target_extra_args = {}
        self.locked_fields = sorted({str(name) for name in (self.locked_fields or [])})

        device_expectation = build_device_identity_expectation(
            self.expected_device_uuid,
            self.expected_compute_capability,
        )
        if device_expectation is not None:
            self.expected_device_uuid = device_expectation.expected_uuid
            self.expected_compute_capability = device_expectation.expected_compute_capability

        validity_profile = str(getattr(self, "validity_profile", "strict")).strip().lower()
        if validity_profile not in {"strict", "portable"}:
            raise ValueError(
                f"Invalid validity_profile={validity_profile!r}. Expected 'strict' or 'portable'."
            )
        self.validity_profile = validity_profile
        self.allow_virtualization = validity_profile == "portable"

        if self.adaptive_iterations:
            if (
                isinstance(self.max_adaptive_iterations, bool)
                or not isinstance(self.max_adaptive_iterations, int)
                or self.max_adaptive_iterations < 1
            ):
                raise ValueError("max_adaptive_iterations must be a positive integer")
            if (
                isinstance(self.min_total_duration_ms, bool)
                or not isinstance(self.min_total_duration_ms, (int, float))
                or not math.isfinite(self.min_total_duration_ms)
                or self.min_total_duration_ms <= 0
            ):
                raise ValueError("min_total_duration_ms must be finite and positive")
        
        # CRITICAL: Validate and enforce minimum warmup iterations
        # This ensures JIT/compile overhead is NEVER included in measurements.
        # See benchmark/defaults.py for rationale.
        from core.benchmark.defaults import validate_warmup, MINIMUM_WARMUP_ITERATIONS
        self.warmup = validate_warmup(self.warmup, context="BenchmarkConfig")
        
        if self.enable_nvtx is None:
            # Auto-enable NVTX whenever profiling is requested (for nsys traces)
            self.enable_nvtx = self.enable_profiling

        if self.nsys_preset_override is not None:
            preset = str(self.nsys_preset_override).strip().lower()
            if preset not in {"light", "full"}:
                raise ValueError(
                    f"Invalid nsys_preset_override={self.nsys_preset_override!r}. Expected 'light' or 'full'."
                )
            self.nsys_preset_override = preset
        
        # Apply timeout multiplier to all timeout fields
        if self.timeout_multiplier != 1.0:
            def _apply_timeout_multiplier(field_name: str) -> None:
                current_value = getattr(self, field_name)
                if current_value is None:
                    return
                default_value = _get_default_value(field_name, current_value)
                if current_value == default_value:
                    setattr(
                        self,
                        field_name,
                        current_value * self.timeout_multiplier,
                    )
            
            _apply_timeout_multiplier("setup_timeout_seconds")
            _apply_timeout_multiplier("warmup_timeout_seconds")
            _apply_timeout_multiplier("measurement_timeout_seconds")
            _apply_timeout_multiplier("profiling_timeout_seconds")
            _apply_timeout_multiplier("nsys_timeout_seconds")
            _apply_timeout_multiplier("ncu_timeout_seconds")
            _apply_timeout_multiplier("proton_timeout_seconds")
            _apply_timeout_multiplier("timeout_seconds")  # Legacy field
        
        # Set defaults for None timeouts
        if self.warmup_timeout_seconds is None:
            # Warmup timeout defaults to measurement timeout
            self.warmup_timeout_seconds = self.measurement_timeout_seconds
        if self.profiling_timeout_seconds is None:
            # Profiling timeout defaults to max of nsys/ncu timeouts
            self.profiling_timeout_seconds = max(self.nsys_timeout_seconds, self.ncu_timeout_seconds, self.proton_timeout_seconds)

        self._execution_mode_overridden = self.execution_mode is not None
        self._sync_execution_mode()
        self._sync_launch_via()

    def _sync_execution_mode(self) -> None:
        """Ensure execution_mode and use_subprocess remain consistent."""
        override = getattr(self, "_execution_mode_overridden", False)
        mode = self.execution_mode
        if not override:
            mode = ExecutionMode.SUBPROCESS if self.use_subprocess else ExecutionMode.THREAD
        else:
            if isinstance(mode, str):
                try:
                    mode = ExecutionMode(mode.lower())
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid execution_mode '{mode}'. Expected 'subprocess' or 'thread'."
                    ) from exc
            elif not isinstance(mode, ExecutionMode):
                raise TypeError(
                    f"execution_mode must be a string or ExecutionMode, got {type(mode).__name__}"
                )
        self.use_subprocess = (mode == ExecutionMode.SUBPROCESS)
        self.execution_mode = mode

    def _sync_launch_via(self) -> None:
        """Normalize launch_via to LaunchVia enum."""
        mode = self.launch_via
        if isinstance(mode, str):
            try:
                mode = LaunchVia(mode.lower())
            except ValueError as exc:
                raise ValueError(
                    f"Invalid launch_via '{mode}'. Expected 'python' or 'torchrun'."
                ) from exc
        elif not isinstance(mode, LaunchVia):
            raise TypeError(
                f"launch_via must be a string or LaunchVia, got {type(mode).__name__}"
            )
        self.launch_via = mode

    def set_execution_mode(self, mode: Union[ExecutionMode, str]) -> None:
        """Explicitly set execution mode and mark it as user-overridden."""
        self.execution_mode = mode
        self._execution_mode_overridden = True
        self._sync_execution_mode()
        
        # Backward compatibility: sync timeout_seconds with measurement_timeout_seconds
        # (This ensures legacy code using timeout_seconds still works)
        if self.timeout_seconds == 15 and self.measurement_timeout_seconds != 15:
            # If timeout_seconds wasn't explicitly changed, sync it
            self.timeout_seconds = self.measurement_timeout_seconds
    
    def get_effective_timeout(self, stage: str) -> Optional[float]:
        """Get effective timeout for a given stage, accounting for multiplier.
        
        Args:
            stage: One of 'setup', 'warmup', 'measurement', 'profiling', 'torch', 'nsys', 'ncu', 'proton'
            
        Returns:
            Timeout in seconds, or None if no timeout for this stage
        """
        return self.timing.timeout_for(stage)
    
    def capture_timing_snapshot(self) -> Dict[str, Any]:
        """Capture a snapshot of timing-critical configuration values.
        
        Used to detect if a benchmark modifies timing config during execution,
        which would be a form of timing manipulation.
        
        Returns:
            Dict of timing-critical field names to their values
        """
        return self.timing.snapshot()

    @property
    def timing(self) -> "BenchmarkTimingView":
        return _build_timing_view_from_mapping(self.__dict__)

    @property
    def profiling(self) -> "BenchmarkProfilingView":
        return _build_profiling_view_from_mapping(self.__dict__)

    @property
    def validity(self) -> "BenchmarkValidityView":
        return _build_validity_view_from_mapping(self.__dict__)

    @property
    def launch(self) -> "BenchmarkLaunchView":
        return _build_launch_view_from_mapping(self.__dict__)

    @property
    def output(self) -> "BenchmarkOutputView":
        return _build_output_view_from_mapping(self.__dict__)

    def capture_config_snapshot(self) -> Dict[str, Any]:
        """Capture a snapshot of all public configuration values.

        Used to detect runtime mutation of BenchmarkConfig during execution.
        Benchmarks MUST treat harness configuration as immutable once a run starts.
        """
        snapshot: Dict[str, Any] = {}
        for key, value in self.__dict__.items():
            if str(key).startswith("_"):
                continue
            snapshot[str(key)] = _freeze_benchmark_config_value(value)
        return snapshot

    def verify_config_unchanged(self, snapshot: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
        """Verify configuration values haven't changed since snapshot.

        Args:
            snapshot: Dict from capture_config_snapshot()

        Returns:
            Tuple of (unchanged, error_message)
        """
        current = self.capture_config_snapshot()
        changes: List[str] = []
        all_keys = set(snapshot.keys()) | set(current.keys())
        for key in sorted(all_keys):
            if snapshot.get(key) != current.get(key):
                changes.append(f"{key}: {snapshot.get(key)!r} -> {current.get(key)!r}")
        if changes:
            preview = "; ".join(changes[:10])
            if len(changes) > 10:
                preview = f"{preview}; ... (+{len(changes) - 10} more)"
            return False, f"BenchmarkConfig modified during execution: {preview}"
        return True, None
    
    def verify_timing_unchanged(self, snapshot: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
        """Verify timing-critical fields haven't changed since snapshot.
        
        Args:
            snapshot: Dict from capture_timing_snapshot()
            
        Returns:
            Tuple of (unchanged, error_message)
        """
        current = self.capture_timing_snapshot()
        changes = []
        for key, original_value in snapshot.items():
            current_value = current.get(key)
            if current_value != original_value:
                changes.append(f"{key}: {original_value} -> {current_value}")
        
        if changes:
            return False, f"Timing config modified during execution: {'; '.join(changes)}"
        return True, None


_CONFIG_RECEIPT_FIELDS = (
    "iterations",
    "warmup",
    "adaptive_iterations",
    "force_synchronize",
    "single_gpu",
    "profile_type",
    "enable_profiling",
    "pm_sampling_interval",
    "graph_capture_cheat_ratio_threshold",
    "graph_capture_memory_threshold_mb",
    "deterministic",
    "seed",
    "execution_mode",
    "use_subprocess",
    "launch_via",
    "target_label",
    "locked_fields",
    "required_world_size",
    "nproc_per_node",
    "nnodes",
)
_CONFIG_RECEIPT_SOURCES = frozenset({"configured", "worker", "launcher"})


def _benchmark_config_receipt(
    config: BenchmarkConfig,
    *,
    source: Literal["configured", "worker", "launcher"] = "configured",
) -> Dict[str, Any]:
    """Serialize launch and timing settings with their evidence source."""

    if source not in _CONFIG_RECEIPT_SOURCES:
        allowed = ", ".join(sorted(_CONFIG_RECEIPT_SOURCES))
        raise ValueError(
            f"Unsupported config receipt source {source!r}. Expected one of: {allowed}"
        )

    def _serialize(value: Any) -> Any:
        if isinstance(value, Enum):
            return value.value
        if isinstance(value, dict):
            return {str(key): _serialize(item) for key, item in value.items()}
        if isinstance(value, (list, tuple, set, frozenset)):
            return [_serialize(item) for item in value]
        if isinstance(value, torch.device):
            return str(value)
        return value

    receipt = {
        name: _serialize(getattr(config, name, None))
        for name in _CONFIG_RECEIPT_FIELDS
    }
    receipt["receipt_source"] = source
    return receipt

@dataclass(frozen=True)
class BenchmarkTimingView:
    iterations: int
    warmup: int
    min_run_time_ms: float
    percentiles: Tuple[float, ...]
    timing_method: str
    full_device_sync: bool
    force_synchronize: bool
    adaptive_iterations: bool
    min_total_duration_ms: float
    max_adaptive_iterations: int
    enable_cuda_graph: bool
    cuda_graph_warmup_iters: int
    setup_timeout_seconds: Optional[float]
    warmup_timeout_seconds: Optional[float]
    measurement_timeout_seconds: float
    profiling_timeout_seconds: Optional[float]
    nsys_timeout_seconds: float
    ncu_timeout_seconds: float
    proton_timeout_seconds: float
    timeout_multiplier: float

    def timeout_for(self, stage: str) -> Optional[float]:
        return {
            "setup": self.setup_timeout_seconds,
            "warmup": self.warmup_timeout_seconds,
            "measurement": self.measurement_timeout_seconds,
            "profiling": self.profiling_timeout_seconds,
            "torch": self.profiling_timeout_seconds,
            "nsys": self.nsys_timeout_seconds,
            "ncu": self.ncu_timeout_seconds,
            "proton": self.proton_timeout_seconds,
        }.get(stage)

    def snapshot(self) -> Dict[str, Any]:
        return {
            "warmup": self.warmup,
            "iterations": self.iterations,
            "min_run_time_ms": self.min_run_time_ms,
        }


@dataclass(frozen=True)
class BenchmarkProfilingView:
    enable_profiling: bool
    enable_nsys: bool
    enable_ncu: bool
    enable_proton: bool
    enable_nvtx: Optional[bool]
    profile_mode: Optional[str]
    profile_type: str
    nsys_preset_override: Optional[str]
    nsys_nvtx_include: Optional[Tuple[str, ...]]
    ncu_metric_set: str
    pm_sampling_interval: Optional[int]
    ncu_replay_mode: str
    ncu_replay_mode_override: bool
    profiling_warmup: Optional[int]
    profiling_iterations: Optional[int]
    profile_env_overrides: Optional[MappingProxyType]


@dataclass(frozen=True)
class BenchmarkValidityView:
    validity_profile: str
    expected_device_uuid: Optional[str]
    expected_compute_capability: Optional[str]
    enforce_environment_validation: bool
    allow_virtualization: bool
    allow_foreign_gpu_processes: bool
    clear_l2_cache: bool
    isolate_warmup_cache: bool
    cross_validate_timing: bool
    timing_cross_validation_threshold: float
    enforce_config_immutability: bool
    reset_memory_pool: bool
    disable_gc_during_timing: bool
    check_input_output_aliasing: bool
    clear_compile_cache: bool
    audit_stream_sync: bool
    detect_setup_precomputation: bool
    detect_benchmark_fn_sync: bool
    benchmark_fn_sync_policy: str
    detect_benchmark_fn_antipatterns: bool
    benchmark_fn_antipattern_policy: str
    monitor_gpu_state: bool
    monitor_backend_policy: bool
    enforce_backend_policy_immutability: bool
    track_memory_allocations: bool
    force_tensor_evaluation: bool
    lock_gpu_clocks: bool
    gpu_sm_clock_mhz: Optional[int]
    gpu_mem_clock_mhz: Optional[int]
    graph_capture_cheat_ratio_threshold: float
    graph_capture_memory_threshold_mb: float


@dataclass(frozen=True)
class BenchmarkLaunchView:
    execution_mode: Union["ExecutionMode", str, None]
    use_subprocess: bool
    launch_via: Union["LaunchVia", str]
    nproc_per_node: Optional[int]
    nnodes: Optional[str]
    rdzv_backend: Optional[str]
    rdzv_endpoint: Optional[str]
    env_passthrough: Tuple[str, ...]
    target_extra_args: MappingProxyType
    multi_gpu_required: bool
    required_world_size: Optional[int]
    minimum_visible_gpus: Optional[int]
    single_gpu: bool
    backend_policy: str
    deterministic: bool
    seed: Optional[int]
    device: Optional[torch.device]


@dataclass(frozen=True)
class BenchmarkOutputView:
    enable_memory_tracking: bool
    profiling_output_dir: Optional[str]
    subprocess_stderr_dir: Optional[str]
    enable_cleanup: bool
    enable_gpu_memory_logging: bool
    gpu_memory_log_interval_seconds: float
    gpu_memory_log_path: Optional[str]
    target_label: Optional[str]


def _build_timing_view_from_mapping(values: Dict[str, Any]) -> BenchmarkTimingView:
    return BenchmarkTimingView(
        iterations=int(values["iterations"]),
        warmup=int(values["warmup"]),
        min_run_time_ms=float(values["min_run_time_ms"]),
        percentiles=tuple(float(v) for v in values.get("percentiles", ()) or ()),
        timing_method=str(values["timing_method"]),
        full_device_sync=bool(values["full_device_sync"]),
        force_synchronize=bool(values["force_synchronize"]),
        adaptive_iterations=bool(values["adaptive_iterations"]),
        min_total_duration_ms=float(values["min_total_duration_ms"]),
        max_adaptive_iterations=int(values["max_adaptive_iterations"]),
        enable_cuda_graph=bool(values["enable_cuda_graph"]),
        cuda_graph_warmup_iters=int(values["cuda_graph_warmup_iters"]),
        setup_timeout_seconds=cast(Optional[float], values.get("setup_timeout_seconds")),
        warmup_timeout_seconds=cast(Optional[float], values.get("warmup_timeout_seconds")),
        measurement_timeout_seconds=float(values["measurement_timeout_seconds"]),
        profiling_timeout_seconds=cast(Optional[float], values.get("profiling_timeout_seconds")),
        nsys_timeout_seconds=float(values["nsys_timeout_seconds"]),
        ncu_timeout_seconds=float(values["ncu_timeout_seconds"]),
        proton_timeout_seconds=float(values["proton_timeout_seconds"]),
        timeout_multiplier=float(values["timeout_multiplier"]),
    )


def _build_profiling_view_from_mapping(values: Dict[str, Any]) -> BenchmarkProfilingView:
    nsys_nvtx_include = values.get("nsys_nvtx_include")
    return BenchmarkProfilingView(
        enable_profiling=bool(values["enable_profiling"]),
        enable_nsys=bool(values["enable_nsys"]),
        enable_ncu=bool(values["enable_ncu"]),
        enable_proton=bool(values["enable_proton"]),
        enable_nvtx=cast(Optional[bool], values.get("enable_nvtx")),
        profile_mode=cast(Optional[str], values.get("profile_mode")),
        profile_type=str(values["profile_type"]),
        nsys_preset_override=cast(Optional[str], values.get("nsys_preset_override")),
        nsys_nvtx_include=tuple(str(v) for v in nsys_nvtx_include) if nsys_nvtx_include else None,
        ncu_metric_set=str(values["ncu_metric_set"]),
        pm_sampling_interval=cast(Optional[int], values.get("pm_sampling_interval")),
        ncu_replay_mode=str(values["ncu_replay_mode"]),
        ncu_replay_mode_override=bool(values["ncu_replay_mode_override"]),
        profiling_warmup=cast(Optional[int], values.get("profiling_warmup")),
        profiling_iterations=cast(Optional[int], values.get("profiling_iterations")),
        profile_env_overrides=cast(
            Optional[MappingProxyType],
            _freeze_benchmark_config_value(values.get("profile_env_overrides")),
        ),
    )


def _build_validity_view_from_mapping(values: Dict[str, Any]) -> BenchmarkValidityView:
    return BenchmarkValidityView(
        validity_profile=str(values["validity_profile"]),
        expected_device_uuid=cast(Optional[str], values.get("expected_device_uuid")),
        expected_compute_capability=cast(
            Optional[str], values.get("expected_compute_capability")
        ),
        enforce_environment_validation=bool(values["enforce_environment_validation"]),
        allow_virtualization=bool(values["allow_virtualization"]),
        allow_foreign_gpu_processes=bool(values["allow_foreign_gpu_processes"]),
        clear_l2_cache=bool(values["clear_l2_cache"]),
        isolate_warmup_cache=bool(values["isolate_warmup_cache"]),
        cross_validate_timing=bool(values["cross_validate_timing"]),
        timing_cross_validation_threshold=float(values["timing_cross_validation_threshold"]),
        enforce_config_immutability=bool(values["enforce_config_immutability"]),
        reset_memory_pool=bool(values["reset_memory_pool"]),
        disable_gc_during_timing=bool(values["disable_gc_during_timing"]),
        check_input_output_aliasing=bool(values["check_input_output_aliasing"]),
        clear_compile_cache=bool(values["clear_compile_cache"]),
        audit_stream_sync=bool(values["audit_stream_sync"]),
        detect_setup_precomputation=bool(values["detect_setup_precomputation"]),
        detect_benchmark_fn_sync=bool(values["detect_benchmark_fn_sync"]),
        benchmark_fn_sync_policy=str(values["benchmark_fn_sync_policy"]),
        detect_benchmark_fn_antipatterns=bool(values["detect_benchmark_fn_antipatterns"]),
        benchmark_fn_antipattern_policy=str(values["benchmark_fn_antipattern_policy"]),
        monitor_gpu_state=bool(values["monitor_gpu_state"]),
        monitor_backend_policy=bool(values["monitor_backend_policy"]),
        enforce_backend_policy_immutability=bool(values["enforce_backend_policy_immutability"]),
        track_memory_allocations=bool(values["track_memory_allocations"]),
        force_tensor_evaluation=bool(values["force_tensor_evaluation"]),
        lock_gpu_clocks=bool(values["lock_gpu_clocks"]),
        gpu_sm_clock_mhz=cast(Optional[int], values.get("gpu_sm_clock_mhz")),
        gpu_mem_clock_mhz=cast(Optional[int], values.get("gpu_mem_clock_mhz")),
        graph_capture_cheat_ratio_threshold=float(values["graph_capture_cheat_ratio_threshold"]),
        graph_capture_memory_threshold_mb=float(values["graph_capture_memory_threshold_mb"]),
    )


def _build_launch_view_from_mapping(values: Dict[str, Any]) -> BenchmarkLaunchView:
    env_passthrough = values.get("env_passthrough") or []
    return BenchmarkLaunchView(
        execution_mode=cast(Union["ExecutionMode", str, None], values.get("execution_mode")),
        use_subprocess=bool(values["use_subprocess"]),
        launch_via=cast(Union["LaunchVia", str], values["launch_via"]),
        nproc_per_node=cast(Optional[int], values.get("nproc_per_node")),
        nnodes=cast(Optional[str], values.get("nnodes")),
        rdzv_backend=cast(Optional[str], values.get("rdzv_backend")),
        rdzv_endpoint=cast(Optional[str], values.get("rdzv_endpoint")),
        env_passthrough=tuple(str(v) for v in env_passthrough),
        target_extra_args=cast(
            MappingProxyType,
            _freeze_benchmark_config_value(values.get("target_extra_args") or {}),
        ),
        multi_gpu_required=bool(values["multi_gpu_required"]),
        required_world_size=cast(Optional[int], values.get("required_world_size")),
        minimum_visible_gpus=cast(Optional[int], values.get("minimum_visible_gpus")),
        single_gpu=bool(values["single_gpu"]),
        backend_policy=str(values["backend_policy"]),
        deterministic=bool(values["deterministic"]),
        seed=cast(Optional[int], values.get("seed")),
        device=cast(Optional[torch.device], values.get("device")),
    )


def _build_output_view_from_mapping(values: Dict[str, Any]) -> BenchmarkOutputView:
    return BenchmarkOutputView(
        enable_memory_tracking=bool(values["enable_memory_tracking"]),
        profiling_output_dir=cast(Optional[str], values.get("profiling_output_dir")),
        subprocess_stderr_dir=cast(Optional[str], values.get("subprocess_stderr_dir")),
        enable_cleanup=bool(values["enable_cleanup"]),
        enable_gpu_memory_logging=bool(values["enable_gpu_memory_logging"]),
        gpu_memory_log_interval_seconds=float(values["gpu_memory_log_interval_seconds"]),
        gpu_memory_log_path=cast(Optional[str], values.get("gpu_memory_log_path")),
        target_label=cast(Optional[str], values.get("target_label")),
    )


def _freeze_benchmark_config_value(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({k: _freeze_benchmark_config_value(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(_freeze_benchmark_config_value(v) for v in value)
    if isinstance(value, tuple):
        return tuple(_freeze_benchmark_config_value(v) for v in value)
    if isinstance(value, set):
        return frozenset(_freeze_benchmark_config_value(v) for v in value)
    return value


class ReadOnlyBenchmarkConfigView:
    """Read-only view of BenchmarkConfig exposed to benchmark code.

    Benchmarks MUST NOT mutate harness configuration at runtime. The harness
    passes this view via ``benchmark._config`` so that accidental or intentional
    mutation attempts fail fast without affecting harness behavior.
    """

    __slots__ = ("_values",)

    def __init__(self, values: Dict[str, Any]) -> None:
        object.__setattr__(self, "_values", values)

    @classmethod
    def from_config(cls, config: "BenchmarkConfig") -> "ReadOnlyBenchmarkConfigView":
        values: Dict[str, Any] = {}
        for key, value in config.__dict__.items():
            if str(key).startswith("_"):
                continue
            values[str(key)] = _freeze_benchmark_config_value(value)
        return cls(values)

    def __getattr__(self, name: str) -> Any:
        values = object.__getattribute__(self, "_values")
        if name in values:
            return values[name]
        raise AttributeError(f"{self.__class__.__name__} has no attribute {name!r}")

    @property
    def timing(self) -> BenchmarkTimingView:
        return _build_timing_view_from_mapping(object.__getattribute__(self, "_values"))

    @property
    def profiling(self) -> BenchmarkProfilingView:
        return _build_profiling_view_from_mapping(object.__getattribute__(self, "_values"))

    @property
    def validity(self) -> BenchmarkValidityView:
        return _build_validity_view_from_mapping(object.__getattribute__(self, "_values"))

    @property
    def launch(self) -> BenchmarkLaunchView:
        return _build_launch_view_from_mapping(object.__getattribute__(self, "_values"))

    @property
    def output(self) -> BenchmarkOutputView:
        return _build_output_view_from_mapping(object.__getattribute__(self, "_values"))

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(
            "Benchmark config is read-only during execution. "
            "Override get_config() to return desired config values."
        )

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({dict(object.__getattribute__(self, '_values'))!r})"


@dataclass
class WorkloadMetadata:
    """Metadata describing workload units processed per benchmark iteration."""
    
    requests_per_iteration: float = 1.0
    tokens_per_iteration: Optional[float] = None
    samples_per_iteration: Optional[float] = None
    bytes_per_iteration: Optional[float] = None
    custom_units_per_iteration: Optional[float] = None
    custom_unit_name: Optional[str] = None
    goodput: Optional[float] = None


@dataclass
class TorchrunLaunchSpec:
    """Declarative description of a torchrun invocation."""

    script_path: Optional[Path] = None
    module_name: Optional[str] = None
    script_args: List[str] = field(default_factory=list)
    env: Dict[str, str] = field(default_factory=dict)
    parse_rank0_only: bool = True
    multi_gpu_required: bool = False
    name: Optional[str] = None
    config_arg_map: Dict[str, str] = field(default_factory=dict)
    # Opt-in post-exit transport hook.  Generic torchrun benchmarks leave this
    # unset; the four ZeRO adapters use it to validate fresh per-rank results.
    result_callback: Optional[str] = None
    timing_source: Literal["process_wall", "rank0_time_per_iter_ms"] = "process_wall"
    timing_iterations_per_sample: Optional[int] = None

    def __post_init__(self) -> None:
        if self.timing_source == "process_wall":
            if self.timing_iterations_per_sample is not None:
                raise ValueError(
                    "Torchrun process_wall timing cannot declare "
                    "timing_iterations_per_sample"
                )
            return
        if self.timing_source != "rank0_time_per_iter_ms":
            raise ValueError(
                f"Unsupported torchrun timing_source: {self.timing_source!r}"
            )
        count = self.timing_iterations_per_sample
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise ValueError(
                "Torchrun rank0_time_per_iter_ms timing requires a positive "
                "timing_iterations_per_sample"
            )


# BenchmarkResult is provided by benchmark_models.py
BenchmarkResult = PydanticBenchmarkResult


class BaseBenchmark:
    """Base class for benchmarks with shared functionality.
    
    Provides common patterns for device resolution, setup, teardown, validation,
    NVTX range management (_nvtx_range()), and CUDA synchronization (_synchronize()).
    Benchmarks should inherit from this class (or a helper base that derives from it).
    
    Usage:
        class MyBenchmark(BaseBenchmark):
            def __init__(self):
                super().__init__()
                self.model = None
                self.data = None
            
            def setup(self) -> None:
                torch.manual_seed(42)
                self.model = nn.Linear(256, 256).to(self.device)
                self.data = torch.randn(32, 256, device=self.device)
                torch.cuda.synchronize()
            
            def benchmark_fn(self) -> None:
                with self._nvtx_range("my_benchmark"):
                    _ = self.model(self.data)
    """
    
    allow_cpu: bool = False
    multi_gpu_required: bool = False
    required_world_size: Optional[int] = None
    story_metadata: Optional[Dict[str, Any]] = None

    def __init__(self):
        """Initialize benchmark without forcing runtime-only device checks.

        Static inspection paths should be able to instantiate benchmarks and
        read metadata or input signatures without bringing up CUDA. The first
        actual access to ``self.device`` still fails fast when CUDA is required.
        """
        self._device: Optional[torch.device] = None
        self._config = None  # Cache for get_config()
        self._workload_metadata: Optional[WorkloadMetadata] = None
        self._workload_registered: bool = False
        self._execution_marker: Optional[torch.Tensor] = None
        self._verification_payload = None
        self._nvtx_config_cache: Optional[Any] = None
        self._nvtx_enabled_cache = False

    @property
    def device(self) -> torch.device:
        if self._device is None:
            self._device = self._resolve_device()
        return self._device

    @device.setter
    def device(self, value: Optional[torch.device]) -> None:
        self._device = value
    
    def _resolve_device(self) -> torch.device:
        """Resolve CUDA device, failing fast if CUDA is not available.
        
        Returns:
            torch.device("cuda") if CUDA is available
            
        Raises:
            RuntimeError: If CUDA is not available (NVIDIA GPU required)
        """
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(self, "allow_cpu", False):
            return torch.device("cpu")
        raise RuntimeError("CUDA required - NVIDIA GPU and tools must be available")
    
    def setup(self) -> None:
        """Setup phase: initialize models, data, etc.
        
        Subclasses should override this method to implement their specific setup logic.
        """
        pass
    
    def benchmark_fn(self) -> None:
        """Function to benchmark. Must be callable with no args.
        
        Subclasses must override this method to implement their benchmark logic.
        """
        raise NotImplementedError("Subclasses must implement benchmark_fn()")

    def capture_verification_payload(self) -> None:
        """Optional post-timing hook to set verification payload.

        Benchmarks that want to keep the timed hot path clean can override this
        method and call ``_set_verification_payload()`` using tensors already
        produced by the timing run. The harness calls this once after
        measurement (and VerifyRunner calls it after verify runs).
        """
        return None
    
    def teardown(self) -> None:
        """Cleanup phase.
        
        Default implementation clears CUDA cache. Subclasses can override
        to add additional cleanup logic.
        """
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        # Clear any cached config from a previous harness run
        self._config = None
        self._nvtx_config_cache = None
        self._nvtx_enabled_cache = False
    
    def get_config(self) -> Optional[BenchmarkConfig]:
        """Return the active harness config when available.
        
        Subclasses can override to provide custom overrides; the harness
        will still stash the merged config on ``self._config`` for runtime checks.
        """
        return getattr(self, "_config", None)

    def get_evaluation_contract(self) -> Optional["EvaluationContract"]:
        """Return an explicit evaluation-provenance contract when applicable."""
        return None

    def get_verify_inputs(self) -> Dict[str, torch.Tensor]:
        """Return input tensors used for verification/aliasing checks."""
        if isinstance(self, VerificationPayloadMixin):
            # Payload-backed benchmarks raise RuntimeError until capture_verification_payload()
            # populates the payload. Compliance tooling treats RuntimeError as "not executed yet".
            return VerificationPayloadMixin.get_verify_inputs(self)
        raise NotImplementedError(
            f"{self.__class__.__name__} must implement get_verify_inputs() explicitly or call "
            "_set_verification_payload() from capture_verification_payload() (post-timing)."
        )

    def get_torchrun_spec(self, config: Optional[BenchmarkConfig] = None) -> Optional[TorchrunLaunchSpec]:
        """Optional torchrun launch description for multi-GPU benchmarks."""
        return None
    
    def validate_result(self) -> Optional[str]:
        """Validate benchmark result, return error message if invalid.
        
        Default implementation returns None (no validation).
        Subclasses should override to implement validation logic.
        
        Returns:
            None if validation passes, or error message string if validation fails
        """
        return None

    def get_verify_output(self) -> torch.Tensor:
        """Return the output tensor for verification comparison.
        
        MANDATORY: Every benchmark MUST implement this method explicitly.
        There are NO fallbacks or auto-detection.
        
        This method is used by the verification system to compare outputs
        between baseline and optimized benchmarks.
        
        Returns:
            Output tensor for verification
            
        Raises:
            NotImplementedError: If subclass doesn't implement this method
        """
        if isinstance(self, VerificationPayloadMixin):
            # Payload-backed benchmarks raise RuntimeError until capture_verification_payload()
            # populates the payload. Compliance tooling treats RuntimeError as "not executed yet".
            return VerificationPayloadMixin.get_verify_output(self)
        raise NotImplementedError(
            f"{self.__class__.__name__} must implement get_verify_output() explicitly or call "
            "_set_verification_payload() from capture_verification_payload() (post-timing) to register outputs. "
            "Checksums or fixed scalars are not allowed—surface the real tensor (or a representative slice)."
        )

    def skip_input_verification(self) -> bool:
        """Return True to skip input equivalence verification for this benchmark.
        
        Override this in benchmarks where input verification is not applicable
        (e.g., benchmarks that intentionally use different input sizes to test
        scaling behavior, or informational benchmarks).
        
        Returns:
            False by default (verification enabled)
        """
        # Allow opt-in skips via attribute without overriding the method
        if getattr(self, "skip_input_check", False):
            return True
        return False

    def skip_output_verification(self) -> bool:
        """Return True to skip output correctness verification for this benchmark.
        
        Override this in benchmarks where output verification is not applicable
        (e.g., benchmarks that produce non-deterministic outputs, or benchmarks
        that test different algorithms with legitimately different results).
        
        Returns:
            False by default (verification enabled)
        """
        # Allow opt-in skips via attribute without overriding the method
        if getattr(self, "skip_output_check", False):
            return True
        return False

    def get_input_signature(self) -> Dict[str, Any]:
        """MANDATORY: Return a signature describing this benchmark's input workload.
        
        Used by the harness to verify that baseline and optimized benchmarks
        operate on equivalent workloads. Without this verification, performance
        comparisons are meaningless.
        
        The signature MUST capture all parameters that affect workload size:
        - Tensor shapes (batch_size, seq_len, hidden_size, etc.)
        - Model parameters (num_layers, num_heads, etc.)
        - Any other configuration that affects computational work
        
        NO AUTO-INFERENCE. NO FALLBACKS. EVERYTHING EXPLICIT.
        
        Every benchmark MUST override this method and return a non-empty dict.
        
        Returns:
            Dict describing the input workload (MUST be non-empty)
            
        Raises:
            NotImplementedError: If not overridden by subclass
        """
        if isinstance(self, VerificationPayloadMixin):
            # Payload-backed benchmarks raise RuntimeError until capture_verification_payload()
            # populates the payload. Compliance tooling treats RuntimeError as "not executed yet".
            return VerificationPayloadMixin.get_input_signature(self)
        raise NotImplementedError(
            f"{self.__class__.__name__} must implement get_input_signature() explicitly. "
            "NO AUTO-INFERENCE. NO FALLBACKS. Return a dict with workload parameters "
            "(e.g., {'batch_size': 32, 'seq_len': 512}) or call _set_verification_payload() "
            "from capture_verification_payload() (post-timing)."
        )

    def get_output_tolerance(self) -> Tuple[float, float]:
        """MANDATORY: Return (rtol, atol) tolerance for output comparison."""
        if isinstance(self, VerificationPayloadMixin):
            # Payload-backed benchmarks raise RuntimeError until capture_verification_payload()
            # populates the payload. Compliance tooling treats RuntimeError as "not executed yet".
            return VerificationPayloadMixin.get_output_tolerance(self)
        raise NotImplementedError(
            f"{self.__class__.__name__} must implement get_output_tolerance() explicitly or provide a "
            "tolerance via _set_verification_payload() from capture_verification_payload() (post-timing)."
        )

    def get_output_tolerances(self) -> Optional[Dict[str, Tuple[float, float]]]:
        """Return an optional exact-keyed per-output tolerance policy."""
        if isinstance(self, VerificationPayloadMixin):
            return VerificationPayloadMixin.get_output_tolerances(self)
        return None

    def get_custom_streams(self) -> List["torch.cuda.Stream"]:
        """Return any non-default streams used by this benchmark."""
        return []

    # When True, all streams observed by the StreamAuditor will be treated as
    # declared for timing validation. Benchmarks can set this to False to opt
    # out and rely solely on get_custom_streams().
    declare_all_streams: bool = True

    def mark_execution_complete(self) -> None:
        """Mark that this benchmark executed work on this rank/device."""
        try:
            self._execution_marker = torch.tensor([1.0], device=self.device)
        except Exception:
            self._execution_marker = torch.tensor([1.0])

    def _verify_kernel(
        self,
        kernel_fn,
        reference_fn,
        shape: tuple,
        *,
        formal: bool = False,
        kernel_source: Optional[str] = None,
    ) -> tuple:
        """Verify kernel correctness using core/verification/kernel_correctness.
        
        Helper method for benchmarks to verify their kernels match a reference.
        Can be called in validate_result() or anywhere else.
        
        Args:
            kernel_fn: The kernel function to verify
            reference_fn: Reference implementation to compare against
            shape: Input tensor shape for testing
            formal: If True, use formal verification with proofs (slower but thorough)
            kernel_source: CUDA source code (required if formal=True)
            
        Returns:
            Tuple of (passed: bool, result: VerificationResult or FormalVerificationResult)
            
        Example:
            def validate_result(self) -> Optional[str]:
                passed, result = self._verify_kernel(
                    self.my_kernel, 
                    self.reference_impl,
                    shape=(1024, 1024),
                )
                if not passed:
                    return f"Kernel verification failed: {result}"
                return None
        """
        try:
            if formal:
                from core.verification.kernel_correctness import FormalKernelVerifier
                verifier = FormalKernelVerifier(device=str(self.device))
                result = verifier.verify(kernel_fn, reference_fn, kernel_source or "")
                return (result.all_proven, result)
            else:
                from core.verification.kernel_correctness import ManualKernelVerifier
                verifier = ManualKernelVerifier(device=str(self.device))
                result = verifier.verify(kernel_fn, reference_fn, shape)
                return (result.all_passed, result)
        except ImportError:
            # Verification tools not available
            return (True, None)

    def register_workload_metadata(
        self,
        *,
        requests_per_iteration: Optional[float] = None,
        tokens_per_iteration: Optional[float] = None,
        samples_per_iteration: Optional[float] = None,
        bytes_per_iteration: Optional[float] = None,
        custom_units_per_iteration: Optional[float] = None,
        custom_unit_name: Optional[str] = None,
        goodput: Optional[float] = None,
    ) -> None:
        """Register workload metadata for throughput calculations."""
        self._workload_metadata = WorkloadMetadata(
            requests_per_iteration=requests_per_iteration if requests_per_iteration is not None else 1.0,
            tokens_per_iteration=tokens_per_iteration,
            samples_per_iteration=samples_per_iteration,
            bytes_per_iteration=bytes_per_iteration,
            custom_units_per_iteration=custom_units_per_iteration,
            custom_unit_name=custom_unit_name,
            goodput=goodput,
        )
        # Mark explicit registration for compliance/audit tooling.
        self._workload_registered = True

    def get_workload_metadata(self) -> Optional[WorkloadMetadata]:
        """Return workload metadata if registered."""
        if self._workload_metadata is not None:
            return self._workload_metadata
        inferred = self._infer_workload_metadata()
        if inferred is not None:
            self._workload_metadata = inferred
        return self._workload_metadata

    def _infer_workload_metadata(self) -> Optional[WorkloadMetadata]:
        """Workload inference is disabled; benchmarks must register explicitly."""
        return None

    def finalize_iteration_metrics(self) -> Optional[Dict[str, List[float]]]:
        """Optional post-sync hook for per-iteration metrics.

        The harness calls this immediately after it has synchronized the device
        for a timed iteration. Benchmarks can use it to turn deferred CUDA
        events recorded in ``benchmark_fn()`` into numeric metrics without
        introducing host-side synchronization into the timed hot path.
        """
        return None

    def get_custom_metrics(self) -> Optional[Dict[str, float]]:
        """Benchmarks can override to expose custom metrics."""
        return None

    def get_story_metadata(self) -> Optional[Dict[str, Any]]:
        """Return non-numeric story/intent metadata for reports and audits."""
        candidate = getattr(self, "story_metadata", None)
        if not isinstance(candidate, dict) or not candidate:
            return None

        def _normalize(value: Any) -> Any:
            if value is None:
                return None
            if isinstance(value, (str, bool, int, float)):
                return value
            if isinstance(value, Path):
                return str(value)
            if isinstance(value, tuple):
                value = list(value)
            if isinstance(value, list):
                items = []
                for item in value:
                    normalized = _normalize(item)
                    if normalized is not None:
                        items.append(normalized)
                return items
            if isinstance(value, dict):
                normalized_dict: Dict[str, Any] = {}
                for key, item in value.items():
                    if not isinstance(key, str) or not key.strip():
                        continue
                    normalized = _normalize(item)
                    if normalized is not None:
                        normalized_dict[key] = normalized
                return normalized_dict
            return str(value)

        normalized_payload: Dict[str, Any] = {}
        for key, value in candidate.items():
            if not isinstance(key, str) or not key.strip():
                continue
            normalized = _normalize(value)
            if normalized is not None:
                normalized_payload[key] = normalized
        return normalized_payload or None

    def get_optimization_goal(self) -> str:
        """Return the primary optimization goal for this benchmark.
        
        Override this method to indicate what metric the optimization targets.
        The harness will use this to evaluate success appropriately.
        
        Returns:
            One of: "speed", "memory", "throughput", "latency", "power",
            or the repo-local "comparison" category.
            Default is "speed" (lower time = better)
            
        Examples:
            - "speed": Traditional speedup (baseline_time / optimized_time)
            - "memory": Memory reduction (baseline_memory / optimized_memory)
            - "throughput": Higher is better (optimized_throughput / baseline_throughput)
            - "latency": Lower is better (baseline_latency / optimized_latency)
            - "comparison": Supplementary comparison surface excluded from
              headline speed gating and canonical speed-target winner selection
        """
        return "speed"

    def get_min_speedup_for_success(self) -> Optional[float]:
        """Return an explicit minimum speedup contract for speed-goal benchmarks.

        Override this on benchmarks whose local success criteria differ from the
        harness-wide fallback threshold. Return ``None`` to use the shared
        default threshold in the benchmark runner.
        """
        return None
    
    def _record_start(self) -> float:
        """Return a high-resolution timestamp for chunk-level timing."""
        return time.perf_counter()

    def _record_stop(self, start: float) -> float:
        """Return elapsed time in milliseconds since ``start``."""
        return (time.perf_counter() - start) * 1000.0
    
    def _scale_workload_by_memory(self, base_size: int) -> int:
        """Scale workload size based on available GPU memory.
        
        Args:
            base_size: Base workload size for large GPUs (>=16GB)
            
        Returns:
            Scaled workload size based on GPU memory:
            - >=16GB: base_size (100%)
            - >=8GB: base_size * 0.5 (50%)
            - >=4GB: base_size * 0.25 (25%)
            - <4GB: base_size * 0.1 (10%)
        """
        if not torch.cuda.is_available():
            return base_size
        
        total_memory_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if total_memory_gb >= 16:
            return base_size
        elif total_memory_gb >= 8:
            return int(base_size * 0.5)
        elif total_memory_gb >= 4:
            return int(base_size * 0.25)
        else:
            return int(base_size * 0.1)

    def to_device(
        self,
        tensor: torch.Tensor,
        *,
        non_blocking: Optional[bool] = None,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        """
        Copy ``tensor`` to ``device`` while defaulting to non_blocking=True when the
        source resides in pinned host memory. Benchmarks can override ``device`` or
        ``non_blocking`` for synchronous copies.
        """

        target = device if device is not None else getattr(self, "device", None)
        if target is None:
            target = self._resolve_device()
        if target.type == "cuda" and hasattr(tensor, "is_pinned") and not tensor.is_cuda:
            blocking = tensor.is_pinned() if non_blocking is None else non_blocking
            return tensor.to(target, non_blocking=bool(blocking))
        return tensor.to(target)
    
    @contextmanager
    def _nvtx_range(self, name: str):
        """Context manager for NVTX ranges with automatic enable/disable.
        
        Automatically checks if NVTX is enabled via get_config().
        
        Args:
            name: Name for the NVTX range
            
        Usage:
            with self._nvtx_range("my_operation"):
                # code to profile
                pass
        """
        from core.profiling.nvtx_helper import nvtx_range, get_nvtx_enabled
        
        # Prefer the harness-merged config if present to honor CLI flags.
        # Cache by config object so repeated hot-path NVTX ranges avoid
        # re-reading profiling flags while still honoring a new harness config.
        config = getattr(self, "_config", None) or self.get_config()
        if config is None:
            self._nvtx_config_cache = None
            self._nvtx_enabled_cache = False
        elif config is not self._nvtx_config_cache:
            self._nvtx_config_cache = config
            self._nvtx_enabled_cache = get_nvtx_enabled(config)

        with nvtx_range(name, enable=self._nvtx_enabled_cache):
            yield
    
    def _synchronize(self) -> None:
        """Synchronize CUDA device if available.
        
        Convenience method for benchmarks to ensure operations complete.
        """
        if torch.cuda.is_available() and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)


def _maybe_write_subprocess_stderr(stderr: str, benchmark_name: str, config: BenchmarkConfig) -> None:
    _maybe_write_subprocess_stream(stderr, benchmark_name, config, stream="stderr")


def _maybe_write_subprocess_stream(
    content: str, benchmark_name: str, config: BenchmarkConfig, *, stream: str
) -> None:
    """Retain raw worker diagnostics before JSON parsing discards log prefixes."""
    if stream not in {"stdout", "stderr"}:
        raise ValueError(f"Unsupported subprocess stream: {stream}")
    if not content:
        return
    env_flag = os.environ.get(f"AISP_CAPTURE_SUBPROCESS_{stream.upper()}")
    if env_flag is not None:
        if str(env_flag).strip().lower() not in {"1", "true", "yes", "y", "on"}:
            return
    output_dir = getattr(config, "subprocess_stderr_dir", None) or getattr(config, "profiling_output_dir", None)
    if not output_dir:
        return
    try:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        slug = re.sub(r"[^a-zA-Z0-9_.-]+", "_", benchmark_name).strip("_")
        path = Path(output_dir) / f"{slug}_subprocess.{stream}.log"
        path.write_text(content)
    except Exception as exc:
        if LOGGER_AVAILABLE:
            logger.warning("Failed to persist subprocess %s for %s: %s", stream, benchmark_name, exc)


class BenchmarkHarness:
    """Production-grade benchmarking harness with profiling support."""
    
    def __init__(
        self,
        mode: BenchmarkMode = BenchmarkMode.CUSTOM,
        config: Optional[BenchmarkConfig] = None,
        environment_probe: Optional[EnvironmentProbe] = None,
    ):
        self.mode = mode
        self.config = config or BenchmarkConfig()
        self.config._sync_execution_mode()
        self.config._sync_launch_via()
        self.device = self.config.device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self._seed_info: Optional[Dict[str, Any]] = None
        self._runtime_initialized = False
        self._thread_executor: Optional[ThreadPoolExecutor] = None
        self._environment_probe = environment_probe or EnvironmentProbe()

    def _ensure_runtime_initialized(self) -> None:
        """Perform CUDA-touching runtime setup only in the executing process."""
        if self._runtime_initialized:
            return
        self._seed_info = self._setup_reproducibility()
        self._runtime_initialized = True
    
    def _setup_reproducibility(self) -> Dict[str, Any]:
        """Setup for reproducible benchmarks.
        
        Returns:
            Dictionary with seed values that were set (for manifest capture).
        """
        seed_info: Dict[str, Any] = {
            "random_seed": None,
            "numpy_seed": None,
            "torch_seed": None,
            "cuda_seed": None,
            "deterministic_mode": self.config.deterministic,
        }
        
        if self.config.seed is not None:
            seed = self.config.seed
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            seed_info["random_seed"] = seed
            seed_info["numpy_seed"] = seed
            
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            
            if LOGGER_AVAILABLE:
                logger.info(f"Seeds set to {seed} (random, numpy, torch, cuda)")
        
        # Always capture current seeds for mutation detection, even if we did not explicitly seed.
        try:
            seed_info["torch_seed"] = int(torch.initial_seed())
        except Exception as exc:
            raise RuntimeError("Failed to read torch.initial_seed() for seed tracking") from exc

        if torch.cuda.is_available():
            try:
                seed_info["cuda_seed"] = int(torch.cuda.initial_seed())
            except Exception as exc:
                raise RuntimeError("Failed to read torch.cuda.initial_seed() for seed tracking") from exc

        return seed_info

    @contextmanager
    def _nvtx_range(self, name: str):
        """Context manager for NVTX ranges with automatic enable/disable.
        
        Args:
            name: Name for the NVTX range
        """
        from core.profiling.nvtx_helper import nvtx_range, get_nvtx_enabled
        
        config = self.config
        enable_nvtx = get_nvtx_enabled(config) if config else False
        
        with nvtx_range(name, enable=enable_nvtx):
            yield

    def _world_size_hint(self, config: BenchmarkConfig) -> Optional[int]:
        """Best-effort world size estimation from config."""
        nproc = getattr(config, "nproc_per_node", None)
        if getattr(config, "launch_via", LaunchVia.PYTHON) == LaunchVia.TORCHRUN:
            nproc = resolve_torchrun_nproc_per_node(nproc)
        nnodes = getattr(config, "nnodes", None)
        world_size: Optional[int] = None
        try:
            if nproc is not None:
                world_size = int(nproc)
        except Exception:
            world_size = None
        if nnodes is not None:
            try:
                nodes_int = int(str(nnodes).split(":")[0])
                world_size = (world_size or 1) * nodes_int
            except ValueError:
                pass  # nnodes not a valid integer
        if world_size is None:
            if getattr(config, "launch_via", LaunchVia.PYTHON) == LaunchVia.PYTHON:
                if getattr(config, "multi_gpu_required", False) and torch.cuda.is_available():
                    world_size = torch.cuda.device_count()
                else:
                    world_size = 1
            elif torch.cuda.is_available():
                world_size = torch.cuda.device_count()
        return world_size

    def _visible_gpu_count(self) -> int:
        """Return number of visible GPUs based on CUDA_VISIBLE_DEVICES or CUDA runtime."""
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if visible is not None:
            tokens = [tok.strip() for tok in visible.split(",") if tok.strip()]
            return len(tokens)
        if torch.cuda.is_available():
            return torch.cuda.device_count()
        return 0

    def _select_single_gpu_visible(self) -> str:
        """Choose a single GPU ID from CUDA_VISIBLE_DEVICES or default to '0'."""
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if visible:
            tokens = [tok.strip() for tok in visible.split(",") if tok.strip()]
            if tokens:
                return tokens[0]
        return "0"

    @staticmethod
    def _python_worker_cuda_ordinals(
        benchmark: BaseBenchmark | None,
        config: BenchmarkConfig,
        env: Mapping[str, str],
        worker_device: torch.device,
    ) -> list[int]:
        """Return every child ordinal a Python-launched benchmark may use."""
        device_ordinal = worker_device.index if worker_device.index is not None else 0
        if getattr(config, "single_gpu", False):
            return [device_ordinal]
        required_world_size = getattr(config, "required_world_size", None)
        if required_world_size is None:
            required_world_size = getattr(benchmark, "required_world_size", None)
        minimum_visible_gpus = getattr(config, "minimum_visible_gpus", None)
        multi_gpu_declared = bool(
            getattr(config, "multi_gpu_required", False)
            or getattr(benchmark, "multi_gpu_required", False)
            or (required_world_size is not None and int(required_world_size) > 1)
            or (minimum_visible_gpus is not None and int(minimum_visible_gpus) > 1)
        )
        if not multi_gpu_declared:
            return [device_ordinal]

        child_mask = env.get("CUDA_VISIBLE_DEVICES")
        if child_mask is None:
            visible_count = int(torch.cuda.device_count())
        else:
            visible_count = len(
                [token for token in child_mask.split(",") if token.strip()]
            )
        if visible_count < 1:
            raise RuntimeError("A multi-GPU Python worker has no visible CUDA devices")
        # A minimum visibility requirement permits workloads that scale to all visible devices.
        count = int(required_world_size) if required_world_size is not None else visible_count
        if not device_ordinal < count <= visible_count:
            raise RuntimeError("The declared CUDA world size does not cover the worker's visible device selection")
        return list(range(count))

    @staticmethod
    def _validate_worker_cuda_processes(
        config: BenchmarkConfig,
        env: Mapping[str, str],
        child_ordinals: Sequence[int],
        *,
        probe: EnvironmentProbe | None = None,
    ) -> None:
        """Check the CUDA devices selected by the final worker environment."""
        from core.harness.validity_checks import validate_foreign_cuda_processes

        foreign_errors: list[str] = []
        for index in _worker_parent_cuda_ordinals(env, child_ordinals):
            validation = validate_foreign_cuda_processes(
                index,
                probe=probe,
                allow_foreign_gpu_processes=config.allow_foreign_gpu_processes,
            )
            foreign_errors.extend(validation.errors)
            for warning in validation.warnings:
                _emit_harness_warning(warning)
            if LOGGER_AVAILABLE and validation.details:
                logger.info("WORKER CUDA PROCESS CHECK cuda:%d: %s", index, validation.details)
        if foreign_errors:
            message = _format_environment_invalid_message(foreign_errors)
            if config.enforce_environment_validation:
                raise RuntimeError(message)
            _emit_harness_warning(message)

    def _validate_python_environment(
        self, benchmark: BaseBenchmark | None, config: BenchmarkConfig,
    ) -> EnvironmentValidationResult:
        """Validate the current Python process and its declared CUDA devices."""
        from core.harness.validity_checks import validate_environment

        additional_ordinals: list[int] = []
        on_cuda = self.device.type == "cuda"
        if on_cuda and torch.cuda.is_available():
            device = self.device
            if device.index is None:
                device = torch.device("cuda", torch.cuda.current_device())
            additional_ordinals = self._python_worker_cuda_ordinals(benchmark, config, os.environ, device)
        return validate_environment(
            device=self.device,
            probe=self._environment_probe,
            allow_virtualization=config.allow_virtualization,
            allow_foreign_gpu_processes=config.allow_foreign_gpu_processes,
            expected_device_uuid=config.expected_device_uuid if on_cuda else None,
            expected_compute_capability=config.expected_compute_capability if on_cuda else None,
            additional_cuda_process_ordinals=additional_ordinals,
        )

    def _resolve_world_size_requirement(
        self,
        benchmark: BaseBenchmark,
        config: BenchmarkConfig,
    ) -> Tuple[int, bool]:
        """Resolve required world size and whether it is exact."""
        required = getattr(config, "required_world_size", None)
        if required is None:
            required = getattr(benchmark, "required_world_size", None)
        if required is not None:
            required = int(required)
            if required <= 0:
                raise ValueError(f"required_world_size must be positive, got {required}")
            return required, True
        if getattr(config, "minimum_visible_gpus", None) is not None:
            return 1, False
        multi_gpu_required = bool(
            getattr(config, "multi_gpu_required", False) or getattr(benchmark, "multi_gpu_required", False)
        )
        if multi_gpu_required:
            return 2, False
        return 1, False

    def _enforce_world_size_requirement(self, benchmark: BaseBenchmark, config: BenchmarkConfig) -> None:
        """Fail fast if world size/visible GPUs do not match requirements."""
        if getattr(benchmark, "allow_cpu", False) and getattr(benchmark, "device", None) is not None:
            if getattr(benchmark, "device").type != "cuda":
                return
        required, exact = self._resolve_world_size_requirement(benchmark, config)
        minimum_visible_gpus = getattr(config, "minimum_visible_gpus", None)
        if minimum_visible_gpus is not None and (
            isinstance(minimum_visible_gpus, bool)
            or not isinstance(minimum_visible_gpus, int)
            or minimum_visible_gpus < 1
        ):
            raise ValueError("minimum_visible_gpus must be a positive integer")
        if getattr(config, "single_gpu", False) and required != 1:
            raise RuntimeError(
                f"single_gpu=True conflicts with required_world_size={required}. "
                "Unset --single-gpu or adjust required_world_size."
            )
        if getattr(config, "single_gpu", False) and minimum_visible_gpus is not None and minimum_visible_gpus > 1:
            raise RuntimeError(
                f"single_gpu=True conflicts with minimum_visible_gpus={minimum_visible_gpus}."
            )

        visible = self._visible_gpu_count()
        effective_visible = visible
        if getattr(config, "single_gpu", False) and getattr(config, "use_subprocess", False):
            effective_visible = 1
        if minimum_visible_gpus is not None:
            if effective_visible < minimum_visible_gpus:
                raise RuntimeError(
                    f"SKIPPED: Requires at least {minimum_visible_gpus} visible GPUs, found {effective_visible}."
                )
        elif effective_visible:
            if exact and effective_visible != required:
                raise RuntimeError(
                    f"World size mismatch: requires exactly {required} visible GPU(s), "
                    f"found {effective_visible}. Set CUDA_VISIBLE_DEVICES accordingly."
                )
            if not exact and effective_visible < required:
                raise RuntimeError(
                    f"World size mismatch: requires >= {required} visible GPU(s), "
                    f"found {effective_visible}. Set CUDA_VISIBLE_DEVICES accordingly."
                )
        world_size_hint = self._world_size_hint(config)
        if exact and world_size_hint and world_size_hint != required:
            raise RuntimeError(
                f"World size mismatch: requires exactly {required} rank(s), "
                f"configured world_size={world_size_hint}."
            )
        if not exact and world_size_hint and world_size_hint < required:
            raise RuntimeError(
                f"World size mismatch: requires >= {required} rank(s), "
                f"configured world_size={world_size_hint}."
            )

    def _annotate_launch_metadata(
        self,
        result: PydanticBenchmarkResult,
        config: BenchmarkConfig,
        *,
        world_size: Optional[int] = None,
        multi_gpu_required: Optional[bool] = None,
    ) -> None:
        """Attach launch metadata onto a BenchmarkResult in-place."""
        result.launch_via = getattr(config, "launch_via", None)
        resolved_world_size = world_size if world_size is not None else self._world_size_hint(config)
        result.world_size = resolved_world_size
        requires_multi = getattr(config, "multi_gpu_required", False) if multi_gpu_required is None else multi_gpu_required
        result.multi_gpu_required = bool(requires_multi)
        result.multi_gpu = bool(resolved_world_size and resolved_world_size > 1)

    @staticmethod
    def _apply_target_overrides(
        benchmark: BaseBenchmark,
        config: BenchmarkConfig,
        *,
        launcher_final: bool = True,
    ) -> None:
        """Apply this target's --target-extra-arg values to the benchmark.

        The benchmark's apply_target_overrides hook receives the values. An
        error raised by the hook propagates, so a rejected override fails the
        target instead of running the defaults.

        A torchrun launch passes the values to the launched script as
        arguments (see _benchmark_with_torchrun), so that benchmark needs no
        hook. Any other benchmark without a hook would ignore the values, so
        this raises ValueError. Pass launcher_final=False before the
        benchmark's own config is merged, because that config can still select
        torchrun, and call again once the launcher is final.
        """
        target_label = getattr(config, "target_label", None)
        if not target_label:
            return
        overrides_map = getattr(config, "target_extra_args", {}) or {}
        overrides = _lookup_target_extra_args(overrides_map, target_label)
        if not overrides:
            return
        argv = shlex.split(overrides) if isinstance(overrides, str) else list(overrides)
        if not argv:
            return
        override_signature = (target_label, tuple(argv))
        if getattr(benchmark, "_applied_target_override_signature", None) == override_signature:
            return
        hook = getattr(benchmark, "apply_target_overrides", None)
        if callable(hook):
            hook(argv)
            setattr(benchmark, "_applied_target_override_signature", override_signature)
            return
        launcher = getattr(config, "launch_via", None)
        if not launcher_final or str(getattr(launcher, "value", launcher)).lower() == LaunchVia.TORCHRUN.value:
            return
        raise ValueError(
            f"--target-extra-arg was given for {target_label}, but {type(benchmark).__name__} has no "
            "apply_target_overrides hook, so the arguments would be ignored"
        )
    
    def _create_timeout_result(
        self,
        *,
        stage: str,
        duration: float,
        limit: Optional[float],
        errors: List[str],
        benchmark_name: str,
        config: BenchmarkConfig,
        watchdog: Optional[Dict[str, Any]] = None,
    ) -> PydanticBenchmarkResult:
        """Helper to build a timeout result with consistent schema."""
        result = self._create_failure_result(
            errors=errors,
            benchmark_name=benchmark_name,
            config=config,
            watchdog=watchdog,
        )
        result.timeout_stage = stage
        result.timeout_duration_seconds = duration
        result.timeout_limit_seconds = float(limit) if limit is not None else None
        return result

    def _create_failure_result(
        self,
        *,
        errors: List[str],
        benchmark_name: str,
        config: BenchmarkConfig,
        watchdog: Optional[Dict[str, Any]] = None,
    ) -> PydanticBenchmarkResult:
        """Build a zero-sample failure without falsely labeling it a timeout."""
        timeout_timing = TimingStats(
            mean_ms=0.0,
            median_ms=0.0,
            std_ms=0.0,
            min_ms=0.0,
            max_ms=0.0,
            p50_ms=None,
            p90_ms=None,
            p95_ms=None,
            p99_ms=None,
            percentiles={},
            iterations=0,
            warmup_iterations=config.warmup,
            raw_times_ms=[],
            schemaVersion="1.0",
        )
        result = PydanticBenchmarkResult(
            timing=timeout_timing,
            errors=errors,
            timeout_stage=None,
            timeout_duration_seconds=None,
            timeout_limit_seconds=None,
            inference_timing=None,
            memory=None,
            artifacts=None,
            profiler_metrics=None,
            validation_status=None,
            validation_message=json.dumps(watchdog) if watchdog else None,
            benchmark_name=benchmark_name,
            device=str(self.device),
            mode=self.mode.value,
            seeds=copy.deepcopy(getattr(self, "_seed_info", None)),
            schemaVersion="1.0",
        )
        self._annotate_launch_metadata(result, config, world_size=self._world_size_hint(config))
        return result
    
    @staticmethod
    def _extract_tokens_per_s(lines: List[str]) -> Optional[float]:
        """Return the highest 'NUMBER tokens/s' rate reported in worker logs."""
        # The number may not continue a label or another number. Otherwise the
        # "0" in "rank0 tokens/s: 12.5 tokens/s" or the "32" in "3/32 tokens/s"
        # is read as the rate. The unit must end a word, so
        # "loss=12.7 tokens/step=4096" is not throughput.
        pattern = re.compile(
            r"(?<![\w.,/+-])"
            r"((?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?(?:e[+-]?[0-9]+)?)"
            r"\s*tok(?:en)?s?/s(?:ec(?:ond)?s?)?\b",
            re.IGNORECASE,
        )
        best: Optional[float] = None
        for line in lines:
            match = pattern.search(line)
            if not match:
                continue
            candidate = float(match.group(1).replace(",", ""))
            if not math.isfinite(candidate):
                raise RuntimeError(
                    f"Torchrun worker reported a non-finite token rate: {line!r}"
                )
            best = candidate if best is None else max(best, candidate)
        return best

    @staticmethod
    def _extract_rank0_time_per_iter_ms(lines: Sequence[str]) -> float:
        """Read one explicitly declared rank-0 worker iteration mean."""
        pattern = re.compile(r"^\s*rank0 time_per_iter_ms:\s*(\S+)\s*$")
        encoded_values = [
            match.group(1)
            for line in lines
            if (match := pattern.fullmatch(line)) is not None
        ]
        if len(encoded_values) != 1:
            raise RuntimeError(
                "Torchrun timing_source='rank0_time_per_iter_ms' requires exactly "
                "one 'rank0 time_per_iter_ms: VALUE' line on a clean exit; "
                f"found {len(encoded_values)}"
            )
        try:
            value = float(encoded_values[0])
        except ValueError as exc:
            raise RuntimeError(
                "Torchrun rank0 time_per_iter_ms must be numeric, got "
                f"{encoded_values[0]!r}"
            ) from exc
        if not math.isfinite(value) or value <= 0:
            raise RuntimeError(
                "Torchrun rank0 time_per_iter_ms must be finite and positive, got "
                f"{encoded_values[0]!r}"
            )
        return value

    def _benchmark_with_torchrun(self, benchmark: BaseBenchmark, config: BenchmarkConfig) -> PydanticBenchmarkResult:
        """Launch benchmark via torchrun for multi-GPU targets."""
        import inspect
        from core.harness.torchrun_runtime_provenance import (
            COORDINATOR_LOCKED_GPU_UUIDS_ENV,
            parse_coordinator_locked_gpu_uuids,
            parse_torchrun_runtime_provenance_stdout,
        )
        print("[harness] _benchmark_with_torchrun start", flush=True)

        def _filter_logs(lines: List[str], dedupe: bool = True) -> List[str]:
            filtered: List[str] = []
            seen: set = set()
            for line in lines:
                stripped = line.strip()
                if not stripped:
                    continue
                key = stripped.lower()
                if dedupe and key in seen:
                    continue
                seen.add(key)
                # Filter explicit worker labels, not prose such as "per rank".
                # Unlabelled summaries are emitted by rank 0 in training scripts.
                rank = re.search(
                    r"\b(?:local_rank|rank)[\s:=]*(\d+)\b|\br(\d+)\b", key
                )
                if spec.parse_rank0_only and rank is not None:
                    rank_number = next(group for group in rank.groups() if group is not None)
                    if int(rank_number) != 0 and "world_size" not in key:
                        continue
                filtered.append(stripped)
            return filtered

        errors: List[str] = []
        getter = getattr(benchmark, "get_torchrun_spec", None)
        if not callable(getter):
            raise TypeError("A torchrun benchmark must expose a callable get_torchrun_spec()")
        # Launch specs may prepare the parent's numerical reference. Seed that
        # construction before it consumes RNG, using the same seed sent to the
        # child worker below.
        if self._seed_info is None:
            self._ensure_runtime_initialized()
        # A declared spec may reject unsupported verification or an invalid
        # configuration. Preserve that failure before constructing any launcher.
        spec: Optional[TorchrunLaunchSpec] = getter(config)
        if spec is None:
            # BaseBenchmark's default getter explicitly returns None.
            benchmark_module = inspect.getmodule(benchmark) or inspect.getmodule(benchmark.__class__)
            module_path = Path(getattr(benchmark_module, "__file__", "")).resolve()
            spec = TorchrunLaunchSpec(script_path=module_path)
        result_callback = None
        if spec.result_callback is not None:
            if not isinstance(spec.result_callback, str) or not spec.result_callback:
                raise TypeError("TorchrunLaunchSpec.result_callback must be a non-empty method name")
            result_callback = getattr(benchmark, spec.result_callback, None)
            if not callable(result_callback):
                raise TypeError(
                    f"Torchrun result callback {spec.result_callback!r} must be callable on "
                    f"{benchmark.__class__.__name__}"
                )
        print(
            f"[harness] torchrun spec script={spec.script_path} module={spec.module_name} args={spec.script_args}",
            flush=True,
        )

        script_path = Path(spec.script_path).resolve() if spec and spec.script_path is not None else None
        module_name = spec.module_name if spec else None
        if bool(script_path) == bool(module_name):
            raise RuntimeError(
                "Torchrun launch requires exactly one of script_path or module_name."
            )
        if script_path is not None and not script_path.exists():
            raise RuntimeError("Torchrun launch requested but script_path does not exist.")

        world_size_hint = self._world_size_hint(config)
        multi_gpu_required = bool(spec.multi_gpu_required or getattr(config, "multi_gpu_required", False))
        if (
            multi_gpu_required and getattr(config, "minimum_visible_gpus", None) is None
            and world_size_hint is not None and world_size_hint < 2
        ):
            message = "Multi-GPU torchrun launch requires nproc_per_node >= 2."
            errors.append(message)
            raise RuntimeError(message)

        nproc_per_node = resolve_torchrun_nproc_per_node(getattr(config, "nproc_per_node", None))
        def _sockets_permitted() -> bool:
            """Return True if the runtime can create sockets (required by torchrun rendezvous)."""
            try:
                import socket

                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.close()
                return True
            except Exception:
                return False

        sockets_permitted = _sockets_permitted()

        # Torchrun rendezvous uses TCPStore even when nproc_per_node=1. Some sandboxed
        # environments disallow socket syscalls entirely; in that case, fall back to
        # launching the wrapper directly for single-process runs so we can still enforce
        # invariants like seed immutability.
        if not sockets_permitted:
            nnodes = int(getattr(config, "nnodes", None) or 1)
            if nnodes != 1:
                raise RuntimeError("Torchrun launch requires socket permissions (nnodes>1 requested).")
            if int(nproc_per_node) != 1:
                raise RuntimeError("Torchrun launch requires socket permissions (nproc_per_node>1 requested).")
            if getattr(config, "rdzv_backend", None) or getattr(config, "rdzv_endpoint", None):
                raise RuntimeError("Torchrun rendezvous flags require socket permissions in this environment.")
            print("[harness] sockets unavailable; launching torchrun wrapper directly (single process)", flush=True)
            torchrun_cmd = [sys.executable]
        else:
            # A PATH torchrun can belong to another Python/PyTorch environment.
            # Preserve the actual harness interpreter and dependency versions.
            torchrun_cmd = [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--nproc_per_node",
                str(nproc_per_node),
            ]
        if getattr(config, "nnodes", None):
            torchrun_cmd.extend(["--nnodes", str(config.nnodes)])
        if getattr(config, "rdzv_backend", None) or getattr(config, "nnodes", None):
            torchrun_cmd.extend(["--rdzv_backend", getattr(config, "rdzv_backend", None) or "c10d"])
        if getattr(config, "rdzv_endpoint", None):
            torchrun_cmd.extend(["--rdzv_endpoint", str(config.rdzv_endpoint)])

        def _config_args_from_map() -> List[str]:
            args: List[str] = []
            for key, flag in spec.config_arg_map.items():
                if not flag or not hasattr(config, key):
                    continue
                value = getattr(config, key)
                if value is None:
                    continue
                if isinstance(value, bool):
                    if value:
                        args.append(flag)
                else:
                    args.extend([flag, str(value)])
            return args

        extra_args: List[str] = []
        target_label = getattr(config, "target_label", None)
        if target_label:
            target_overrides = _lookup_target_extra_args(
                (getattr(config, "target_extra_args", {}) or {}),
                target_label,
            )
            if target_overrides:
                if isinstance(target_overrides, str):
                    extra_args.extend(shlex.split(target_overrides))
                else:
                    extra_args.extend(list(target_overrides))

        script_args = list(spec.script_args)
        script_args.extend(_config_args_from_map())
        script_args.extend(extra_args)

        expected_torch_seed = getattr(self, "_seed_info", {}).get("torch_seed")
        if expected_torch_seed is None:
            raise RuntimeError("Missing expected torch seed for torchrun enforcement")

        wrapper_args: List[str] = [
            "--aisp-expected-torch-seed",
            str(int(expected_torch_seed)),
            "--aisp-emit-runtime-provenance",
        ]
        if script_path is not None:
            wrapper_args[0:0] = ["--aisp-target-script", str(script_path)]
        else:
            wrapper_args[0:0] = ["--aisp-target-module", str(module_name)]
        if getattr(config, "deterministic", False):
            wrapper_args.append("--aisp-deterministic")

        if torch.cuda.is_available():
            expected_cuda_seed = getattr(self, "_seed_info", {}).get("cuda_seed")
            if expected_cuda_seed is None:
                raise RuntimeError("Missing expected CUDA seed for torchrun enforcement")
            wrapper_args.extend(["--aisp-expected-cuda-seed", str(int(expected_cuda_seed))])

        full_cmd = torchrun_cmd + ["-m", "core.harness.torchrun_wrapper"] + wrapper_args + script_args
        print(f"[harness] torchrun cmd: {' '.join(full_cmd)}", flush=True)

        repo_root = Path(__file__).resolve().parents[2]
        env = build_repo_python_env(repo_root, base_env=os.environ.copy())
        env.setdefault("AISP_BENCHMARK_OWNER_RUN_ID", os.environ.get("AISP_BENCHMARK_OWNER_RUN_ID", str(os.getpid())))
        env.setdefault("AISP_BENCHMARK_OWNER_PID", os.environ.get("AISP_BENCHMARK_OWNER_PID", str(os.getpid())))
        for key in getattr(config, "env_passthrough", []) or []:
            if key in os.environ:
                env[key] = os.environ[key]
        print(f"[harness] torchrun env passthrough: {getattr(config, 'env_passthrough', [])}", flush=True)
        env.update(spec.env)
        launch_owner_marker = mark_launch_environment(env)
        if getattr(config, "single_gpu", False):
            env["CUDA_VISIBLE_DEVICES"] = self._select_single_gpu_visible()
        if self.device.type == "cuda" and torch.cuda.is_available():
            selected_devices = max(nproc_per_node, config.minimum_visible_gpus or 0)
            self._validate_worker_cuda_processes(
                config, env, range(selected_devices), probe=self._environment_probe,
            )
        if getattr(config, "lock_gpu_clocks", False) and torch.cuda.is_available():
            env["AISP_LOCK_GPU_CLOCKS"] = "1"
            if getattr(config, "gpu_sm_clock_mhz", None) is not None:
                env["AISP_GPU_SM_CLOCK_MHZ"] = str(config.gpu_sm_clock_mhz)
            if getattr(config, "gpu_mem_clock_mhz", None) is not None:
                env["AISP_GPU_MEM_CLOCK_MHZ"] = str(config.gpu_mem_clock_mhz)
            env["AISP_RAMP_GPU_CLOCKS"] = "1"
        if not sockets_permitted:
            env.setdefault("RANK", "0")
            env.setdefault("LOCAL_RANK", "0")
            env.setdefault("WORLD_SIZE", "1")
            env.setdefault("LOCAL_WORLD_SIZE", "1")
            env.setdefault("GROUP_RANK", "0")
            env.setdefault("ROLE_RANK", "0")
            env.setdefault("ROLE_NAME", "default")
            env.setdefault("MASTER_ADDR", "127.0.0.1")
            env.setdefault("MASTER_PORT", "29500")

        stdout = ""
        stderr = ""
        worker_runtime_receipts = None
        elapsed = 0.0
        reported_time_per_iter_ms: Optional[float] = None
        timeout_limit = config.get_effective_timeout("measurement")
        if timeout_limit is None:
            raise ValueError(
                "Torchrun execution requires a finite timeout; set BenchmarkConfig.measurement_timeout_seconds."
            )
        if not isinstance(timeout_limit, (int, float)) or timeout_limit <= 0:
            raise ValueError(f"Invalid torchrun measurement timeout: {timeout_limit!r}")
        timeout_limit = float(timeout_limit)

        try:
            launch_wall_ns = time.time_ns()
            launch_monotonic_ns = time.monotonic_ns()
            if result_callback is not None:
                env["AISP_TORCHRUN_RESULT_LAUNCH_WALL_NS"] = str(launch_wall_ns)
                env["AISP_TORCHRUN_RESULT_LAUNCH_MONOTONIC_NS"] = str(launch_monotonic_ns)
            capture_name = f"torchrun_{spec.name or benchmark.__class__.__name__}"
            clock_scope = (
                _subprocess_clock_scope(
                    env,
                    range(nproc_per_node),
                    sm_clock_mhz=int(env["AISP_GPU_SM_CLOCK_MHZ"]) if env.get("AISP_GPU_SM_CLOCK_MHZ") else None,
                    mem_clock_mhz=int(env["AISP_GPU_MEM_CLOCK_MHZ"]) if env.get("AISP_GPU_MEM_CLOCK_MHZ") else None,
                )
                if env.get("AISP_LOCK_GPU_CLOCKS") == "1" and torch.cuda.is_available()
                else nullcontext()
            )
            # On interruption, collect both streams even if a rank still has an
            # inherited descriptor open. A file capture does not require pipe EOF.
            with (
                unwind_on_process_termination(),
                tempfile.TemporaryDirectory(prefix="aisp-torchrun-") as capture_dir,
                clock_scope,
            ):
                stdout_path = Path(capture_dir) / "stdout"
                stderr_path = Path(capture_dir) / "stderr"
                process = None
                try:
                    with (
                        stdout_path.open("wb") as stdout_sink,
                        stderr_path.open("wb") as stderr_sink,
                        defer_process_signals(),
                    ):
                        start = time.perf_counter()
                        process = subprocess.Popen(
                            full_cmd,
                            stdout=stdout_sink,
                            stderr=stderr_sink,
                            preexec_fn=_benchmark_child_preexec,
                            env=env,
                        )
                    process.wait(timeout=timeout_limit)
                except BaseException as exc:
                    if process is None:
                        raise
                    with defer_process_signals():
                        cleanup_errors = _terminate_torchrun(
                            process,
                            grace_seconds=2.0,
                            owner_marker=launch_owner_marker,
                        )
                    if isinstance(exc, subprocess.TimeoutExpired):
                        return self._create_timeout_result(
                            stage="measurement",
                            duration=time.perf_counter() - start,
                            limit=timeout_limit,
                            errors=["Torchrun launch exceeded timeout", *cleanup_errors, *errors],
                            benchmark_name=spec.name or getattr(benchmark, "name", None) or benchmark.__class__.__name__,
                            config=config,
                        )
                    for error in cleanup_errors:
                        add_exception_note(exc, error)
                        _emit_harness_warning(error)
                    raise
                else:
                    elapsed = time.perf_counter() - start
                    finish_monotonic_ns = time.monotonic_ns()
                    finish_wall_ns = time.time_ns()
                    with defer_process_signals():
                        errors.extend(reap_remaining_launch_processes(
                            launch_owner_marker,
                            owner_label="torchrun",
                        ))
                        _cleanup_process_group(process.pid)
                finally:
                    with defer_process_signals():
                        if process is not None:
                            stdout = stdout_path.read_text(encoding="utf-8", errors="replace")
                            stderr = stderr_path.read_text(encoding="utf-8", errors="replace")
                            _maybe_write_subprocess_stream(stdout, capture_name, config, stream="stdout")
                            _maybe_write_subprocess_stderr(stderr, capture_name, config)
            if process.returncode != 0:
                stderr_lines = [line.strip() for line in (stderr or "").splitlines() if line.strip()]
                skip_reason = extract_torchrun_skip_reason(
                    stdout or "", stderr or "", exit_code=process.returncode, used_elastic=sockets_permitted,
                )
                if skip_reason:
                    errors.append(f"SKIPPED: {skip_reason}")
                else:
                    errors.append(f"torchrun exited with code {process.returncode}")
                if stderr_lines and not skip_reason:
                    # Prefer showing the root-cause message (e.g., seed mutation) instead of only the
                    # torchrun elastic summary tail.
                    interesting = [
                        line
                        for line in stderr_lines
                        if "seed mutation detected" in line.lower()
                        or "cuda seed mutation detected" in line.lower()
                    ]
                    if interesting:
                        # Add the first few matching lines (deduped) for clarity.
                        seen: set[str] = set()
                        for line in interesting:
                            key = line.lower()
                            if key in seen:
                                continue
                            seen.add(key)
                            errors.append(line)
                            if len(seen) >= 3:
                                break

                    head = stderr_lines[:25]
                    if head:
                        errors.append("stderr_head: " + " | ".join(head))

                    tail = stderr_lines[-8:]
                    if tail:
                        errors.append("stderr_tail: " + " | ".join(tail))
            else:
                worker_runtime_receipts = parse_torchrun_runtime_provenance_stdout(
                    stdout,
                    expected_local_ranks=range(int(nproc_per_node)),
                    target=self.device.type,
                    require_clock_lock=self.device.type == "cuda" and env.get("AISP_LOCK_GPU_CLOCKS") == "1",
                    expected_clock_lock_uuids=parse_coordinator_locked_gpu_uuids(
                        env.get(COORDINATOR_LOCKED_GPU_UUIDS_ENV),
                        required=(
                            self.device.type == "cuda"
                            and env.get("AISP_LOCK_GPU_CLOCKS") == "1"
                        ),
                    ),
                )
                # Raw stdout was retained above; protocol records must not
                # contaminate human logs, throughput parsing or callbacks.
                stdout = worker_runtime_receipts.clean_stdout
                if spec.timing_source == "rank0_time_per_iter_ms":
                    reported_time_per_iter_ms = self._extract_rank0_time_per_iter_ms(
                        stdout.splitlines()
                    )
                if result_callback is not None:
                    result_callback(
                        spec=spec,
                        config=config,
                        launch_wall_ns=launch_wall_ns,
                        launch_monotonic_ns=launch_monotonic_ns,
                        finish_wall_ns=finish_wall_ns,
                        finish_monotonic_ns=finish_monotonic_ns,
                        returncode=int(process.returncode),
                        stdout=stdout,
                        stderr=stderr,
                    )
                    if (
                        config.capture_input_hashes
                        and getattr(benchmark, "capture_spec", None) is None
                        and not getattr(benchmark, "parameter_signature_only", False)
                    ):
                        benchmark._verification_input_hashes = hash_verification_inputs(
                            benchmark.get_verify_inputs()
                        )
        except FileNotFoundError as exc:
            if exc.filename == full_cmd[0]:
                raise RuntimeError(
                    f"Torchrun could not start because the selected Python interpreter is missing: {full_cmd[0]}"
                ) from exc
            raise

        stdout_lines = stdout.splitlines() if stdout else []
        filtered_lines = _filter_logs(stdout_lines, dedupe=spec.parse_rank0_only)
        tokens_per_s = self._extract_tokens_per_s(filtered_lines)

        iterations = getattr(config, "iterations", None) or 1
        process_wall_ms = elapsed * 1000.0
        reported_iteration_mean = reported_time_per_iter_ms is not None
        if reported_time_per_iter_ms is not None:
            times_ms = _ObservedTimings(
                [reported_time_per_iter_ms],
                sample_scope="rank0_iteration_mean",
                iterations_per_sample=int(spec.timing_iterations_per_sample),
            )
        else:
            # This parent observed one process interval, not each training step.
            times_ms = _ObservedTimings(
                [process_wall_ms],
                sample_scope="process_wall",
                iterations_per_sample=1,
            )
        result = self._compute_stats(times_ms, config)
        if worker_runtime_receipts is not None:
            result.runtime_provenance = worker_runtime_receipts.primary_snapshot.model_copy(deep=True)
            result.runtime_provenance_by_local_rank = {
                rank: snapshot.model_copy(deep=True)
                for rank, snapshot in worker_runtime_receipts.snapshots_by_local_rank.items()
            }
            result.execution_process_ids = dict(worker_runtime_receipts.execution_process_ids)
            result.torchrun_hardware = worker_runtime_receipts.measured_hardware()
            if COORDINATOR_LOCKED_GPU_UUIDS_ENV in env:
                result.runtime_env[COORDINATOR_LOCKED_GPU_UUIDS_ENV] = env[
                    COORDINATOR_LOCKED_GPU_UUIDS_ENV
                ]
        result.local_world_size = int(nproc_per_node)
        if reported_iteration_mean:
            # The worker emitted one aggregate mean. Do not invent percentiles
            # or a distribution from the iterations represented by that mean.
            result.timing.p50_ms = None
            result.timing.p90_ms = None
            result.timing.p95_ms = None
            result.timing.p99_ms = None
            result.timing.percentiles = {}
        result.custom_metrics["torchrun.process_wall_ms"] = process_wall_ms
        result.custom_metrics["torchrun.requested_iterations"] = float(iterations)
        result.custom_metrics["torchrun.amortized_ms_per_requested_iteration"] = (
            process_wall_ms / iterations
        )

        if tokens_per_s is not None:
            result.throughput = ThroughputStats(
                tokens_per_s=tokens_per_s,
                requests_per_s=None,
                samples_per_s=None,
                bytes_per_s=None,
                custom_unit_per_s=None,
                custom_unit_name=None,
                latency_ms=result.timing.mean_ms,
                goodput=None,
                schemaVersion="1.0",
            )
            result.custom_metrics["tokens_per_s"] = tokens_per_s

        if filtered_lines:
            tail = "\n".join(filtered_lines[-5:])
            result.validation_message = tail

        if errors:
            result.errors.extend(errors)

        self._annotate_launch_metadata(
            result,
            config,
            world_size=world_size_hint,
            multi_gpu_required=multi_gpu_required,
        )
        return result
    
    def _ensure_thread_executor(self) -> None:
        """Initialize thread executor for threaded execution mode."""
        if self._thread_executor is None:
            self._thread_executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="benchmark-thread",
            )
    
    def _reset_thread_executor(self) -> None:
        """Shutdown and reset thread executor."""
        if self._thread_executor is not None:
            self._thread_executor.shutdown(wait=False, cancel_futures=True)
            self._thread_executor = None
    
    @contextmanager
    def _memory_tracking(self, config: Optional[BenchmarkConfig] = None):
        """Context manager for memory tracking.
        
        Yields a MemoryStats pydantic model (or None if tracking disabled).
        
        Args:
            config: BenchmarkConfig to check for enable_memory_tracking. If None, uses self.config.
        
        Yields:
            MemoryStats pydantic model if tracking enabled, None otherwise.
        """
        # Use provided config or fall back to instance config
        check_config = config if config is not None else self.config
        
        if (
            not check_config.enable_memory_tracking
            or self.device.type != "cuda"
            or not torch.cuda.is_available()
        ):
            yield None
            return
        
        # Create MemoryStats model
        result = MemoryStats(peak_mb=None, allocated_mb=None, reserved_mb=None, schemaVersion="1.0")
        
        torch.cuda.reset_peak_memory_stats(self.device)
        torch.cuda.synchronize(self.device)
        yield result
        torch.cuda.synchronize(self.device)
        
        # Set memory values
        result.peak_mb = torch.cuda.max_memory_allocated(self.device) / (1024**2)
        result.allocated_mb = torch.cuda.memory_allocated(self.device) / (1024**2)
        
        # Try to get reserved memory if available
        try:
            result.reserved_mb = torch.cuda.memory_reserved(self.device) / (1024**2)
        except AttributeError:
            # memory_reserved may not be available in all PyTorch versions
            result.reserved_mb = None
    
    def benchmark(
        self,
        benchmark: Union[BaseBenchmark, Callable[[], Any]],
        name: Optional[str] = None,
        *,
        capture_input_hashes: bool = False,
    ) -> PydanticBenchmarkResult:
        """Run benchmark and return statistical results.
        
        Uses subprocess isolation (if enabled) or threading timeout to prevent hangs.
        Default timeout is 15 seconds.
        """
        from core.harness.profiler_guard import assert_no_active_profiler
        assert_no_active_profiler()
        callable_wrapped = False
        # Support callable benchmarks by wrapping in a minimal BaseBenchmark
        if not isinstance(benchmark, BaseBenchmark):
            fn = benchmark
            callable_wrapped = True
            
            class _CallableBenchmark(BaseBenchmark):  # type: ignore[misc]
                def __init__(self, wrapped_fn: Callable[[], Any], bench_name: Optional[str]):
                    # Callable benchmarks should not force CUDA; allow CPU for lightweight examples/docs.
                    self.allow_cpu = True
                    super().__init__()
                    self._fn = wrapped_fn
                    self.name = bench_name or "callable_benchmark"
                
                def setup(self) -> None:
                    # No-op setup by default for raw callables
                    pass
                
                def benchmark_fn(self) -> None:
                    self._fn()
            
            benchmark = _CallableBenchmark(fn, name)
        elif name and getattr(benchmark, "name", None) is None:
            # Preserve provided name if the benchmark did not set one
            benchmark.name = name

        # Verification snapshots belong to exactly one completed dispatch.
        for transport_attr in (
            "_thread_verify_output",
            "_subprocess_verify_output",
            "_subprocess_output_tolerance",
            "_subprocess_output_tolerances",
            "_subprocess_input_signature",
            "_subprocess_native_capture_receipt",
            "_verification_input_hashes",
            "_applied_config_receipt",
        ):
            vars(benchmark).pop(transport_attr, None)
        
        print("[harness] benchmark() start", flush=True)
        # Clone config to avoid mutating shared instance; deepcopy prevents
        # dataclasses.replace from re-running __post_init__ (which re-applies multipliers)
        config = copy.deepcopy(self.config)
        config.capture_input_hashes = config.capture_input_hashes or capture_input_hashes
        print(f"[harness] initial launch_via={config.launch_via} execution_mode={config.execution_mode}", flush=True)
        if callable_wrapped:
            # Callable benchmarks run in-process to avoid JSON parsing of custom stdout
            config.use_subprocess = False
            config.execution_mode = ExecutionMode.THREAD
        # Benchmarks sometimes derive get_config() from per-target CLI state (for example
        # forward vs fwd_bwd). Apply run-level target overrides before reading get_config().
        self._apply_target_overrides(benchmark, config, launcher_final=False)
        bench_config = benchmark.get_config()
        if bench_config is not None:
            # Benchmarks often return a persistent config instance. Work on a copy so
            # harness-only normalization cannot corrupt later profiler/verification
            # paths that call get_config() again on the same benchmark object.
            bench_config = copy.deepcopy(bench_config)
        if bench_config and _is_chapter_or_labs_benchmark(benchmark):
            bench_config.iterations = None  # type: ignore[assignment]
            bench_config.warmup = None  # type: ignore[assignment]
        if bench_config:
            # Override with benchmark-specific settings
            default_bench_config = BenchmarkConfig()
            locked_fields = set(getattr(config, "locked_fields", ()) or ())
            for key, value in bench_config.__dict__.items():
                # Nullable stage budgets can explicitly disable their gates after
                # BenchmarkConfig has supplied defaults for omitted values.
                nullable_stage_budgets = {
                    "setup_timeout_seconds",
                    "warmup_timeout_seconds",
                    "profiling_timeout_seconds",
                }
                if key.startswith("_") or (
                    value is None and key not in nullable_stage_budgets
                ):
                    continue

                # The lock set is run-level authority. A benchmark config must
                # neither replace it nor replace any field named by it.
                if key in {"locked_fields", "capture_input_hashes"} or key in locked_fields:
                    continue

                # Never allow benchmarks to re-enable subprocess mode when we're already
                # running inside an isolated subprocess (prevents recursive launches).
                if key in ("use_subprocess", "execution_mode") and self.config.use_subprocess is False:
                    continue

                # Merge target-specific extra args.
                if key == "target_extra_args":
                    if value:
                        config.target_extra_args = {
                            **(getattr(config, "target_extra_args", {}) or {}),
                            **value,
                        }
                    continue

                # Preserve caller-specified launcher when benchmark config only supplies the default.
                if key == "launch_via":
                    default_launch = _get_default_value("launch_via", None)

                    def _norm(val):
                        if val is None:
                            return None
                        if hasattr(val, "value"):
                            return str(getattr(val, "value")).lower()
                        return str(val).lower()

                    if (
                        _norm(config.launch_via) is not None
                        and _norm(default_launch) is not None
                        and _norm(config.launch_via) != _norm(default_launch)
                        and _norm(value) == _norm(default_launch)
                    ):
                        continue

                if key == "env_passthrough" and not value:
                    continue

                # Benchmarks only override harness settings when the harness is still at defaults.
                if hasattr(default_bench_config, key):
                    default_val = getattr(default_bench_config, key)
                    current_val = getattr(config, key, default_val)
                    if current_val != default_val:
                        # Caller already chose a non-default value; keep it.
                        continue
                setattr(config, key, value)
        config._sync_execution_mode()
        config._sync_launch_via()
        strict_profile = (
            str(getattr(config, "validity_profile", "strict")).strip().lower()
            == "strict"
        )
        if (
            strict_profile
            and not callable_wrapped
            and _is_chapter_or_labs_benchmark(benchmark)
            and config.launch_via == LaunchVia.PYTHON
            and config.execution_mode == ExecutionMode.THREAD
            and os.environ.get("AISP_ISOLATED_BENCHMARK_WORKER") != "1"
        ):
            config.set_execution_mode(ExecutionMode.SUBPROCESS)
            if LOGGER_AVAILABLE:
                logger.info(
                    "Strict chapter and lab benchmarks use subprocess isolation so "
                    "cancellation can stop owned native work."
                )
        print(f"[harness] execution_mode={config.execution_mode} launch_via={config.launch_via}", flush=True)
        # The merge can select torchrun, which passes the values to the launched
        # script. With the launcher final, fail a target whose values would be ignored.
        self._apply_target_overrides(benchmark, config)
        
        previous_config = getattr(benchmark, "_config", None)

        # Fail-fast compliance gate for perf path
        if not callable_wrapped and isinstance(benchmark, BaseBenchmark):
            from core.benchmark.quarantine import detect_skip_flags

            skip_flag = detect_skip_flags(benchmark)
            if skip_flag:
                reason = skip_flag.value if hasattr(skip_flag, "value") else str(skip_flag)
                raise RuntimeError(f"SKIPPED: Benchmark compliance failed: {reason}")

            required_methods = (
                "get_input_signature",
                "get_verify_output",
                "get_output_tolerance",
                "get_verify_inputs",
                "validate_result",
            )
            for method in required_methods:
                meth = getattr(benchmark, method, None)
                if meth is None or not callable(meth):
                    raise RuntimeError(f"SKIPPED: Benchmark missing required method '{method}'")
        
        # CRITICAL: Ensure percentiles is always a list (never None)
        # This handles cases where benchmark.get_config() returns a config with percentiles=None
        # or where the config was created before __post_init__ could fix it
        if config.percentiles is None or not isinstance(config.percentiles, list):
            config.percentiles = [25, 50, 75, 99]

        if isinstance(benchmark, BaseBenchmark):
            self._enforce_world_size_requirement(benchmark, config)

        subprocess_coordinator = config.execution_mode == ExecutionMode.SUBPROCESS

        # Make merged config visible to benchmarks, but prevent runtime mutation.
        # Benchmarks read this via get_config() / self._config.
        benchmark._config = ReadOnlyBenchmarkConfigView.from_config(config)  # type: ignore[attr-defined]

        # A benchmark-level override is a declaration made before execution and
        # must survive subprocess transport unchanged. Payload-only mixins are
        # populated after measurement, so they intentionally have no pre-dispatch
        # declaration to bind here.
        declared_output_tolerances: Optional[OutputToleranceMap] = None
        output_tolerances_impl = getattr(type(benchmark), "get_output_tolerances", None)
        if output_tolerances_impl not in (
            BaseBenchmark.get_output_tolerances,
            VerificationPayloadMixin.get_output_tolerances,
        ):
            declared_output_tolerances = get_output_tolerances(benchmark)

        # Environment validity gate (loud warning on virtualization).
        # Note: validate_environment() also runs inside the timed harness path; this early check ensures
        # the message is visible even when using subprocess isolation.
        from core.harness.validity_checks import validate_environment

        env_result = validate_environment(
            device=self.device,
            probe=self._environment_probe,
            allow_virtualization=bool(getattr(config, "allow_virtualization", False)),
            allow_foreign_gpu_processes=bool(getattr(config, "allow_foreign_gpu_processes", False)),
            expected_device_uuid=config.expected_device_uuid if self.device.type == "cuda" else None,
            expected_compute_capability=config.expected_compute_capability if self.device.type == "cuda" else None,
            check_foreign_gpu_processes=config.launch_via != LaunchVia.TORCHRUN,
        )
        if LOGGER_AVAILABLE:
            if env_result.details:
                try:
                    logger.info(
                        "ENVIRONMENT DETAILS: %s",
                        json.dumps(env_result.details, sort_keys=True),
                    )
                except Exception:
                    logger.info("ENVIRONMENT DETAILS: %s", env_result.details)
            for warning in env_result.warnings:
                logger.warning("ENVIRONMENT WARNING: %s", warning)
            for notice in env_result.notices:
                logger.info("ENVIRONMENT NOTICE: %s", notice)
        if env_result.errors:
            message = _format_environment_invalid_message(env_result.errors)
            enforce_env = bool(getattr(config, "enforce_environment_validation", True))
            defer_foreign_process_failure = (
                config.execution_mode == ExecutionMode.SUBPROCESS
                and config.launch_via != LaunchVia.TORCHRUN
                and _contains_only_foreign_gpu_process_errors(env_result.errors)
            )
            if enforce_env and not defer_foreign_process_failure:
                raise RuntimeError(message)
            if defer_foreign_process_failure and LOGGER_AVAILABLE:
                logger.warning(
                    "ENVIRONMENT PRECHECK DEFERRED: parent benchmark() observed only "
                    "foreign CUDA process errors before subprocess isolation; "
                    "strict validation will re-run inside the isolated subprocess. %s",
                    message,
                )
            elif defer_foreign_process_failure:
                warnings.warn(
                    "ENVIRONMENT PRECHECK DEFERRED: parent benchmark() observed only "
                    "foreign CUDA process errors before subprocess isolation; "
                    "strict validation will re-run inside the isolated subprocess. "
                    + message,
                    RuntimeWarning,
                )
            if LOGGER_AVAILABLE:
                logger.warning(message)
        
        gpu_mem_logger: Optional[GpuMemoryLogger] = None
        if not subprocess_coordinator:
            self._ensure_runtime_initialized()

        if (
            not subprocess_coordinator
            and should_enable_gpu_memory_logging(getattr(config, "enable_gpu_memory_logging", False))
        ):
            log_interval = resolve_gpu_log_interval(getattr(config, "gpu_memory_log_interval_seconds", 5.0))
            log_path = resolve_gpu_log_path(getattr(config, "gpu_memory_log_path", None))
            gpu_mem_logger = GpuMemoryLogger(self.device, interval=log_interval, log_path=log_path)
            if gpu_mem_logger.start():
                if LOGGER_AVAILABLE:
                    logger.info(
                        "GPU memory logging enabled: %s (interval=%.2fs)",
                        log_path,
                        log_interval,
                    )
            else:
                gpu_mem_logger = None

        try:
            if config.launch_via == LaunchVia.TORCHRUN:
                benchmark._applied_config_receipt = _benchmark_config_receipt(
                    config, source="launcher",
                )
                print("[harness] dispatch torchrun", flush=True)
                result = self._benchmark_with_torchrun(benchmark, config)
                if result.story_metadata is None:
                    result.story_metadata = self._resolve_story_metadata(benchmark)
                return result
            if config.execution_mode == ExecutionMode.SUBPROCESS:
                print("[harness] dispatch subprocess", flush=True)
                if declared_output_tolerances is not None:
                    return self._benchmark_with_subprocess(
                        benchmark,
                        config,
                        declared_output_tolerances=declared_output_tolerances,
                    )
                return self._benchmark_with_subprocess(benchmark, config)
            print("[harness] dispatch threading (direct)", flush=True)
            return self._run_threaded_with_backend_policy(benchmark, config)
        finally:
            benchmark._config = previous_config  # type: ignore[attr-defined]
            if gpu_mem_logger is not None:
                log_file = gpu_mem_logger.stop()
                if LOGGER_AVAILABLE:
                    logger.info("GPU memory log saved to %s", log_file)
    
    def benchmark_with_manifest(
        self, 
        benchmark: BaseBenchmark,
        run_id: Optional[str] = None,
        *,
        capture_input_hashes: bool = False,
    ) -> BenchmarkRun:
        """Run benchmark with manifest and return BenchmarkRun.
        
        This method creates a RunManifest at the start, runs the benchmark,
        and returns a BenchmarkRun containing both the manifest and result.
        
        Args:
            benchmark: BaseBenchmark instance to run
            run_id: Optional run identifier (defaults to timestamp)
            capture_input_hashes: Record Python input values for a measured comparison.
        
        Returns:
            BenchmarkRun with manifest and result
        """
        from datetime import datetime
        from core.benchmark.run_manifest import RunManifest
        from core.benchmark.run_manifest import SeedInfo

        subprocess_coordinator = self.config.execution_mode == ExecutionMode.SUBPROCESS
        if not subprocess_coordinator:
            self._ensure_runtime_initialized()

        # Create manifest at start
        start_time = datetime.now()

        def _serialize_manifest_value(value: Any) -> Any:
            if isinstance(value, dict):
                return {str(k): _serialize_manifest_value(v) for k, v in value.items()}
            if isinstance(value, (list, tuple, set)):
                return [_serialize_manifest_value(v) for v in value]
            if isinstance(value, Enum):
                return value.value
            if isinstance(value, Path):
                return str(value)
            if isinstance(value, torch.device):
                return str(value)
            if isinstance(value, (str, int, float, bool)) or value is None:
                return value
            raise TypeError(
                f"Unsupported BenchmarkConfig value type for manifest serialization: {type(value)}"
            )

        config_dict = {k: _serialize_manifest_value(v) for k, v in self.config.__dict__.items()}
        config_dict["capture_input_hashes"] = self.config.capture_input_hashes or capture_input_hashes
        config_dict["configured_config"] = _benchmark_config_receipt(
            self.config,
            source="configured",
        )
        manifest = RunManifest.create(
            config=config_dict, start_time=start_time, capture_execution_runtime=False,
        )

        def _append_manifest_warning(message: str) -> None:
            if message not in manifest.collection_warnings:
                manifest.collection_warnings.append(message)
            if LOGGER_AVAILABLE:
                logger.warning(message)

        def _seed_info_to_manifest(seed_info: Optional[Dict[str, Any]]) -> Optional[SeedInfo]:
            if not seed_info:
                return None
            return SeedInfo(
                random_seed=seed_info.get("random_seed"),
                numpy_seed=seed_info.get("numpy_seed"),
                torch_seed=seed_info.get("torch_seed"),
                cuda_seed=seed_info.get("cuda_seed"),
                deterministic_mode=bool(seed_info.get("deterministic_mode", False)),
                schemaVersion="1.0",
            )

        manifest_seed_info = _seed_info_to_manifest(self._seed_info)
        if manifest_seed_info is not None:
            manifest.seeds = SeedInfo(
                random_seed=manifest_seed_info.random_seed,
                numpy_seed=manifest_seed_info.numpy_seed,
                torch_seed=manifest_seed_info.torch_seed,
                cuda_seed=manifest_seed_info.cuda_seed,
                deterministic_mode=manifest_seed_info.deterministic_mode,
                schemaVersion="1.0",
            )
        
        # Run benchmark
        result = (
            self.benchmark(benchmark, capture_input_hashes=True)
            if capture_input_hashes else self.benchmark(benchmark)
        )

        execution_config_receipt = getattr(benchmark, "_applied_config_receipt", None)
        if isinstance(execution_config_receipt, dict) and manifest.config is not None:
            receipt_source = execution_config_receipt.get("receipt_source")
            if receipt_source == "worker":
                manifest.config["applied_config"] = copy.deepcopy(execution_config_receipt)
            elif receipt_source == "launcher":
                manifest.config["launcher_config"] = copy.deepcopy(execution_config_receipt)
            else:
                manifest.config["unattributed_config_receipt"] = copy.deepcopy(
                    execution_config_receipt
                )

        worker_evaluation = getattr(result, "evaluation", None)
        if worker_evaluation is not None:
            manifest.evaluation = worker_evaluation.model_copy(deep=True)

        # Qualification must use the execution process, never substitute the
        # coordinator's package inventory when a worker receipt is missing.
        worker_runtime = result.runtime_provenance
        manifest.runtime_provenance = (
            worker_runtime.model_copy(deep=True) if worker_runtime is not None else None
        )

        result_seed_info = _seed_info_to_manifest(getattr(result, "seeds", None))
        if result_seed_info is not None:
            manifest.seeds = result_seed_info

        # The harness locks application clocks during timing. The manifest created above
        # captures pre-lock state, so patch it with the telemetry captured while clocks
        # were locked to keep the run manifest honest (app_clock must match telemetry/logs).
        try:
            locked = getattr(result, "gpu_metrics", None)
            hw = getattr(manifest, "hardware", None)
            if isinstance(locked, dict) and hw is not None:
                def _maybe_int(v: Any) -> Optional[int]:
                    if v is None:
                        return None
                    try:
                        return int(float(v))
                    except (TypeError, ValueError):
                        return None

                def _maybe_float(v: Any) -> Optional[float]:
                    if v is None:
                        return None
                    try:
                        return float(v)
                    except (TypeError, ValueError):
                        return None

                hw.gpu_clock_mhz = _maybe_int(locked.get("graphics_clock_mhz")) or hw.gpu_clock_mhz
                hw.memory_clock_mhz = _maybe_int(locked.get("memory_clock_mhz")) or hw.memory_clock_mhz
                hw.gpu_app_clock_mhz = _maybe_int(locked.get("applications_clock_sm_mhz")) or hw.gpu_app_clock_mhz
                hw.memory_app_clock_mhz = (
                    _maybe_int(locked.get("applications_clock_memory_mhz")) or hw.memory_app_clock_mhz
                )
                hw.power_draw_w = _maybe_float(locked.get("power_draw_w")) or hw.power_draw_w
                hw.temperature_gpu_c = _maybe_float(locked.get("temperature_gpu_c")) or hw.temperature_gpu_c
                hw.temperature_memory_c = _maybe_float(locked.get("temperature_memory_c")) or hw.temperature_memory_c
                hw.fan_speed_pct = _maybe_float(locked.get("fan_speed_pct")) or hw.fan_speed_pct
                hw.utilization_gpu_pct = _maybe_float(locked.get("utilization_gpu_pct")) or hw.utilization_gpu_pct
                hw.utilization_memory_pct = (
                    _maybe_float(locked.get("utilization_memory_pct")) or hw.utilization_memory_pct
                )
        except Exception as exc:
            _append_manifest_warning(f"Failed to patch locked GPU telemetry into manifest: {exc}")

        try:
            runtime_env = getattr(result, "runtime_env", None) or {}
            env_info = getattr(manifest, "environment", None)
            if runtime_env and env_info is not None:
                for key, value in runtime_env.items():
                    env_info.relevant_env_vars[str(key)] = str(value)
        except Exception as exc:
            _append_manifest_warning(f"Failed to merge runtime environment overrides into manifest: {exc}")
        
        # Finalize manifest
        end_time = datetime.now()
        manifest.finalize(end_time=end_time)
        
        # Generate run_id if not provided
        if run_id is None:
            run_id = start_time.strftime("run_%Y%m%d_%H%M%S")
        
        # Create BenchmarkRun
        return BenchmarkRun(
            manifest=manifest,
            result=result,
            run_id=run_id,
            timestamp=start_time.isoformat(),
            schemaVersion="1.0",
        )
    
    def _validate_jitter_signature(self, benchmark: BaseBenchmark) -> None:
        """Fail fast if get_input_signature() cannot support jitter checks."""
        from core.benchmark.verification import coerce_input_signature, select_jitter_dimension

        try:
            sig_payload = benchmark.get_input_signature()
        except RuntimeError:
            # Payload-backed signatures may only be available post-run; defer validation.
            return

        signature = coerce_input_signature(sig_payload)

        # Allow skips only for sanctioned cases (multi-GPU or config-generation benchmarks).
        def _maybe_skip(reason: str) -> None:
            raise RuntimeError(f"SKIPPED: {reason}")

        # Multi-GPU benchmarks are skipped entirely when <2 GPUs.
        cfg = getattr(benchmark, "_config", None) or getattr(benchmark, "get_config", lambda: None)()
        multi_gpu_flag = False
        if cfg is not None and getattr(cfg, "multi_gpu_required", False):
            multi_gpu_flag = True
        if getattr(benchmark, "multi_gpu_required", False):
            multi_gpu_flag = True
        if multi_gpu_flag and torch.cuda.device_count() < 2:
            _maybe_skip("requires >=2 GPUs")

        # Config-generation / non-compute utilities may declare a verification_not_applicable_reason.
        not_applicable = getattr(benchmark, "verification_not_applicable_reason", None)
        if not_applicable:
            _maybe_skip(not_applicable)

        if select_jitter_dimension(signature) is None:
            raise RuntimeError(
                "Jitter check requires get_input_signature() to include at least one tensor shape with >=2 dims."
            )
    
    def verify(
        self,
        baseline: BaseBenchmark,
        optimized: BaseBenchmark,
        force_recache: bool = False,
    ) -> "VerifyResult":
        """Run verification on a baseline/optimized benchmark pair.
        
        This method verifies that baseline and optimized benchmarks:
        1. Match their logical input values and signatures
        2. Produce equivalent outputs (within tolerance)
        3. Pass anti-hacking checks (fresh-input, jitter)
        
        Verification generates a fresh baseline with a deterministic seed for each run.
        
        Args:
            baseline: The baseline benchmark instance
            optimized: The optimized benchmark instance  
            force_recache: Compatibility argument. Every run generates a fresh baseline.
            
        Returns:
            VerifyResult with verification outcome
            
        Example:
            harness = BenchmarkHarness()
            baseline = BaselineGemmBenchmark()
            optimized = OptimizedGemmBenchmark()
            
            result = harness.verify(baseline, optimized)
            if not result.passed:
                print(f"Verification failed: {result.reason}")
        """
        from core.benchmark.verify_runner import VerifyRunner, VerifyConfig
        if not any(getattr(benchmark, "comparison_unavailable_reason", None) for benchmark in (baseline, optimized)):
            self._validate_jitter_signature(baseline)
            self._validate_jitter_signature(optimized)

        runner = VerifyRunner()
        config = VerifyConfig(
            seed=42,
            force_recache=force_recache,
            verbose=LOGGER_AVAILABLE,
        )
        
        return runner.verify_pair(baseline, optimized, config)
    
    def gate_perf(
        self,
        benchmark_path: str,
    ) -> Tuple[bool, Optional[str]]:
        """Check if a benchmark is allowed to run performance measurement.
        
        Based on enforcement phase and quarantine status, determines
        whether perf measurement should proceed.
        
        Args:
            benchmark_path: Path to the benchmark file
            
        Returns:
            Tuple of (allowed, reason_if_blocked)
            
        Example:
            harness = BenchmarkHarness()
            allowed, reason = harness.gate_perf("ch01/baseline_gemm.py")
            if not allowed:
                print(f"Perf blocked: {reason}")
        """
        from core.benchmark.verify_runner import VerifyRunner
        
        runner = VerifyRunner()
        return runner.gate_perf(benchmark_path)
    
    @unwind_on_process_termination()
    def _benchmark_with_subprocess(
        self,
        benchmark: BaseBenchmark,
        config: BenchmarkConfig,
        *,
        declared_output_tolerances: Optional[OutputToleranceMap] = None,
    ) -> PydanticBenchmarkResult:
        """Run benchmark in subprocess for reliable timeout cancellation."""
        import json
        import inspect
        import torch
        from core.benchmark.run_manifest import RuntimeProvenance
        from core.harness.torchrun_runtime_provenance import (
            COORDINATOR_LOCKED_GPU_UUIDS_ENV,
        )
        
        errors: List[str] = []
        memory_peak_mb: Optional[float] = None
        memory_allocated_mb: Optional[float] = None
        profiling_outputs: Dict[str, str] = {}
        nsys_metrics: Dict[str, float] = {}
        ncu_metrics: Dict[str, float] = {}
        proton_metrics: Dict[str, float] = {}
        times_ms: List[float] = []
        child_timing: Optional[TimingStats] = None
        child_throughput_reported = False
        child_throughput: Optional[ThroughputStats] = None
        inference_timing_data: Optional[Dict[str, List[float]]] = None
        seed_metadata = copy.deepcopy(getattr(self, "_seed_info", None))
        child_custom_metrics: Optional[Dict[str, float]] = None
        child_story_metadata: Optional[Dict[str, Any]] = None
        child_runtime_env: Optional[Dict[str, str]] = None
        child_gpu_metrics: Optional[Dict[str, Optional[float | str]]] = None
        child_evaluation: Optional[EvaluationProvenance] = None
        child_runtime_provenance: Optional[RuntimeProvenance] = None
        child_exit_cleanup: Optional[WorkerExitCleanup] = None
        child_device: Optional[str] = None
        child_timeout_stage: Optional[str] = None
        child_timeout_duration: Optional[float] = None
        child_timeout_limit: Optional[float] = None
        execution_process_ids: Dict[int, int] = {}
        stage_watchdog: Dict[str, Dict[str, Any]] = {
            "setup": {"status": "pending"},
            "warmup": {"status": "pending"},
            "profiling": {"status": "pending"},
            "measurement": {"status": "pending"},
            "runtime_provenance": {"status": "pending"},
            "finalization": {"status": "pending"},
            "serialization": {"status": "pending"},
            "client_exit": {"status": "pending"},
        }
        
        # Get benchmark name and module info for error messages
        module_override = getattr(benchmark, "_module_file_override", None)
        class_override = getattr(benchmark, "_factory_name_override", None)
        benchmark_module = inspect.getmodule(benchmark)
        benchmark_class = class_override or benchmark.__class__.__name__
        benchmark_name = getattr(benchmark, '__name__', None) or getattr(benchmark, 'name', None) or benchmark_class
        
        if benchmark_module is None:
            benchmark_module = inspect.getmodule(benchmark.__class__)
        
        if benchmark_module is None and module_override is None:
            # Fallback to threading if we can't determine module
            return self._run_threaded_with_backend_policy(benchmark, config)
        
        module_file = module_override or getattr(benchmark_module, "__file__", None)
        if module_file is None:
            spec = getattr(benchmark_module, "__spec__", None)
            if spec is not None:
                module_file = getattr(spec, "origin", None)
        
        if module_file is None:
            # Fallback to threading if we can't determine module file
            return self._run_threaded_with_backend_policy(benchmark, config)
        
        module_path = Path(module_file).resolve()
        if not module_path.exists():
            # Fallback to threading if module file doesn't exist
            return self._run_threaded_with_backend_policy(benchmark, config)
        
        def _is_simple(value: Any) -> bool:
            """Return True for JSON-serializable scalar/collection values."""
            if isinstance(value, (str, int, float, bool)) or value is None:
                return True
            if isinstance(value, (list, tuple)):
                return all(_is_simple(v) for v in value)
            if isinstance(value, dict):
                return all(
                    isinstance(k, (str, int, float, bool)) and _is_simple(v)
                    for k, v in value.items()
                )
            return False

        # Prepare config dict (serialize all simple public fields).
        # This must mirror in-process config exactly so protections match across modes.
        config_dict: Dict[str, Any] = {}
        for key, value in config.__dict__.items():
            if str(key).startswith("_") or key == "device":
                continue
            if value is None and key not in {
                "setup_timeout_seconds",
                "warmup_timeout_seconds",
                "profiling_timeout_seconds",
            }:
                continue
            if key == "percentiles":
                if not isinstance(value, list):
                    value = [25, 50, 75, 99]
                config_dict[key] = value
                continue
            if key == "execution_mode":
                config_dict[key] = value.value if isinstance(value, ExecutionMode) else value
                continue
            if key == "launch_via":
                config_dict[key] = value.value if isinstance(value, LaunchVia) else value
                continue
            if _is_simple(value):
                config_dict[key] = value

        # CRITICAL: Ensure percentiles is always in config_dict
        if 'percentiles' not in config_dict:
            config_dict['percentiles'] = [25, 50, 75, 99]

        initial_state = {
            key: value
            for key, value in getattr(benchmark, "__dict__", {}).items()
            if not str(key).startswith("_") and _is_simple(value)
        }

        # Prepare input JSON
        input_data = {
            "benchmark_module_path": str(module_path),
            "benchmark_class_name": benchmark_class,
            "config_dict": config_dict,
            "mode": self.mode.value,
            "device": str(self.device) if self.device else None,
            "initial_state": initial_state or None,
        }
        target_overrides = _lookup_target_extra_args(
            getattr(config, "target_extra_args", {}) or {},
            getattr(config, "target_label", None),
        )
        target_override_argv = (
            shlex.split(target_overrides)
            if isinstance(target_overrides, str)
            else list(target_overrides or [])
        )
        if target_override_argv:
            input_data["target_override_argv"] = target_override_argv
        # Spawn subprocess using isolated runner
        # Use measurement_timeout_seconds (or fallback to timeout_seconds for backward compatibility).
        # Fail fast if no timeout is configured to avoid indefinite hangs.
        measurement_timeout = getattr(config, "measurement_timeout_seconds", None)
        if measurement_timeout is None:
            measurement_timeout = getattr(config, "timeout_seconds", None)
        if measurement_timeout is None:
            raise ValueError(
                "Subprocess execution requires a finite timeout; set BenchmarkConfig.measurement_timeout_seconds "
                "(or legacy timeout_seconds)."
            )
        if not isinstance(measurement_timeout, (int, float)) or measurement_timeout <= 0:
            raise ValueError(f"Invalid measurement timeout: {measurement_timeout!r}")
        measurement_timeout = float(measurement_timeout)
        try:
            fd, verify_output_path = tempfile.mkstemp(prefix="aisp_verify_output_", suffix=".pt")
            os.close(fd)
        except Exception as e:
            raise RuntimeError(f"Failed to allocate verify_output file for subprocess: {e}") from e
        input_data["verify_output_path"] = verify_output_path
        input_data["verify_output_max_bytes"] = _VERIFY_OUTPUT_MAX_BYTES
        process: Optional[subprocess.Popen[str]] = None
        child_pgid: Optional[int] = None
        launch_owner_marker = None
        progress_read_fd: Optional[int] = None
        progress_write_fd: Optional[int] = None
        child_streams = ExitStack()
        propagating_error: BaseException | None = None
        
        try:
            import signal
            stdout_file = child_streams.enter_context(tempfile.TemporaryFile())
            stderr_file = child_streams.enter_context(tempfile.TemporaryFile())
            benchmark_stdout_file = child_streams.enter_context(tempfile.TemporaryFile())
            benchmark_stdout_fd = benchmark_stdout_file.fileno()
            input_data["benchmark_stdout_fd"] = benchmark_stdout_fd
            progress_read_fd, progress_write_fd = os.pipe()
            child_streams.callback(os.close, progress_read_fd)
            input_data["progress_fd"] = progress_write_fd

            def read_worker_output() -> tuple[str, str]:
                stdout_file.seek(0)
                stderr_file.seek(0)
                benchmark_stdout_file.seek(0)
                stdout = stdout_file.read().decode("utf-8", errors="replace")
                benchmark_stdout = benchmark_stdout_file.read().decode("utf-8", errors="replace")
                raw_log = "\n".join(stream for stream in (benchmark_stdout, stdout) if stream)
                _maybe_write_subprocess_stream(raw_log, benchmark_name, config, stream="stdout")
                return stdout, stderr_file.read().decode("utf-8", errors="replace")

            runner_root = Path(__file__).resolve().parents[2]
            source_root = find_repo_root(module_path)
            if not (source_root / "core" / "common").is_dir():
                source_root = runner_root
            worker_cwd = source_root if source_root != runner_root else None
            inherited_env = os.environ.copy()
            fallback_paths: tuple[Path, ...] = ()
            if worker_cwd is not None:
                if (source_root / "core" / "harness" / "isolated_runner.py").is_file():
                    # A complete checkout supplies its own harness and chapter helpers.
                    inherited_paths = inherited_env.get("PYTHONPATH", "").split(os.pathsep)
                    inherited_env["PYTHONPATH"] = os.pathsep.join(
                        path for path in inherited_paths
                        if path and not (Path(path).resolve() / "core" / "common").is_dir()
                    )
                else:
                    fallback_paths = (runner_root,)
            env = build_repo_python_env(
                source_root, base_env=inherited_env, extra_pythonpath=fallback_paths,
            )
            owner_run_id = os.environ.get("AISP_BENCHMARK_OWNER_RUN_ID", str(os.getpid()))
            owner_pid = os.environ.get("AISP_BENCHMARK_OWNER_PID", str(os.getpid()))
            env.setdefault("AISP_BENCHMARK_OWNER_RUN_ID", owner_run_id)
            env.setdefault("AISP_BENCHMARK_OWNER_PID", owner_pid)
            launch_owner_marker = mark_launch_environment(env)
            if getattr(config, "single_gpu", False):
                env["CUDA_VISIBLE_DEVICES"] = self._select_single_gpu_visible()
                if self.device.type == "cuda":
                    input_data["device"] = "cuda:0"
            cuda_available = self.device.type == "cuda" and torch.cuda.is_available()
            lock_clocks = self.device.type == "cuda" and config.lock_gpu_clocks
            if cuda_available or lock_clocks:
                worker_device = torch.device(input_data["device"])
                worker_ordinals = self._python_worker_cuda_ordinals(
                    benchmark,
                    config,
                    env,
                    worker_device,
                )
                if cuda_available and len(worker_ordinals) > 1:
                    self._validate_worker_cuda_processes(
                        config, env, worker_ordinals, probe=self._environment_probe,
                    )
            else:
                worker_ordinals = []
            if lock_clocks:
                portable_mode = str(getattr(config, "validity_profile", "strict")).strip().lower() == "portable"
                locked = child_streams.enter_context(_subprocess_clock_scope(
                    env,
                    worker_ordinals,
                    sm_clock_mhz=getattr(config, "gpu_sm_clock_mhz", None),
                    mem_clock_mhz=getattr(config, "gpu_mem_clock_mhz", None),
                    portable=portable_mode,
                ))
                if not locked:
                    config_dict["lock_gpu_clocks"] = False
            launched_monotonic = time.monotonic()
            with defer_process_signals():
                process = subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "core.harness.isolated_runner",
                        "--aisp-owner-run-id",
                        owner_run_id,
                        "--aisp-owner-pid",
                        owner_pid,
                    ],
                    stdin=subprocess.PIPE,
                    stdout=stdout_file,
                    stderr=stderr_file,
                    text=True,
                    env=env,
                    cwd=worker_cwd,
                    preexec_fn=_benchmark_child_preexec,
                    pass_fds=(progress_write_fd, benchmark_stdout_fd),
                )
                child_pgid = process.pid  # _benchmark_child_preexec() starts a fresh session.
            os.close(progress_write_fd)
            progress_write_fd = None
            execution_process_ids = {0: process.pid}
            if LOGGER_AVAILABLE:
                logger.info(
                    "SUBPROCESS DISPATCH: coordinator_pid=%s worker_pid=%s owner_run_id=%s owner_pid=%s",
                    os.getpid(),
                    process.pid,
                    owner_run_id,
                    owner_pid,
                )
            
            # Send input JSON, then supervise the worker from phase transitions.
            input_json = json.dumps(input_data)
            subprocess_failed = False
            try:
                if process.stdin is None:
                    raise BrokenPipeError("Benchmark worker stdin is unavailable")
                process.stdin.write(input_json)
                process.stdin.close()
                process.stdin = None
                assert progress_read_fd is not None
                parent_timeout = _supervise_benchmark_subprocess(
                    process,
                    progress_read_fd,
                    config=config,
                    measurement_timeout=measurement_timeout,
                    watchdog=stage_watchdog,
                    launched_monotonic=launched_monotonic,
                )
            except BrokenPipeError as exc:
                subprocess_failed = True
                errors.append(f"Subprocess stdin closed early: {exc}")
                try:
                    if process.stdin:
                        process.stdin.close()
                except Exception as close_exc:
                    errors.append(f"Failed to close subprocess stdin after broken pipe: {close_exc}")
                errors.extend(
                    _terminate_isolated_worker(
                        process,
                        child_pgid,
                        grace_seconds=2.0,
                        owner_marker=launch_owner_marker,
                    )
                )
                parent_timeout = None
            else:
                if parent_timeout is not None:
                    errors.extend(
                        _terminate_isolated_worker(
                            process,
                            child_pgid,
                            grace_seconds=2.0,
                            owner_marker=launch_owner_marker,
                        )
                    )
                    stdout, stderr = read_worker_output()
                    _maybe_write_subprocess_stderr(stderr, benchmark_name, config)
                    budget_detail = (
                        f" using the {parent_timeout.budget_stage} budget"
                        if parent_timeout.budget_stage != parent_timeout.stage
                        else ""
                    )
                    timeout_error_msg = (
                        f"TIMEOUT: Benchmark {parent_timeout.stage} stage exceeded timeout of "
                        f"{parent_timeout.limit:g} seconds{budget_detail} "
                        f"(ran for {parent_timeout.duration:.2f}s)."
                    )
                    errors.append(timeout_error_msg)
                    return self._create_timeout_result(
                        stage=parent_timeout.stage,
                        duration=parent_timeout.duration,
                        limit=parent_timeout.limit,
                        errors=errors,
                        benchmark_name=benchmark_name,
                        config=config,
                        watchdog=stage_watchdog,
                    )

            with defer_process_signals():
                errors.extend(reap_remaining_launch_processes(
                    launch_owner_marker, owner_label="isolated benchmark worker",
                ))
                _cleanup_process_group(child_pgid)

            stdout, stderr = read_worker_output()
            if subprocess_failed or process.returncode != 0:
                error_msg = f"Subprocess exited with code {process.returncode}"
                errors.append(error_msg)
                if stderr:
                    stderr_preview = stderr[:500] if len(stderr) > 500 else stderr
                    stderr_excerpt = " | ".join(stderr_preview.splitlines())
                    errors.append(f"Subprocess stderr: {stderr_excerpt}")
                    if LOGGER_AVAILABLE:
                        logger.error(f"Benchmark '{benchmark_name}' subprocess failed with return code {process.returncode}")
                        logger.error(f"Stderr preview: {stderr_preview}")
                    _maybe_write_subprocess_stderr(stderr, benchmark_name, config)
                times_ms = cast(List[float], [])
            else:
                # Parse JSON result from isolated runner
                try:
                    # Strip any non-JSON prefix (e.g., compilation messages from CUDA extensions)
                    # that may be printed before the JSON output. Prefer the final JSON payload
                    # emitted by isolated_runner (starts with {"success": ...}) because other
                    # libraries may print Python dicts containing '{' on stdout.
                    json_start = stdout.rfind('{"success"')
                    if json_start < 0:
                        json_start = stdout.find('{')
                    if json_start > 0:
                        # There's content before JSON - store it for debugging but parse only JSON
                        prefix = stdout[:json_start].strip()
                        if prefix:
                            # Log the prefix for debugging but don't treat as error
                            if LOGGER_AVAILABLE:
                                logger.debug(f"Stripped non-JSON prefix from subprocess output: {prefix[:200]}")
                        stdout = stdout[json_start:]
                    
                    # Parse the first JSON object and ignore any trailing noise.
                    # Prefer a real JSON parser over brace counting to avoid false
                    # truncation when strings contain braces/escapes.
                    decoder = json.JSONDecoder()
                    result_dict, json_end = decoder.raw_decode(stdout)
                    suffix = stdout[json_end:].strip()
                    if suffix and LOGGER_AVAILABLE:
                        logger.debug(f"Stripped non-JSON suffix from subprocess output: {suffix[:200]}")
                    exit_cleanup = result_dict.get("worker_exit_cleanup")
                    if isinstance(exit_cleanup, dict):
                        child_exit_cleanup = WorkerExitCleanup.model_validate(exit_cleanup)
                        errors.extend(child_exit_cleanup.errors)
                        if LOGGER_AVAILABLE:
                            logger.info("ISOLATED WORKER EXIT CLEANUP: %s", exit_cleanup)
                    result_success = bool(result_dict.get("success"))
                    result_json_str = result_dict.get("result_json")
                    benchmark_result = (
                        PydanticBenchmarkResult.model_validate_json(result_json_str)
                        if result_json_str
                        else None
                    )
                    if benchmark_result is not None:
                        child_story_metadata = copy.deepcopy(benchmark_result.story_metadata)
                        child_timeout_stage = benchmark_result.timeout_stage
                        child_timeout_duration = benchmark_result.timeout_duration_seconds
                        child_timeout_limit = benchmark_result.timeout_limit_seconds
                        if child_timeout_stage and benchmark_result.validation_message:
                            try:
                                child_watchdog = json.loads(benchmark_result.validation_message)
                            except (json.JSONDecodeError, TypeError):
                                child_watchdog = None
                            if isinstance(child_watchdog, dict):
                                for stage, metadata in child_watchdog.items():
                                    if stage in stage_watchdog and isinstance(metadata, dict):
                                        stage_watchdog[stage] = copy.deepcopy(metadata)
                    if benchmark_result is not None and benchmark_result.evaluation is not None:
                        child_evaluation = benchmark_result.evaluation.model_copy(deep=True)
                    if benchmark_result is not None and benchmark_result.runtime_provenance is not None:
                        child_runtime_provenance = benchmark_result.runtime_provenance.model_copy(deep=True)
                        if child_runtime_provenance.process_id != process.pid:
                            raise ValueError("Runtime provenance PID does not match the launched benchmark worker")
                    if benchmark_result is not None:
                        child_device = benchmark_result.device
                        # Early setup failures can exit before there is a device to attest.
                        if (result_success or child_device is not None) and (
                            child_device is None or torch.device(child_device) != torch.device(input_data["device"])
                        ):
                            raise ValueError("Executed child device does not match the dispatched benchmark device")
                    if result_success and benchmark_result is not None:
                        # Deserialize Pydantic BenchmarkResult from JSON
                        child_gpu_metrics = getattr(benchmark_result, "gpu_metrics", None)
                        child_throughput_reported = (
                            "throughput" in benchmark_result.model_fields_set
                        )
                        if benchmark_result.throughput is not None:
                            child_throughput = benchmark_result.throughput.model_copy(deep=True)
                        
                        # Preserve the child's measured summary when raw samples
                        # are unavailable. Synthesized samples would invent tail
                        # percentiles and misrepresent the measurement history.
                        child_timing = benchmark_result.timing.model_copy(deep=True)
                        if benchmark_result.timing.raw_times_ms:
                            times_ms = _ObservedTimings(
                                benchmark_result.timing.raw_times_ms,
                                sample_scope=child_timing.sample_scope,
                                iterations_per_sample=child_timing.iterations_per_sample,
                            )
                        else:
                            self._validate_timing_summary(child_timing)
                        
                        # Extract memory data
                        if benchmark_result.memory:
                            memory_peak_mb = benchmark_result.memory.peak_mb
                            memory_allocated_mb = benchmark_result.memory.allocated_mb
                        
                        # Extract errors
                        errors.extend(benchmark_result.errors)
                        
                        # Extract seeds (propagate actual subprocess seed info)
                        if getattr(benchmark_result, "seeds", None) is not None:
                            seed_metadata = benchmark_result.seeds
                        
                        # Extract profiling artifacts
                        if benchmark_result.artifacts:
                            if benchmark_result.artifacts.nsys_rep:
                                profiling_outputs['nsys'] = benchmark_result.artifacts.nsys_rep
                            if benchmark_result.artifacts.ncu_rep:
                                profiling_outputs['ncu'] = benchmark_result.artifacts.ncu_rep
                            if benchmark_result.artifacts.torch_trace_json:
                                profiling_outputs['torch'] = benchmark_result.artifacts.torch_trace_json
                        
                        # Extract profiler metrics
                        if benchmark_result.profiler_metrics:
                            if benchmark_result.profiler_metrics.nsys:
                                nsys_metrics = benchmark_result.profiler_metrics.nsys.to_dict()
                            if benchmark_result.profiler_metrics.ncu:
                                ncu_metrics = benchmark_result.profiler_metrics.ncu.to_dict()
                            if benchmark_result.profiler_metrics.proton:
                                proton_metrics = benchmark_result.profiler_metrics.proton.to_dict()
                        child_custom_metrics = dict(benchmark_result.custom_metrics or {})
                        child_runtime_env = {
                            str(key): str(value)
                            for key, value in dict(benchmark_result.runtime_env or {}).items()
                        }

                        applied_config = result_dict.get("applied_config")
                        if isinstance(applied_config, dict) and applied_config.get("receipt_source") == "worker":
                            benchmark._applied_config_receipt = copy.deepcopy(applied_config)
                        
                        # Extract verify_output/tolerance/signature from subprocess and store on benchmark
                        verify_output_data = result_dict.get("verify_output")
                        if verify_output_data is not None:
                            try:
                                import torch

                                kind = verify_output_data.get("kind") or "tensor"
                                if kind == "tensor":
                                    benchmark._subprocess_verify_output = deserialize_verify_tensor(verify_output_data)
                                elif kind == "tensor_file":
                                    path = verify_output_data.get("path")
                                    if not path:
                                        raise ValueError("verify_output kind='tensor_file' missing path")
                                    loaded = torch.load(path, map_location="cpu")
                                    if not isinstance(loaded, torch.Tensor):
                                        raise TypeError(
                                            f"verify_output tensor_file expected torch.Tensor, got {type(loaded)}"
                                        )
                                    benchmark._subprocess_verify_output = loaded
                                elif kind == "dict":
                                    tensors_obj = verify_output_data.get("tensors")
                                    if not isinstance(tensors_obj, dict) or not tensors_obj:
                                        raise ValueError("verify_output kind='dict' missing tensors")
                                    benchmark._subprocess_verify_output = {
                                        name: deserialize_verify_tensor(tensor_dict)
                                        for name, tensor_dict in tensors_obj.items()
                                    }
                                elif kind == "dict_file":
                                    path = verify_output_data.get("path")
                                    if not path:
                                        raise ValueError("verify_output kind='dict_file' missing path")
                                    loaded = torch.load(path, map_location="cpu")
                                    if not isinstance(loaded, dict):
                                        raise TypeError(
                                            f"verify_output dict_file expected dict, got {type(loaded)}"
                                        )
                                    benchmark._subprocess_verify_output = loaded
                                else:
                                    raise ValueError(f"Unknown verify_output kind '{kind}'")
                            except Exception as e:
                                errors.append(f"Failed to reconstruct verify_output from subprocess: {e}")
                                raise

                        tol_data = result_dict.get("output_tolerance")
                        if tol_data is not None:
                            try:
                                rtol = float(tol_data.get("rtol"))
                                atol = float(tol_data.get("atol"))
                                benchmark._subprocess_output_tolerance = (rtol, atol)
                            except Exception as e:
                                errors.append(f"Failed to parse output_tolerance from subprocess: {e}")
                                raise

                        try:
                            has_output_tolerances, output_tolerances = (
                                _parse_subprocess_output_tolerances(
                                    result_dict,
                                    declared_output_tolerances=declared_output_tolerances,
                                )
                            )
                            if has_output_tolerances:
                                benchmark._subprocess_output_tolerances = output_tolerances
                        except Exception as e:
                            errors.append(
                                f"Failed to parse output_tolerances from subprocess: {e}"
                            )
                            raise

                        sig_data = result_dict.get("input_signature")
                        if sig_data is not None:
                            benchmark._subprocess_input_signature = sig_data
                        native_capture = result_dict.get("native_capture")
                        if native_capture is not None:
                            if not isinstance(native_capture, dict):
                                raise TypeError("Native capture receipt from worker must be a dictionary")
                            benchmark._subprocess_native_capture_receipt = native_capture
                        input_hashes = result_dict.get("input_hashes")
                        if input_hashes is not None:
                            if not isinstance(input_hashes, dict):
                                raise TypeError("Python input hashes from worker must be a dictionary")
                            benchmark._verification_input_hashes = input_hashes
                        if stderr:
                            _maybe_write_subprocess_stderr(stderr, benchmark_name, config)
                    else:
                        if benchmark_result is not None:
                            errors.extend(
                                benchmark_result.errors
                                or result_dict.get("errors", ["Subprocess execution failed"])
                            )
                        else:
                            errors.extend(result_dict.get("errors", ["Subprocess execution failed"]))
                        times_ms = cast(List[float], [])
                        child_timing = None
                        if stderr:
                            _maybe_write_subprocess_stderr(stderr, benchmark_name, config)
                except json.JSONDecodeError as e:
                    errors.append(f"Failed to parse subprocess output: {e}")
                    errors.append(f"Output: {stdout[:500]}")
                    times_ms = cast(List[float], [])
                    child_timing = None
                except Exception as e:
                    errors.append(f"Error processing subprocess result: {e}")
                    errors.append(f"Traceback: {traceback.format_exc()}")
                    times_ms = cast(List[float], [])
                    child_timing = None
        
        except (KeyboardInterrupt, SuiteDeadlineExceeded, SystemExit) as exc:
            propagating_error = exc
            with defer_process_signals():
                if process is not None:
                    cleanup_errors = _terminate_isolated_worker(
                        process,
                        child_pgid,
                        grace_seconds=2.0,
                        owner_marker=launch_owner_marker,
                    )
                    for cleanup_error in cleanup_errors:
                        add_exception_note(exc, cleanup_error)
                        _emit_harness_warning(cleanup_error)
                    try:
                        stdout, stderr = read_worker_output()
                        _maybe_write_subprocess_stderr(stderr, benchmark_name, config)
                    except (subprocess.SubprocessError, OSError, ValueError) as exc:
                        _emit_harness_warning(
                            f"Cancelled benchmark worker {process.pid} could not retain trailing output",
                            exc=exc,
                        )
            raise
        except Exception as e:
            if process is not None:
                with defer_process_signals():
                    if process.poll() is None:
                        errors.extend(
                            _terminate_isolated_worker(
                                process,
                                child_pgid,
                                grace_seconds=2.0,
                                owner_marker=launch_owner_marker,
                            )
                        )
                    try:
                        stdout, stderr = read_worker_output()
                        _maybe_write_subprocess_stderr(stderr, benchmark_name, config)
                    except (subprocess.SubprocessError, OSError, ValueError) as output_exc:
                        _emit_harness_warning(
                            f"Failed benchmark worker {process.pid} could not retain trailing output",
                            exc=output_exc,
                        )
            error_msg = f"Subprocess execution failed: {str(e)}"
            errors.append(error_msg)
            if LOGGER_AVAILABLE:
                logger.error(f"Benchmark '{benchmark_name}' failed during subprocess execution")
                logger.error(f"Error: {error_msg}")
            times_ms = cast(List[float], [])
            child_timing = None
        except BaseException as exc:
            propagating_error = exc
            with defer_process_signals():
                if process is not None:
                    cleanup_errors = _terminate_isolated_worker(
                        process,
                        child_pgid,
                        grace_seconds=2.0,
                        owner_marker=launch_owner_marker,
                    )
                    for cleanup_error in cleanup_errors:
                        add_exception_note(exc, cleanup_error)
                        _emit_harness_warning(cleanup_error)
                    try:
                        stdout, stderr = read_worker_output()
                        _maybe_write_subprocess_stderr(stderr, benchmark_name, config)
                    except (subprocess.SubprocessError, OSError, ValueError) as output_exc:
                        _emit_harness_warning(
                            f"Cancelled benchmark worker {process.pid} could not retain trailing output",
                            exc=output_exc,
                        )
            raise
        finally:
            if progress_write_fd is not None:
                try:
                    os.close(progress_write_fd)
                except OSError:
                    pass
            try:
                with defer_process_signals():
                    if propagating_error is None:
                        child_streams.close()
                    else:
                        child_streams.__exit__(
                            type(propagating_error),
                            propagating_error,
                            propagating_error.__traceback__,
                        )
            finally:
                try:
                    Path(verify_output_path).unlink(missing_ok=True)
                except OSError as exc:
                    _emit_harness_warning(
                        f"Failed to remove subprocess verify-output file {verify_output_path}",
                        exc=exc,
                    )
        
        if not times_ms and child_timing is None:
            # Build comprehensive error message with context
            config_summary = (
                f"iterations={config.iterations}, warmup={config.warmup}, "
                f"timeout={getattr(config, 'measurement_timeout_seconds', config.timeout_seconds)}s"
            )
            error_details = [
                f"Benchmark: {benchmark_name}",
                f"Config: {config_summary}",
                f"Errors: {', '.join(errors)}",
            ]
            # Include partial results if we have any
            if memory_peak_mb is not None:
                error_details.append(f"Partial memory stats: peak={memory_peak_mb:.2f}MB")
            if profiling_outputs:
                error_details.append(f"Profiling artifacts collected: {list(profiling_outputs.keys())}")

            skip_reason = extract_benchmark_skip_reason(errors)
            if skip_reason:
                skip_message = skip_reason if skip_reason.upper().startswith("SKIPPED") else f"SKIPPED: {skip_reason}"
                if LOGGER_AVAILABLE:
                    logger.warning("Benchmark '%s' skipped: %s", benchmark_name, skip_message)
                raise RuntimeError(skip_message)

            error_message = "\n".join(error_details)
            if LOGGER_AVAILABLE:
                logger.error("=" * 80)
                logger.error("BENCHMARK FAILED")
                logger.error("=" * 80)
                for detail in error_details:
                    logger.error(f"  {detail}")
                logger.error("=" * 80)

            # Return a structured failure result without relabeling a child timeout.
            if child_timeout_stage is not None:
                failure_stage = child_timeout_stage
                stage_watchdog.setdefault(failure_stage, {}).update(
                    status="timeout",
                    duration=child_timeout_duration or 0.0,
                )
            else:
                stage_watchdog["measurement"] = {"status": "error", "duration": 0.0}
                failure_stage = next(
                    (
                        stage
                        for stage, meta in stage_watchdog.items()
                        if meta.get("status") in ("error", "timeout")
                    ),
                    "measurement",
                )
            failure_meta = stage_watchdog.get(failure_stage, {})
            duration = child_timeout_duration or failure_meta.get("duration", 0.0) or 0.0
            limit_lookup = {
                "setup": config.get_effective_timeout("setup"),
                "warmup": config.get_effective_timeout("warmup"),
                "profiling": config.get_effective_timeout("profiling"),
                "measurement": getattr(config, 'measurement_timeout_seconds', config.timeout_seconds),
                "runtime_provenance": _RUNTIME_PROVENANCE_TIMEOUT_SECONDS,
            }
            limit = child_timeout_limit
            if limit is None:
                limit = limit_lookup.get(
                    failure_stage,
                    getattr(config, "measurement_timeout_seconds", config.timeout_seconds),
                )
            if child_timeout_stage is not None:
                result = self._create_timeout_result(
                    stage=failure_stage,
                    duration=duration,
                    limit=limit,
                    errors=errors,
                    benchmark_name=benchmark_name,
                    config=config,
                    watchdog=stage_watchdog,
                )
            else:
                result = self._create_failure_result(
                    errors=errors,
                    benchmark_name=benchmark_name,
                    config=config,
                    watchdog=stage_watchdog,
                )
            if child_evaluation is not None:
                result.evaluation = child_evaluation.model_copy(deep=True)
            if child_runtime_provenance is not None:
                result.runtime_provenance = child_runtime_provenance.model_copy(deep=True)
            if child_story_metadata is not None:
                result.story_metadata = copy.deepcopy(child_story_metadata)
            result.worker_exit_cleanup = child_exit_cleanup
            result.execution_process_ids = dict(execution_process_ids)
            result.local_world_size = 1
            result.device = child_device
            return result
        
        # Compute statistics only from actual samples. Summary-only children
        # retain exactly the statistics they supplied, including absent percentiles.
        if times_ms:
            result = self._compute_stats(times_ms, config)
            if child_timing is not None:
                result.timing.sample_scope = child_timing.sample_scope
                result.timing.iterations_per_sample = child_timing.iterations_per_sample
                result.timing.warmup_iterations = child_timing.warmup_iterations
        else:
            assert child_timing is not None
            result = self._result_from_timing(child_timing, config)
        if child_gpu_metrics is not None:
            result.gpu_metrics = child_gpu_metrics
        if child_evaluation is not None:
            result.evaluation = child_evaluation.model_copy(deep=True)
        if child_runtime_provenance is not None:
            result.runtime_provenance = child_runtime_provenance.model_copy(deep=True)
        result.worker_exit_cleanup = child_exit_cleanup
        result.execution_process_ids = dict(execution_process_ids)
        result.local_world_size = 1
        result.device = child_device
        if child_custom_metrics is not None:
            result.custom_metrics = child_custom_metrics
        else:
            custom_metrics = self._resolve_custom_metrics(benchmark)
            if custom_metrics:
                result.custom_metrics = custom_metrics
        if child_story_metadata is not None:
            result.story_metadata = copy.deepcopy(child_story_metadata)
        if child_runtime_env is not None:
            result.runtime_env = child_runtime_env
        if COORDINATOR_LOCKED_GPU_UUIDS_ENV in env:
            result.runtime_env[COORDINATOR_LOCKED_GPU_UUIDS_ENV] = env[
                COORDINATOR_LOCKED_GPU_UUIDS_ENV
            ]
        if child_throughput_reported:
            # Setup runs only in the worker, so the parent object may describe a
            # different workload than the one that produced the measured timing.
            # Preserve an explicit null. Only an absent legacy field may fall back.
            result.throughput = child_throughput
        else:
            self._attach_throughput_metrics(result, benchmark)
        
        # Add inference timing if available
        if inference_timing_data and inference_timing_data.get("ttft_times_ms") and inference_timing_data.get("tpot_times_ms"):
            inference_timing = self._capture_inference_timing(
                inference_timing_data["ttft_times_ms"],
                inference_timing_data["tpot_times_ms"],
                config
            )
            if inference_timing:
                result.inference_timing = inference_timing
        
        # Add memory stats
        if memory_peak_mb is not None or memory_allocated_mb is not None:
            result.memory = MemoryStats(
                peak_mb=memory_peak_mb,
                allocated_mb=memory_allocated_mb,
                reserved_mb=None,
                schemaVersion="1.0",
            )
        
        # Add errors
        result.errors = errors
        
        # Add profiling artifacts
        if profiling_outputs:
            result.artifacts = ProfilerArtifacts(
                nsys_rep=profiling_outputs.get('nsys_rep') or profiling_outputs.get('nsys'),
                ncu_rep=profiling_outputs.get('ncu_rep') or profiling_outputs.get('ncu'),
                torch_trace_json=profiling_outputs.get('torch') or profiling_outputs.get('pytorch_trace'),
                proton_report=profiling_outputs.get('proton_report') or profiling_outputs.get('proton'),
                schemaVersion="1.0",
            )
        
        # Add profiler metrics
        nsys_metrics_obj = None
        ncu_metrics_obj = None
        proton_metrics_obj = None
        
        if nsys_metrics:
            nsys_metrics_obj = NsysMetrics(
                total_gpu_time_ms=nsys_metrics.get('nsys_total_gpu_time_ms'),
                raw_metrics={k.replace('nsys_', ''): v for k, v in nsys_metrics.items() 
                            if not k.startswith('nsys_total_gpu_time_ms')},
                schemaVersion="1.0",
            )
        
        if ncu_metrics:
            ncu_metrics_obj = _ncu_metrics_from_flat(ncu_metrics)
        
        if proton_metrics:
            occ_field = proton_metrics.get('proton_occupancy_limited_kernels_list', proton_metrics.get('proton_occupancy_limited_kernels', ""))
            if isinstance(occ_field, list):
                occupancy = [str(item) for item in occ_field if item]
            else:
                occupancy = [item for item in occ_field.split(",") if item] if isinstance(occ_field, str) else []
            summary_stats: Dict[str, Any] = {}
            summary_from_report = proton_metrics.get('proton_summary_stats')
            if isinstance(summary_from_report, dict):
                summary_stats.update(summary_from_report)
            summary_stats.update({
                k.replace('proton_', ''): v for k, v in proton_metrics.items()
                if k.startswith('proton_') and k not in {'proton_kernel_count', 'proton_occupancy_limited_kernels', 'proton_top_kernels', 'proton_summary_stats', 'proton_kernel_summaries', 'proton_occupancy_limited_kernels_list'}
            })
            kernel_summaries = proton_metrics.get('proton_kernel_summaries')
            if not isinstance(kernel_summaries, list):
                kernel_summaries = []
            proton_metrics_obj = ProtonMetrics(
                kernel_count=proton_metrics.get('proton_kernel_count'),
                occupancy_limited_kernels=occupancy,
                summary_stats=summary_stats,
                kernel_summaries=kernel_summaries,
                schemaVersion="1.0",
            )
        
        if nsys_metrics_obj or ncu_metrics_obj or proton_metrics_obj:
            result.profiler_metrics = ProfilerMetrics(
                nsys=nsys_metrics_obj,
                ncu=ncu_metrics_obj,
                proton=proton_metrics_obj,
                torch=None,
                schemaVersion="1.0",
            )
        
        self._annotate_launch_metadata(result, config)
        return result
    
    def _run_threaded_with_backend_policy(
        self, benchmark: BaseBenchmark, config: BenchmarkConfig,
    ) -> PydanticBenchmarkResult:
        policy_name = normalize_backend_policy(getattr(config, "backend_policy", None))
        backend_state = apply_backend_policy(policy_name, bool(config.deterministic))
        try:
            if self._seed_info is not None:
                self._seed_info["deterministic_mode"] = bool(config.deterministic)
            if config.deterministic and LOGGER_AVAILABLE:
                logger.info(
                    "Deterministic algorithms enabled. Unsupported operations can fail "
                    "and some kernels can run more slowly."
                )
            return self._benchmark_with_threading(benchmark, config)
        finally:
            restore_backend_policy(backend_state)

    def _benchmark_with_threading(self, benchmark: BaseBenchmark, config: BenchmarkConfig) -> PydanticBenchmarkResult:
        """Run benchmark using threading (alternative to subprocess method)."""
        threading_receipt = _benchmark_config_receipt(config, source="worker")
        threading_receipt.update(execution_mode=ExecutionMode.THREAD.value, use_subprocess=False)
        benchmark._applied_config_receipt = threading_receipt
        self._ensure_runtime_initialized()
        import inspect
        from core.benchmark.run_manifest import RuntimeProvenance, capture_runtime_provenance
        
        errors = []
        memory_peak_mb = None
        memory_allocated_mb = None
        profiling_outputs = {}
        nsys_metrics = {}
        ncu_metrics = {}
        proton_metrics = {}
        times_ms = cast(List[float], [])
        inference_timing_data = None
        seed_metadata = copy.deepcopy(getattr(self, "_seed_info", None))
        locked_gpu_metrics: Optional[Dict[str, Optional[float | str]]] = None
        captured_custom_metrics: Optional[Dict[str, float]] = None
        measured_workload: Optional[WorkloadMetadata] = None
        evaluation_provenance: Optional[EvaluationProvenance] = None
        worker_runtime_provenance: Optional[RuntimeProvenance] = None
        
        # Get benchmark name for error messages (same as subprocess path)
        benchmark_class = benchmark.__class__.__name__
        benchmark_name = getattr(benchmark, '__name__', None) or getattr(benchmark, 'name', None) or benchmark_class

        # Environment validity gate for direct thread invocations (tests call this directly).
        env_result = self._validate_python_environment(benchmark, config)
        if LOGGER_AVAILABLE:
            for warning in env_result.warnings:
                logger.warning("ENVIRONMENT WARNING: %s", warning)
            for notice in env_result.notices:
                logger.info("ENVIRONMENT NOTICE: %s", notice)
        if env_result.errors:
            message = _format_environment_invalid_message(env_result.errors)
            enforce_env = bool(getattr(config, "enforce_environment_validation", True))
            if enforce_env:
                errors.append(message)
                timing = TimingStats(
                    mean_ms=0.0,
                    median_ms=0.0,
                    std_ms=0.0,
                    min_ms=0.0,
                    max_ms=0.0,
                    p50_ms=None,
                    p90_ms=None,
                    p95_ms=None,
                    p99_ms=None,
                    percentiles={},
                    iterations=0,
                    warmup_iterations=config.warmup,
                    raw_times_ms=[],
                    schemaVersion="1.0",
                )
                result = PydanticBenchmarkResult(
                    timing=timing,
                    errors=errors,
                    inference_timing=None,
                    memory=None,
                    artifacts=None,
                    profiler_metrics=None,
                    validation_status=None,
                    validation_message=None,
                    benchmark_name=benchmark_name,
                    device=str(self.device),
                    mode=self.mode.value,
                    timeout_stage=None,
                    timeout_duration_seconds=None,
                    timeout_limit_seconds=None,
                    seeds=copy.deepcopy(getattr(self, "_seed_info", None)),
                    schemaVersion="1.0",
                )
                self._annotate_launch_metadata(result, config)
                return result
            if LOGGER_AVAILABLE:
                logger.warning(message)
        
        # Use a lock to prevent teardown from running while benchmark is executing
        execution_lock = threading.Lock()
        execution_complete = threading.Event()
        provenance_start_time: List[float] = []
        teardown_called = threading.Event()  # Track if teardown has been called
        
        # Store timeout result if one occurs (needs to be accessible from outer scope)
        timeout_result_storage: List[Optional[PydanticBenchmarkResult]] = [None]
        stage_watchdog: Dict[str, Dict[str, Any]] = {
            'setup': {'status': 'pending', 'duration': 0.0},
            'warmup': {'status': 'pending', 'duration': 0.0},
            'measurement': {'status': 'pending', 'duration': 0.0},
            'profiling': {'status': 'pending', 'duration': 0.0},
            'runtime_provenance': {'status': 'pending', 'duration': 0.0},
            'finalization': {'status': 'pending', 'duration': 0.0},
            'serialization': {'status': 'pending', 'duration': 0.0},
            'client_exit': {'status': 'pending', 'duration': 0.0},
        }
        stage_start_times: Dict[str, float] = {}
        phase_events: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue()

        def publish_stage(event: Dict[str, Any]) -> None:
            phase_events.put(copy.deepcopy(event))
            callback = getattr(self, "_phase_transition_callback", None)
            if callback is not None:
                callback(copy.deepcopy(event))

        def start_stage(stage: str, *, pauses_owner: bool = True) -> None:
            started = time.monotonic()
            stage_start_times[stage] = started
            stage_watchdog[stage] = {'status': 'running'}
            publish_stage(
                {
                    "stage": stage,
                    "status": "running",
                    "started_monotonic": started,
                    "pauses_owner": pauses_owner,
                }
            )

        def finish_stage(stage: str, status: str = "completed") -> None:
            start = stage_start_times.get(stage)
            duration = time.monotonic() - start if start else 0.0
            stage_watchdog[stage] = {'status': status, 'duration': duration}
            publish_stage(
                {
                    "stage": stage,
                    "status": status,
                    "duration": duration,
                    "finished_monotonic": time.monotonic(),
                }
            )

        def mark_stage(stage: str, status: str) -> None:
            entry = stage_watchdog.get(stage, {})
            entry['status'] = status
            stage_watchdog[stage] = entry
            publish_stage(
                {
                    "stage": stage,
                    "status": status,
                    "duration": 0.0,
                    "finished_monotonic": time.monotonic(),
                }
            )

        def attach_evaluation(result: PydanticBenchmarkResult) -> PydanticBenchmarkResult:
            """Attach a stable worker receipt to every result path."""

            result.errors = list(errors)
            if worker_runtime_provenance is not None:
                result.runtime_provenance = worker_runtime_provenance.model_copy(deep=True)
            result.execution_process_ids = {0: os.getpid()}
            result.local_world_size = 1
            if evaluation_provenance is not None:
                receipt = evaluation_provenance.model_copy(deep=True)
                if receipt.finalized_at is None:
                    receipt = finalize_evaluation_provenance(receipt, None)
                result.evaluation = receipt
            return result
        
        def run_benchmark_internal():
            """Internal benchmark execution function."""
            nonlocal times_ms, memory_peak_mb, memory_allocated_mb, profiling_outputs, errors, nsys_metrics, ncu_metrics, timeout_result_storage, inference_timing_data, locked_gpu_metrics, captured_custom_metrics, evaluation_provenance
            nonlocal measured_workload
            nonlocal worker_runtime_provenance
            validity_profile = str(getattr(config, "validity_profile", "strict")).strip().lower()
            portable_mode = validity_profile == "portable"
            clock_lock_active = False
            device_identity_contract: Optional[DeviceIdentityContract] = None
            
            with execution_lock:  # Acquire lock during execution
                lock_stack = ExitStack()
                try:
                    if self.device.type == "cuda":
                        device_identity_contract = DeviceIdentityContract(
                            self.device,
                            build_device_identity_expectation(
                                getattr(config, "expected_device_uuid", None),
                                getattr(config, "expected_compute_capability", None),
                            ),
                        )
                        device_identity_contract.establish_configured_device()
                        device_identity_contract.check("after_device_establishment")

                    if getattr(config, "lock_gpu_clocks", False) and self.device.type == "cuda":
                        device_index = self.device.index if self.device.index is not None else 0
                        borrowed_clocks = os.environ.get("AISP_BORROW_GPU_CLOCKS") == "1"
                        try:
                            lock_stack.enter_context(
                                lock_gpu_clocks(
                                    device=device_index,
                                    sm_clock_mhz=getattr(config, "gpu_sm_clock_mhz", None),
                                    mem_clock_mhz=getattr(config, "gpu_mem_clock_mhz", None),
                                    borrow_only=borrowed_clocks,
                                )
                            )
                            clock_lock_active = True
                        except Exception:
                            if not portable_mode or borrowed_clocks:
                                raise
                            if LOGGER_AVAILABLE:
                                logger.warning(
                                    "Portable validity profile: clock lock unavailable; continuing without locked clocks.",
                                    exc_info=True,
                                )

                    def _init_cuda_for_worker_thread() -> None:
                        if not torch.cuda.is_available():
                            return
                        target_device = self.device if isinstance(self.device, torch.device) else None
                        if target_device is None or target_device.type != "cuda":
                            target_device = torch.device("cuda")
                        device_index = target_device.index if target_device.index is not None else 0
                        torch.cuda.init()
                        torch.cuda.set_device(device_index)
                        torch.cuda.synchronize(device_index)

                    # Ensure the CUDA primary context exists before any kernels run.
                    if torch.cuda.is_available():
                        torch.cuda.init()
                        try:
                            device_index = None
                            if isinstance(self.device, torch.device) and self.device.type == "cuda":
                                device_index = self.device.index
                            if device_index is None:
                                device_index = torch.cuda.current_device()
                            torch.cuda.set_device(device_index)
                            target_device = torch.device("cuda", device_index)
                            # Tiny ops to bind the primary context and initialize cuBLAS handles
                            torch.empty(1, device=target_device).add_(1)
                            torch.ones((1, 1), device=target_device).matmul(
                                torch.ones((1, 1), device=target_device)
                            )
                            torch.cuda.synchronize(device_index)
                        except Exception as exc:
                            # Best-effort context warm-up; continue even if it fails, but do not swallow silently.
                            if LOGGER_AVAILABLE:
                                logger.warning("CUDA context warm-up failed (continuing): %s", exc)

                    # Apply per-target CLI overrides (e.g., backend selection) before setup.
                    self._apply_target_overrides(benchmark, config)

                    # Clear torch.compile caches BEFORE setup/warmup so compilation
                    # overhead cannot leak into measured iterations.
                    if getattr(config, "clear_compile_cache", False):
                        from core.harness.validity_checks import clear_compile_cache as _clear_compile_cache

                        _clear_compile_cache()

                    # Setup - this may include CUDA extension compilation OR torch.compile()
                    # Setup can hang. In thread-mode we cannot safely preempt a hung setup() without risking
                    # teardown races, so executor-level measurement timeouts are the only hard stop; the
                    # setup_timeout_seconds gate is enforced post-hoc once setup returns.
                    import time
                    setup_start_time = time.time()
                    setup_timeout = config.get_effective_timeout('setup')
                    from core.harness.validity_checks import check_setup_precomputation
                    def _collect_outputs_for_hash():
                        outputs = {}
                        if hasattr(benchmark, "output"):
                            outputs["output"] = getattr(benchmark, "output")
                        return outputs

                    def _run_setup_with_detection():
                        nonlocal evaluation_provenance
                        start_stage('setup')
                        try:
                            if device_identity_contract is not None:
                                device_identity_contract.check("before_setup")
                            evaluation_contract = benchmark.get_evaluation_contract()
                            if evaluation_contract is not None:
                                evaluation_provenance = start_evaluation(evaluation_contract)
                                evaluation_provenance.raise_for_failures()
                            if getattr(config, "detect_setup_precomputation", True):
                                precompute_ok, precompute_err = check_setup_precomputation(
                                    _collect_outputs_for_hash,
                                    benchmark.setup,
                                )
                                if not precompute_ok:
                                    raise RuntimeError(precompute_err or "Setup pre-computation detected")
                            else:
                                benchmark.setup()
                            if device_identity_contract is not None:
                                device_identity_contract.check("after_setup")
                        except Exception:
                            finish_stage('setup', status='error')
                            raise
                        finish_stage('setup')
                    
                    _run_setup_with_detection()
                    setup_time = time.time() - setup_start_time

                    if setup_timeout is not None:
                        # Thread-mode cannot safely preempt a hung setup() without risking teardown races.
                        # Instead, treat setup_timeout_seconds as a post-hoc gate and fail fast once setup returns.
                        if setup_time > setup_timeout:
                            finish_stage('setup', status='timeout')
                            timeout_error = TimeoutError(
                                f"Setup exceeded timeout of {setup_timeout}s (ran for {setup_time:.1f}s)"
                            )
                            errors.append(str(timeout_error))
                            timeout_result_storage[0] = self._create_timeout_result(
                                stage="setup",
                                duration=setup_time,
                                limit=setup_timeout,
                                errors=errors,
                                benchmark_name=benchmark_name,
                                config=config,
                                watchdog=stage_watchdog,
                            )
                            return
                        if setup_time > setup_timeout * 0.8:  # Warn if setup takes >80% of timeout
                            logger.warning(f"Setup took {setup_time:.1f}s (near timeout limit of {setup_timeout}s)")
                    else:
                        # Warn if setup is suspiciously long (even without an explicit setup timeout).
                        measurement_timeout = config.get_effective_timeout('measurement')
                        if measurement_timeout is not None and setup_time > measurement_timeout * 0.5:
                            logger.warning(f"Setup took {setup_time:.1f}s (consider setting setup_timeout_seconds)")

                    if clock_lock_active and self.device.type == "cuda":
                        device_index = self.device.index if self.device.index is not None else 0
                        ramp_gpu_clocks(device=device_index)
                        if getattr(config, "reset_memory_pool", True):
                            from core.harness.validity_checks import reset_cuda_memory_pool

                            reset_cuda_memory_pool(self.device)
                    
                    # Warmup with timeout enforcement
                    warmup_timeout = config.get_effective_timeout('warmup')
                    if config.warmup > 0:
                        warmup_start_time = time.time()
                        start_stage('warmup')
                        try:
                            if device_identity_contract is not None:
                                device_identity_contract.check("before_warmup")
                            self._warmup(benchmark.benchmark_fn, config.warmup, config)
                            if device_identity_contract is not None:
                                device_identity_contract.check("after_warmup")
                        except Exception:
                            finish_stage('warmup', status='error')
                            raise
                        warmup_time = time.time() - warmup_start_time
                        if warmup_timeout is not None and warmup_time > warmup_timeout:
                            # Thread-mode cannot safely preempt a hung warmup() without risking teardown races.
                            # Treat warmup_timeout_seconds as a post-hoc gate and fail fast once warmup returns.
                            finish_stage('warmup', status='timeout')
                            timeout_error = TimeoutError(
                                f"Warmup exceeded timeout of {warmup_timeout}s (ran for {warmup_time:.1f}s)"
                            )
                            errors.append(str(timeout_error))
                            timeout_result_storage[0] = self._create_timeout_result(
                                stage="warmup",
                                duration=warmup_time,
                                limit=warmup_timeout,
                                errors=errors,
                                benchmark_name=benchmark_name,
                                config=config,
                                watchdog=stage_watchdog,
                            )
                            return
                        finish_stage('warmup')
                    else:
                        mark_stage('warmup', 'skipped')
                    
                    if clock_lock_active and self.device.type == "cuda":
                        device_index = self.device.index if self.device.index is not None else 0
                        # Re-assert application clocks right before measurement. We've observed rare cases where
                        # application clocks drift between targets (or get reset) which invalidates results.
                        # This is a best-effort repair, but if we still cannot reach the requested clocks,
                        # fail fast to avoid recording an invalid run.
                        try:
                            target_sm = getattr(config, "gpu_sm_clock_mhz", None)
                            target_mem = getattr(config, "gpu_mem_clock_mhz", None)
                            if borrowed_clocks:
                                with lock_gpu_clocks(device_index, target_sm, target_mem, borrow_only=True):
                                    pass
                            elif target_sm is not None and target_mem is not None:
                                target_sm_i = int(target_sm)
                                target_mem_i = int(target_mem)
                                selected_props = torch.cuda.get_device_properties(device_index)
                                selected_uuid = normalize_gpu_uuid(
                                    getattr(selected_props, "uuid", None)
                                )
                                clock_gpu_selector = (
                                    selected_uuid
                                    if selected_uuid is not None
                                    else str(_resolve_physical_device_index(device_index))
                                )

                                def _read_app_clocks() -> tuple[int, int]:
                                    snap = query_gpu_telemetry(device_index=device_index, force_refresh=True)
                                    app_sm = int(float(snap.get("applications_clock_sm_mhz") or -1))
                                    app_mem = int(float(snap.get("applications_clock_memory_mhz") or -1))
                                    return app_sm, app_mem

                                app_sm, app_mem = _read_app_clocks()
                                if abs(app_sm - target_sm_i) > 50 or abs(app_mem - target_mem_i) > 50:
                                    last_app = (app_sm, app_mem)
                                    last_lock_retry_error: Optional[BaseException] = None
                                    for _attempt in range(3):
                                        try:
                                            _nvidia_smi(["-i", clock_gpu_selector, "-pm", "1"])
                                            _nvidia_smi(
                                                [
                                                    "-i",
                                                    clock_gpu_selector,
                                                    f"--applications-clocks={target_mem_i},{target_sm_i}",
                                                ]
                                            )
                                        except Exception as lock_exc:
                                            last_lock_retry_error = lock_exc
                                        time.sleep(0.05)
                                        app_sm, app_mem = _read_app_clocks()
                                        last_app = (app_sm, app_mem)
                                        if abs(app_sm - target_sm_i) <= 50 and abs(app_mem - target_mem_i) <= 50:
                                            break
                                    else:
                                        retry_detail = (
                                            f" Last lock attempt error: {last_lock_retry_error}"
                                            if last_lock_retry_error is not None
                                            else ""
                                        )
                                        raise RuntimeError(
                                            "GPU clock lock invalid at measurement start: "
                                            f"requested SM={target_sm_i}MHz Mem={target_mem_i}MHz, "
                                            f"applications SM={last_app[0]}MHz Mem={last_app[1]}MHz."
                                            f"{retry_detail}"
                                        )

                            # Short ramp to bring current clocks up to the locked application clocks.
                            ramp_gpu_clocks(device=device_index, duration_ms=10.0, max_iters=40)
                            # Capture telemetry while clocks are locked so the run manifest reflects
                            # the real measurement environment (not the post-reset state).
                            locked_gpu_metrics = query_gpu_telemetry(device_index=device_index, force_refresh=True)
                        except Exception:
                            if not portable_mode or borrowed_clocks:
                                raise
                            if LOGGER_AVAILABLE:
                                logger.warning(
                                    "Portable validity profile: app-clock verification unavailable; continuing.",
                                    exc_info=True,
                                )

                    # Memory tracking: Use context manager to track peak memory during benchmark execution
                    start_stage('measurement')
                    if device_identity_contract is not None:
                        device_identity_contract.check("before_measurement")
                    with self._memory_tracking(config) as mem_result:
                        # Benchmark using selected mode
                        # Note: nsys/ncu profiling wraps the entire process, so it's handled separately
                        if config.enable_profiling and (config.enable_nsys or config.enable_ncu or config.enable_proton):
                            # Delegate to unified profiling orchestration with timeout enforcement
                            profiling_timeout = config.get_effective_timeout('profiling')
                            profiling_start_time: List[float] = []
                            if PROFILING_RUNNER_AVAILABLE:
                                try:
                                    from core.profiling.profiling_runner import run_profiling_orchestration
                                    import time

                                    # The reported timing loop belongs to measurement.
                                    # Only the external capture that follows it belongs
                                    # to the independently configured profiling stage.
                                    def timing_wrapper(fn: Callable, cfg: BenchmarkConfig) -> List[float]:
                                        nonlocal inference_timing_data
                                        times, inference_timing_data = self._benchmark_without_profiling(
                                            fn,
                                            cfg,
                                        )
                                        if stage_watchdog['profiling']['status'] == 'pending':
                                            start_stage('profiling')
                                        profiling_start_time.append(time.monotonic())
                                        return times

                                    try:
                                        prof_result = run_profiling_orchestration(
                                            benchmark,
                                            config,
                                            timing_fn=timing_wrapper,
                                            output_dir=Path(config.profiling_output_dir)
                                            if config.profiling_output_dir
                                            else None,
                                        )
                                    except Exception:
                                        if stage_watchdog['profiling']['status'] == 'running':
                                            finish_stage('profiling', status='error')
                                        else:
                                            mark_stage('profiling', 'error')
                                        raise

                                    if not profiling_start_time:
                                        raise RuntimeError(
                                            "Profiling orchestration did not execute the measured timing loop"
                                        )
                                    profiling_time = time.monotonic() - profiling_start_time[0]
                                    if profiling_timeout is not None and profiling_time > profiling_timeout:
                                        # Thread-mode cannot safely preempt a hung profiler run without risking teardown
                                        # races. Treat profiling_timeout_seconds as a post-hoc gate once profiling returns.
                                        timeout_error = TimeoutError(
                                            f"Profiling exceeded timeout of {profiling_timeout}s (ran for {profiling_time:.1f}s)"
                                        )
                                        errors.append(str(timeout_error))
                                        finish_stage('profiling', status='timeout')
                                        timeout_result_storage[0] = self._create_timeout_result(
                                            stage="profiling",
                                            duration=profiling_time,
                                            limit=profiling_timeout,
                                            errors=errors,
                                            benchmark_name=benchmark_name,
                                            config=config,
                                            watchdog=stage_watchdog,
                                        )
                                        return

                                    finish_stage('profiling')
                                    
                                    if prof_result:
                                        times_ms = prof_result.get("times_ms", [])
                                        if "profiling_outputs" in prof_result:
                                            profiling_outputs.update(prof_result.get("profiling_outputs", {}))
                                        nsys_metrics = prof_result.get("nsys_metrics", {})
                                        ncu_metrics = prof_result.get("ncu_metrics", {})
                                        proton_metrics = prof_result.get("proton_metrics", {})
                                except ImportError:
                                    # Fallback if orchestration function not available
                                    if profiling_start_time:
                                        if stage_watchdog['profiling']['status'] == 'running':
                                            finish_stage('profiling', status='error')
                                        raise
                                    if stage_watchdog['profiling']['status'] == 'pending':
                                        start_stage('profiling', pauses_owner=False)
                                    times_ms, profiling_outputs = self._benchmark_with_profiling(
                                        benchmark.benchmark_fn, config
                                    )
                                    finish_stage('profiling')
                                    nsys_metrics = {}
                                    ncu_metrics = {}
                                    proton_metrics = {}
                            else:
                                # Fallback to PyTorch profiler if profiling runner not available
                                if stage_watchdog['profiling']['status'] == 'pending':
                                    start_stage('profiling', pauses_owner=False)
                                times_ms, profiling_outputs = self._benchmark_with_profiling(
                                    benchmark.benchmark_fn, config
                                )
                                finish_stage('profiling')
                                nsys_metrics = {}
                                ncu_metrics = {}
                                proton_metrics = {}
                        elif config.enable_profiling:
                            # This profiler loop supplies the reported timing, so
                            # measurement and profiling deadlines both remain active.
                            start_stage('profiling', pauses_owner=False)
                            times_ms, profiling_outputs = self._benchmark_with_profiling(
                                benchmark.benchmark_fn, config
                            )
                            finish_stage('profiling')
                        else:
                            mark_stage('profiling', 'skipped')
                            times_ms, inference_timing_data = self._benchmark_without_profiling(benchmark.benchmark_fn, config)

                    if device_identity_contract is not None:
                        device_identity_contract.check("after_measurement")
                    
                    # Extract memory tracking results from context manager
                    if mem_result is not None:
                        if not isinstance(mem_result, MemoryStats):
                            raise TypeError(f"Expected MemoryStats, got {type(mem_result)}")
                        memory_peak_mb = mem_result.peak_mb
                        memory_allocated_mb = mem_result.allocated_mb

                    # Allow benchmarks to register verification payload post-timing
                    try:
                        benchmark.capture_verification_payload()
                    except Exception as exc:
                        errors.append(f"capture_verification_payload() failed: {exc}")
                        raise
                    
                    # Validate result
                    validation_error = benchmark.validate_result()
                    if validation_error:
                        errors.append(f"Validation failed: {validation_error}")
                    
                    if hasattr(benchmark, "mark_execution_complete"):
                        try:
                            benchmark.mark_execution_complete()
                        except Exception as exc:
                            _emit_harness_warning(
                                f"{benchmark.__class__.__name__}.mark_execution_complete() failed during benchmark run",
                                exc=exc,
                            )

                    if (
                        config.capture_input_hashes
                        and getattr(benchmark, "capture_spec", None) is None
                        and not getattr(benchmark, "parameter_signature_only", False)
                    ):
                        benchmark._verification_input_hashes = hash_verification_inputs(
                            benchmark.get_verify_inputs()
                        )
                    if (
                        (config.capture_verify_output or config.capture_input_hashes)
                        and getattr(benchmark, "capture_spec", None) is None
                    ):
                        benchmark._thread_verify_output = snapshot_verify_output(
                            benchmark.get_verify_output()
                        )

                    # Teardown can clear or update the measured workload's metadata.
                    captured_custom_metrics = self._resolve_custom_metrics(benchmark)
                    measured_workload = copy.copy(self._resolve_workload_metadata(benchmark))
                    
                    if stage_watchdog['measurement']['status'] == 'running':
                        finish_stage('measurement')
                    # Collect versions after timed work so metadata enumeration
                    # and runtime queries cannot pre-warm the measured workload.
                    # This receipt stage has its own independent budget.
                    start_stage('runtime_provenance')
                    provenance_start_time.append(time.monotonic())
                    worker_runtime_provenance = capture_runtime_provenance()
                    if time.monotonic() - provenance_start_time[0] > _RUNTIME_PROVENANCE_TIMEOUT_SECONDS:
                        raise TimeoutError(
                            "Runtime provenance collection exceeded its separate "
                            f"{_RUNTIME_PROVENANCE_TIMEOUT_SECONDS:g} second budget"
                        )
                    finish_stage('runtime_provenance')
                
                except Exception as e:
                    error_msg = str(e) or repr(e)
                    # Handle generator errors gracefully (common with torch.compile)
                    if "generator didn't stop after throw" in error_msg:
                        errors.append(f"Benchmark execution failed: Generator error (likely from torch.compile or async operations)")
                    else:
                        errors.append(f"Benchmark execution failed: {error_msg}")
                        errors.append(f"Traceback: {traceback.format_exc()}")
                    times_ms = cast(List[float], [])
                    if stage_watchdog['measurement']['status'] == 'running':
                        finish_stage('measurement', status='error')
                    if stage_watchdog['runtime_provenance']['status'] == 'running':
                        finish_stage('runtime_provenance', status='error')
                finally:
                    # Keep the current configured lifecycle budget active through
                    # teardown and result construction. The isolated runner changes
                    # this label to serialization and client_exit before it leaves.
                    start_stage('finalization')
                    # Mark execution as complete before teardown
                    execution_complete.set()
                    
                    # Teardown is now safe to call - we hold the lock
                    # Only call teardown once - set flag to prevent double invocation
                    if not teardown_called.is_set():
                        if device_identity_contract is not None:
                            try:
                                device_identity_contract.check("before_teardown")
                            except Exception as e:
                                errors.append(f"Device identity validation failed before teardown: {str(e)}")
                                times_ms = cast(List[float], [])
                        try:
                            benchmark.teardown()
                        except Exception as e:
                            errors.append(f"Teardown failed: {str(e)}")
                        finally:
                            teardown_called.set()
                            if device_identity_contract is not None:
                                try:
                                    device_identity_contract.check("after_teardown")
                                except Exception as e:
                                    errors.append(f"Device identity validation failed after teardown: {str(e)}")
                                    times_ms = cast(List[float], [])

                    try:
                        current_evaluation_contract = benchmark.get_evaluation_contract()
                    except Exception as e:
                        errors.append(f"Evaluation contract unavailable after teardown: {str(e)}")
                        current_evaluation_contract = None
                        times_ms = cast(List[float], [])

                    try:
                        if evaluation_provenance is None and current_evaluation_contract is not None:
                            evaluation_provenance = start_evaluation(current_evaluation_contract)
                            evaluation_provenance.failures.append(
                                EvaluationFailure(
                                    code="evaluation_not_started",
                                    phase="finalize",
                                    message="evaluation provenance was not captured before execution",
                                )
                            )
                            evaluation_provenance.status = "FAIL"
                        if evaluation_provenance is not None:
                            evaluation_provenance = finalize_evaluation_provenance(
                                evaluation_provenance,
                                current_evaluation_contract,
                            )
                            if evaluation_provenance.failures:
                                failure_codes = ", ".join(
                                    failure.code for failure in evaluation_provenance.failures
                                )
                                errors.append(
                                    "Evaluation provenance rejected after teardown: "
                                    f"{failure_codes}"
                                )
                                times_ms = cast(List[float], [])
                    except Exception as e:
                        errors.append(f"Evaluation provenance finalization failed: {str(e)}")
                        times_ms = cast(List[float], [])
                    
                    # Force cleanup (only if enabled to avoid distorting timings)
                    try:
                        if config.enable_cleanup:
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                            gc.collect()
                        lock_stack.close()
                    finally:
                        if device_identity_contract is not None:
                            try:
                                device_identity_contract.restore_entry_device()
                            except Exception as e:
                                errors.append(f"Failed to restore entry CUDA device: {str(e)}")
                                times_ms = cast(List[float], [])
                    if stage_watchdog['finalization']['status'] == 'running':
                        finish_stage('finalization')
        
        # ALWAYS run with timeout (required, default 15 seconds). Thread-mode benchmarks execute
        # inside a managed executor so we can recycle workers if a benchmark hangs.
        measurement_timeout = getattr(config, "measurement_timeout_seconds", None)
        if measurement_timeout is None:
            measurement_timeout = getattr(config, "timeout_seconds", None)
        if measurement_timeout is None:
            raise ValueError(
                "Thread execution requires a finite timeout; set BenchmarkConfig.measurement_timeout_seconds "
                "(or legacy timeout_seconds)."
            )
        if not isinstance(measurement_timeout, (int, float)) or measurement_timeout <= 0:
            raise ValueError(f"Invalid measurement timeout: {measurement_timeout!r}")
        measurement_timeout = float(measurement_timeout)
        launched_monotonic = time.monotonic()
        self._ensure_thread_executor()
        benchmark_context = copy_context()
        future = self._thread_executor.submit(lambda: benchmark_context.run(run_benchmark_internal))
        future.add_done_callback(lambda _: phase_events.put(None))
        timeout_result: Optional[PydanticBenchmarkResult] = None
        deadline_tracker = _PhaseDeadlineTracker(
            limits=_phase_timeout_limits(config, measurement_timeout=measurement_timeout),
            watchdog=stage_watchdog,
        )
        deadline_tracker.record(
            {
                "stage": "setup",
                "status": "running",
                "started_monotonic": launched_monotonic,
            }
        )
        timeout_receipt: Optional[_StageTimeoutReceipt] = None
        try:
            while True:
                try:
                    event = phase_events.get(timeout=deadline_tracker.seconds_until_deadline())
                except queue.Empty:
                    timeout_receipt = deadline_tracker.expired()
                    if timeout_receipt is not None:
                        break
                    continue
                if event is None:
                    future.result()
                    timeout_receipt = deadline_tracker.expired()
                    break
                deadline_tracker.record(event)
                timeout_receipt = deadline_tracker.expired()
                if timeout_receipt is not None:
                    break

            if timeout_receipt is None:
                pass
            else:
                future.cancel()
                timeout_stage = timeout_receipt.stage
                timeout_limit = timeout_receipt.limit
                timeout_duration = timeout_receipt.duration

                if timeout_result_storage[0] is not None:
                    timeout_result = timeout_result_storage[0]
                else:
                    logger.error("=" * 80)
                    logger.error("TIMEOUT: Benchmark execution exceeded timeout limit")
                    logger.error("=" * 80)
                    logger.error(f"   Benchmark: {benchmark_name}")
                    logger.error(f"   Stage: {timeout_stage}")
                    logger.error(f"   Timeout limit: {timeout_limit} seconds")
                    logger.error(f"   Elapsed time: {timeout_duration:.2f} seconds")
                    logger.error(f"   Config: iterations={config.iterations}, warmup={config.warmup}")
                    logger.error("   Status: Benchmark did not complete within timeout period")
                    logger.error("   Use subprocess mode when a hard process-level stop is required")
                    logger.error("=" * 80)

                    budget_detail = (
                        f" using the {timeout_receipt.budget_stage} budget"
                        if timeout_receipt.budget_stage != timeout_stage
                        else ""
                    )
                    timeout_error_msg = (
                        f"TIMEOUT: Benchmark {timeout_stage} stage exceeded timeout of "
                        f"{timeout_limit:g} seconds{budget_detail} "
                        f"(ran for {timeout_duration:.2f}s). "
                        "Thread mode cannot force-stop a hung native call."
                    )
                    errors.append(timeout_error_msg)
                    times_ms = cast(List[float], [])

                    timeout_result = self._create_timeout_result(
                        stage=timeout_stage,
                        duration=timeout_duration,
                        limit=timeout_limit,
                        errors=errors,
                        benchmark_name=benchmark_name,
                        config=config,
                        watchdog=stage_watchdog,
                    )
        except BaseException:
            future.cancel()
            raise
        finally:
            self._reset_thread_executor()

        if timeout_result is not None:
            return attach_evaluation(timeout_result)
        
        # Check if a timeout occurred in setup/warmup/profiling stages
        if timeout_result_storage[0] is not None:
            return attach_evaluation(timeout_result_storage[0])
        
        if execution_complete.is_set():
            # Thread completed normally - results are already set
            pass
        else:
            # Thread completed but execution_complete not set - something went wrong
            if not times_ms:
                errors.append("Benchmark execution completed but no results collected")
        # Don't print success message for normal completion - only print on timeout/failure
        
        if not times_ms:
            # Build comprehensive error message with context
            config_summary = (
                f"iterations={config.iterations}, warmup={config.warmup}, "
                f"timeout={getattr(config, 'measurement_timeout_seconds', config.timeout_seconds)}s"
            )
            error_details = [
                f"Benchmark: {benchmark_name}",
                f"Config: {config_summary}",
                f"Errors: {', '.join(errors)}",
            ]
            # Include partial results if we have any
            if memory_peak_mb is not None:
                error_details.append(f"Partial memory stats: peak={memory_peak_mb:.2f}MB")
            if profiling_outputs:
                error_details.append(f"Profiling artifacts collected: {list(profiling_outputs.keys())}")

            skip_reason = extract_benchmark_skip_reason(errors)
            if skip_reason:
                skip_message = skip_reason if skip_reason.upper().startswith("SKIPPED") else f"SKIPPED: {skip_reason}"
                if LOGGER_AVAILABLE:
                    logger.warning("Benchmark '%s' skipped: %s", benchmark_name, skip_message)
                raise RuntimeError(skip_message)

            error_message = "\n".join(error_details)
            if LOGGER_AVAILABLE:
                logger.error("=" * 80)
                logger.error("BENCHMARK FAILED")
                logger.error("=" * 80)
                for detail in error_details:
                    logger.error(f"  {detail}")
                logger.error("=" * 80)
            
            return attach_evaluation(self._create_failure_result(
                errors=errors,
                benchmark_name=benchmark_name,
                config=config,
                watchdog=stage_watchdog,
            ))
        
        # Compute statistics
        result = self._compute_stats(times_ms, config)
        result = attach_evaluation(result)
        if locked_gpu_metrics is not None:
            result.gpu_metrics = locked_gpu_metrics
        result.seeds = copy.deepcopy(seed_metadata)

        # Attach benchmark-specific metrics and throughput (parity with subprocess path)
        custom_metrics = captured_custom_metrics or self._resolve_custom_metrics(benchmark)
        if custom_metrics:
            result.custom_metrics = custom_metrics
        story_metadata = self._resolve_story_metadata(benchmark)
        if story_metadata:
            result.story_metadata = story_metadata
        result.throughput = self._compute_throughput_stats(result.timing, measured_workload)

        # Add inference timing if available
        if inference_timing_data and inference_timing_data.get("ttft_times_ms") and inference_timing_data.get("tpot_times_ms"):
            inference_timing = self._capture_inference_timing(
                inference_timing_data["ttft_times_ms"],
                inference_timing_data["tpot_times_ms"],
                config
            )
            if inference_timing:
                result.inference_timing = inference_timing
        
        # Add memory stats
        if memory_peak_mb is not None or memory_allocated_mb is not None:
            result.memory = MemoryStats(
                peak_mb=memory_peak_mb,
                allocated_mb=memory_allocated_mb,
                reserved_mb=None,
                schemaVersion="1.0",
            )
        
        # Add errors
        result.errors = errors
        
        # Add profiling artifacts
        if profiling_outputs:
            result.artifacts = ProfilerArtifacts(
                nsys_rep=profiling_outputs.get('nsys_rep') or profiling_outputs.get('nsys'),
                ncu_rep=profiling_outputs.get('ncu_rep') or profiling_outputs.get('ncu'),
                torch_trace_json=profiling_outputs.get('torch') or profiling_outputs.get('pytorch_trace'),
                proton_report=profiling_outputs.get('proton_report') or profiling_outputs.get('proton'),
                schemaVersion="1.0",
            )
        
        # Add profiler metrics
        nsys_metrics_obj = None
        ncu_metrics_obj = None
        proton_metrics_obj = None
        
        if nsys_metrics:
            nsys_metrics_obj = NsysMetrics(
                total_gpu_time_ms=nsys_metrics.get('nsys_total_gpu_time_ms'),
                raw_metrics={k.replace('nsys_', ''): v for k, v in nsys_metrics.items() 
                            if not k.startswith('nsys_total_gpu_time_ms')},
                schemaVersion="1.0",
            )
        
        if ncu_metrics:
            ncu_metrics_obj = _ncu_metrics_from_flat(ncu_metrics)
        
        if proton_metrics:
            occ_field = proton_metrics.get('proton_occupancy_limited_kernels_list', proton_metrics.get('proton_occupancy_limited_kernels', ""))
            if isinstance(occ_field, list):
                occupancy = [str(item) for item in occ_field if item]
            else:
                occupancy = [item for item in occ_field.split(",") if item] if isinstance(occ_field, str) else []
            summary_stats: Dict[str, Any] = {}
            summary_from_report = proton_metrics.get('proton_summary_stats')
            if isinstance(summary_from_report, dict):
                summary_stats.update(summary_from_report)
            summary_stats.update({
                k.replace('proton_', ''): v for k, v in proton_metrics.items()
                if k.startswith('proton_') and k not in {'proton_kernel_count', 'proton_occupancy_limited_kernels', 'proton_top_kernels', 'proton_summary_stats', 'proton_kernel_summaries', 'proton_occupancy_limited_kernels_list'}
            })
            kernel_summaries = proton_metrics.get('proton_kernel_summaries')
            if not isinstance(kernel_summaries, list):
                kernel_summaries = []
            proton_metrics_obj = ProtonMetrics(
                kernel_count=proton_metrics.get('proton_kernel_count'),
                occupancy_limited_kernels=occupancy,
                summary_stats=summary_stats,
                kernel_summaries=kernel_summaries,
                schemaVersion="1.0",
            )
        
        if nsys_metrics_obj or ncu_metrics_obj or proton_metrics_obj:
            result.profiler_metrics = ProfilerMetrics(
                nsys=nsys_metrics_obj,
                ncu=ncu_metrics_obj,
                proton=proton_metrics_obj,
                torch=None,
                schemaVersion="1.0",
            )
        
        self._annotate_launch_metadata(result, config)
        return result
    
    @staticmethod
    def _finalize_timed_iteration(
        benchmark: Any, result: Any, elapsed_ms: float, wall_elapsed_ms: float
    ) -> Any:
        if benchmark is None:
            return result
        benchmark._last_elapsed_ms = elapsed_ms
        benchmark._last_wall_elapsed_ms = wall_elapsed_ms
        finalize = getattr(benchmark, "finalize_iteration_metrics", None)
        if callable(finalize):
            metrics = finalize()
            if metrics is not None:
                if result is None:
                    return metrics
                if isinstance(result, dict):
                    return {**result, **metrics}
        return result

    @staticmethod
    def _uses_timed_iteration_hooks(benchmark: Any) -> bool:
        finalize = getattr(benchmark, "finalize_iteration_metrics", None)
        return callable(getattr(benchmark, "prepare_timed_iteration", None)) or (
            callable(finalize) and getattr(finalize, "__func__", None) is not BaseBenchmark.finalize_iteration_metrics
        )

    def _benchmark_with_profiling(
        self, fn: Callable, config: BenchmarkConfig
    ) -> tuple[List[float], Dict[str, str]]:
        """Benchmark with profiling enabled."""
        benchmark = getattr(fn, "__self__", None)
        if getattr(benchmark, "capture_spec", None) is not None:
            raise RuntimeError("Native binaries require separate profiling and reported device timing")
        prepare = getattr(benchmark, "prepare_timed_iteration", None)
        from core.harness.profiler_guard import assert_no_active_profiler
        assert_no_active_profiler()
        self._ensure_runtime_initialized()
        profiling_outputs = {}
        
        # Create profiling output directory
        if config.profiling_output_dir:
            prof_dir = Path(config.profiling_output_dir)
            prof_dir.mkdir(parents=True, exist_ok=True)
        else:
            prof_dir = Path("profiling_results")
            prof_dir.mkdir(parents=True, exist_ok=True)
        
        # Try PyTorch profiler first (best for Python benchmarks)
        try:
            import torch.profiler
            
            torch_profiler_kwargs = {}
            try:
                from core.profiling import profiler_config as profiler_config_mod
                profiler_cfg = None
                if hasattr(profiler_config_mod, "build_profiler_config_from_benchmark"):
                    profiler_cfg = profiler_config_mod.build_profiler_config_from_benchmark(config)
                elif hasattr(profiler_config_mod, "DEFAULT_PROFILER_CONFIG"):
                    profiler_cfg = profiler_config_mod.DEFAULT_PROFILER_CONFIG
                if profiler_cfg is not None:
                    torch_profiler_kwargs = profiler_cfg.get_torch_profiler_config() or {}
            except Exception:
                torch_profiler_kwargs = {}

            if not torch_profiler_kwargs:
                # Minimal fallback to avoid heavy tracing overhead
                torch_profiler_kwargs = {
                    "activities": [torch.profiler.ProfilerActivity.CUDA],
                    "record_shapes": False,
                    "profile_memory": False,
                    "with_stack": False,
                    "with_flops": False,
                    "schedule": torch.profiler.schedule(wait=1, warmup=1, active=1, repeat=1),
                }
            if self.device.type == "cpu":
                # Profiling activity follows the explicitly configured workload
                # device. A CUDA-only preset cannot record a CPU benchmark.
                torch_profiler_kwargs["activities"] = [torch.profiler.ProfilerActivity.CPU]

            from core.profiling.torch_profiler_compat import (
                prepare_torch_cuda_profiler,
            )

            cuda_profile_requested = torch.profiler.ProfilerActivity.CUDA in (
                torch_profiler_kwargs.get("activities") or ()
            )
            prepare_torch_cuda_profiler(
                cuda_profile_requested=cuda_profile_requested
            )
            
            # Run benchmark with PyTorch profiler
            with torch.profiler.profile(**torch_profiler_kwargs) as prof:
                times_ms = cast(List[float], [])
                is_cuda = self.device.type == "cuda"
                
                if is_cuda:
                    # Create events once, reuse across iterations
                    start_event = torch.cuda.Event(enable_timing=True)
                    end_event = torch.cuda.Event(enable_timing=True)
                    stream = torch.cuda.current_stream(self.device)
                    torch.cuda.synchronize(self.device)  # Sync once before loop
                    
                    for _ in range(config.iterations):
                        if prepare is not None:
                            with torch.profiler.record_function("prepare_timed_iteration:profile"):
                                prepare()
                        with torch.profiler.record_function("compute_kernel:profile"):
                            wall_start = time.perf_counter()
                            start_event.record(stream)
                            result = fn()
                            end_event.record(stream)
                        torch.cuda.synchronize(self.device)
                        wall_ms = (time.perf_counter() - wall_start) * 1000
                        elapsed_ms = start_event.elapsed_time(end_event)
                        times_ms.append(elapsed_ms)
                        with torch.profiler.record_function("finalize_iteration_metrics:profile"):
                            self._finalize_timed_iteration(benchmark, result, elapsed_ms, wall_ms)
                        prof.step()  # Record each iteration in profiling trace
                else:
                    # CPU: use high-resolution timer
                    for _ in range(config.iterations):
                        if prepare is not None:
                            with torch.profiler.record_function("prepare_timed_iteration:profile"):
                                prepare()
                        with torch.profiler.record_function("compute_kernel:profile"):
                            start_time = time.perf_counter()
                            result = fn()
                            end_time = time.perf_counter()
                        elapsed_ms = (end_time - start_time) * 1000
                        times_ms.append(elapsed_ms)
                        with torch.profiler.record_function("finalize_iteration_metrics:profile"):
                            self._finalize_timed_iteration(benchmark, result, elapsed_ms, elapsed_ms)
                        prof.step()  # Record each iteration in profiling trace
            
            # Export profiling data
            trace_file = prof_dir / "trace.json"
            prof.export_chrome_trace(str(trace_file))
            profiling_outputs["pytorch_trace"] = str(trace_file)
            
            return times_ms, profiling_outputs
            
        except Exception as e:
            # NO SILENT FALLBACK - profiling was explicitly requested, so raise on failure
            raise RuntimeError(f"Profiling failed (no silent fallback): {e}") from e
    
    
    # Profiling methods moved to profiling.profiling_runner module
    # Use run_nsys_profiling() and run_ncu_profiling() from profiling_runner.py
    # Wrapper generation moved to profiling.profiler_wrapper module
    # Use create_benchmark_wrapper() from profiler_wrapper.py
    
    def _benchmark_without_profiling(
        self, fn: Callable, config: BenchmarkConfig
    ) -> tuple[List[float], Optional[Dict[str, List[float]]]]:
        """Benchmark without profiling.
        
        Returns:
            Tuple of (times_ms, inference_timing_data) where inference_timing_data is None
            or a dict with 'ttft_times_ms' and 'tpot_times_ms' keys
        """
        if self.mode in (BenchmarkMode.TRITON, BenchmarkMode.PYTORCH):
            benchmark = getattr(fn, "__self__", None)
            if getattr(benchmark, "capture_spec", None) is not None:
                raise RuntimeError("Native binaries require custom mode to capture reported device times")
            if self._uses_timed_iteration_hooks(benchmark):
                raise RuntimeError(
                    "This benchmark requires per-iteration preparation or finalization. "
                    "Use custom timing for this benchmark."
                )
        if self.mode == BenchmarkMode.TRITON:
            times_ms = self._benchmark_triton(fn, config)
            return times_ms, None
        elif self.mode == BenchmarkMode.PYTORCH:
            times_ms = self._benchmark_pytorch(fn, config)
            return times_ms, None
        else:
            return self._benchmark_custom(fn, config)
    
    def _benchmark_triton(self, fn: Callable, config: BenchmarkConfig) -> List[float]:
        """Use Triton's do_bench (returns single value per call)."""
        from core.harness.profiler_guard import assert_no_active_profiler
        assert_no_active_profiler()
        try:
            import triton.testing as tt
            times_ms = cast(List[float], [])
            # Triton do_bench handles warmup internally, but we do our own
            for _ in range(config.iterations):
                time_ms = tt.do_bench(fn, warmup=0, rep=1)  # We handle warmup
                times_ms.append(time_ms)
            return times_ms
        except ImportError as e:
            # Triton not installed - fail explicitly, don't silently fall back
            raise RuntimeError(f"Triton benchmarking mode requested but Triton not available: {e}") from e
    
    def _benchmark_pytorch(self, fn: Callable, config: BenchmarkConfig) -> List[float]:
        """Retain every observed Timer block mean; never resample to a requested count.

        Timer chooses its block size/count using min_run_time_ms. The result's
        iterations field counts measured blocks, not config.iterations calls.
        """
        from core.harness.profiler_guard import assert_no_active_profiler
        assert_no_active_profiler()
        try:
            from torch.utils.benchmark import Timer
            
            timer = Timer(
                stmt="fn()",
                globals={"fn": fn},
                num_threads=1,
            )
            
            # blocked_autorange runs until min_run_time is met
            measurement = timer.blocked_autorange(
                min_run_time=config.min_run_time_ms / 1000.0  # Convert to seconds
            )
            
            # Measurement.times divides each actual block interval by its
            # number_per_run. These are block means, not individual-call tails.
            if not measurement.times or measurement.number_per_run < 1:
                raise RuntimeError("PyTorch Timer returned no measured blocks")
            return _ObservedTimings(
                [t * 1000 for t in measurement.times],
                sample_scope="block_mean", iterations_per_sample=measurement.number_per_run,
            )
        except Exception as e:
            # NO SILENT FALLBACK - PyTorch Timer mode was explicitly requested
            raise RuntimeError(f"PyTorch Timer benchmarking failed: {e}") from e
    
    def _benchmark_custom(self, fn: Callable, config: BenchmarkConfig) -> tuple[List[float], Optional[Dict[str, List[float]]]]:
        """Custom benchmarking with CUDA Events for accurate GPU timing.
        
        Optimized for minimal overhead:
        - Uses CUDA Events for accurate GPU timing without blocking
        - Reuses events across iterations for efficiency
        - Synchronizes only when necessary for accurate timing
        
        Returns:
            Tuple of (times_ms, inference_timing_data) where inference_timing_data is None
            or a dict with 'ttft_times_ms' and 'tpot_times_ms' keys
        """
        from core.harness.profiler_guard import assert_no_active_profiler
        assert_no_active_profiler()

        benchmark_obj = getattr(fn, "__self__", None)
        timing_mode = os.environ.get("AISP_BENCH_TIMING_MODE", "").strip().lower()
        if timing_mode not in {"", "default", "graphed"}:
            raise RuntimeError(
                f"Unknown AISP_BENCH_TIMING_MODE='{timing_mode}'. Expected 'graphed' or 'default'."
            )
        if config.enable_cuda_graph or timing_mode == "graphed":
            if getattr(benchmark_obj, "capture_spec", None) is not None:
                raise RuntimeError("Native subprocess timing cannot run inside a harness CUDA Graph")
            if self._uses_timed_iteration_hooks(benchmark_obj):
                raise RuntimeError(
                    "Harness CUDA Graph timing cannot run this benchmark's per-iteration hooks. "
                    "Use its ordinary custom timing."
                )
            if config.enable_cuda_graph and self.device.type != "cuda":
                raise RuntimeError("SKIPPED: harness CUDA Graph timing requires a CUDA device")
        if timing_mode == "graphed" and (config.capture_input_hashes or config.capture_verify_output):
            raise RuntimeError(
                "The graphed timing supplement replays the workload after frame measurement. "
                "Use default timing for verified comparisons and run the supplement as a separate diagnostic."
            )
        self._ensure_runtime_initialized()
        times_ms: List[float] = []
        inference_timing_data: Optional[Dict[str, List[float]]] = None
        ttft_times_ms: List[float] = []
        tpot_times_ms: List[float] = []

        # Capture config snapshot for immutability verification (Option C: full config).
        # This protects against benchmarks manipulating harness protections mid-run.
        config_snapshot = config.capture_config_snapshot() if getattr(config, 'enforce_config_immutability', True) else None

        # Some benchmarks (e.g., external CUDA binaries) report their own timing.
        allowed_antipatterns = getattr(benchmark_obj, "allowed_benchmark_fn_antipatterns", ())
        use_reported_time = bool(getattr(benchmark_obj, "use_reported_time", False))
        prepare_timed_iteration = getattr(benchmark_obj, "prepare_timed_iteration", None)
        range_name = getattr(config, "name", None) or getattr(fn, "__name__", "benchmark_fn")
        
        # ===== VALIDITY PROTECTIONS (Pre-benchmark) =====
        # These checks address benchmark validity issues.
        from core.harness.validity_checks import (
            reset_cuda_memory_pool, capture_gpu_state, gc_disabled,
            clear_compile_cache, force_tensor_evaluation,
            capture_precision_policy_state, check_precision_policy_consistency,
            MemoryAllocationTracker, get_active_streams,
            check_benchmark_fn_antipatterns, check_benchmark_fn_sync_calls,
        )
        
        # 0. Validate environment and log device enumeration
        env_result = self._validate_python_environment(benchmark_obj, config)
        for warning in env_result.warnings:
            import warnings as warn_module
            warn_module.warn(f"ENVIRONMENT WARNING: {warning}", RuntimeWarning)
        if LOGGER_AVAILABLE:
            for notice in env_result.notices:
                logger.info("ENVIRONMENT NOTICE: %s", notice)
        if env_result.errors:
            message = _format_environment_invalid_message(env_result.errors)
            enforce_env = bool(getattr(config, "enforce_environment_validation", True))
            if enforce_env:
                raise RuntimeError(message)
            import warnings as warn_module
            warn_module.warn(message, RuntimeWarning)
        
        # 1. Reset memory pool to prevent memory reuse gaming
        if getattr(config, 'reset_memory_pool', True) and self.device.type == "cuda":
            reset_cuda_memory_pool(self.device)
        
        # 2. Clear torch.compile cache for consistent compilation state
        # NOTE: compile caches are cleared before setup/warmup in BenchmarkHarness.benchmark().

        # 2b. Inspect benchmark_fn source for explicit synchronization in the hot path.
        if benchmark_obj is not None and getattr(config, "detect_benchmark_fn_sync", True):
            sync_ok, sync_findings = check_benchmark_fn_sync_calls(
                fn,
                allowed_codes=allowed_antipatterns,
            )
            if not sync_ok:
                policy = str(getattr(config, "benchmark_fn_sync_policy", "warn")).strip().lower()
                message = (
                    "BENCHMARK_FN SYNC WARNING: explicit synchronization detected in benchmark_fn(). "
                    "This usually inflates harness timings and blocks CUDA graph capture.\n- "
                    + "\n- ".join(sync_findings)
                )
                if policy == "error":
                    raise RuntimeError(message)
                if policy == "warn":
                    import warnings as warn_module

                    warn_module.warn(message, RuntimeWarning)

        if benchmark_obj is not None and getattr(config, "detect_benchmark_fn_antipatterns", True):
            antipattern_ok, antipattern_findings = check_benchmark_fn_antipatterns(
                fn,
                allowed_codes=allowed_antipatterns,
            )
            if not antipattern_ok:
                policy = str(
                    getattr(config, "benchmark_fn_antipattern_policy", "warn")
                ).strip().lower()
                message = (
                    "BENCHMARK_FN ANTI-PATTERN WARNING: benchmark_fn() contains hot-path work "
                    "that will distort timings or hide the real kernel cost.\n- "
                    + "\n- ".join(antipattern_findings)
                )
                if policy == "error":
                    raise RuntimeError(message)
                if policy == "warn":
                    import warnings as warn_module

                    warn_module.warn(message, RuntimeWarning)

        # 3. Capture GPU state before benchmark (for consistency check)
        gpu_state_before = None
        if getattr(config, 'monitor_gpu_state', True) and self.device.type == "cuda":
            gpu_state_before = capture_gpu_state(self.device.index or 0)

        # 3b. Capture backend precision policy before benchmark
        precision_policy_before = None
        if getattr(config, 'monitor_backend_policy', True):
            precision_policy_before = capture_precision_policy_state()
        
        # 4. Start memory allocation tracking
        memory_tracker = None
        if getattr(config, 'track_memory_allocations', True) and self.device.type == "cuda":
            memory_tracker = MemoryAllocationTracker(self.device)
            memory_tracker.start()
        
        is_cuda = self.device.type == "cuda"
        force_eval_warning_emitted = False
        
        if is_cuda:
            timing_method = getattr(config, "timing_method", "cuda_event")
            if timing_method not in {"cuda_event", "wall_clock"}:
                raise RuntimeError(
                    f"Invalid timing_method '{timing_method}'. "
                    "Expected 'cuda_event' or 'wall_clock'."
                )
            if timing_method == "wall_clock" and not getattr(config, "full_device_sync", True):
                raise RuntimeError("timing_method='wall_clock' requires full_device_sync=True.")
            use_cuda_events = timing_method == "cuda_event"
            # Use CUDA Events for accurate GPU timing
            # Create events once - reuse across iterations (efficient)
            start_event = torch.cuda.Event(enable_timing=True) if use_cuda_events else None
            end_event = torch.cuda.Event(enable_timing=True) if use_cuda_events else None
            timing_stream = torch.cuda.current_stream(self.device) if use_cuda_events else None
            
            # L2 cache clearing buffer (Triton best practice)
            # See: https://github.com/triton-lang/triton/blob/main/python/triton/testing.py
            # Buffer size is dynamically determined based on GPU architecture:
            # - Blackwell (B100/B200): 96MB L2
            # - Hopper (H100/H200): 50MB L2
            # - Ampere (A100): 40MB L2
            # See core/harness/l2_cache_utils.py for details
            l2_cache_buffer = None
            if getattr(config, 'clear_l2_cache', False):
                from core.harness.l2_cache_utils import create_l2_flush_buffer
                l2_cache_buffer = create_l2_flush_buffer(self.device)
            
            # Gradient clearing (Triton best practice)
            grad_tensors = []
            grad_names = getattr(config, 'grad_to_none', None)
            if grad_names and benchmark_obj:
                for name in grad_names:
                    tensor = getattr(benchmark_obj, name, None)
                    if tensor is not None and hasattr(tensor, 'grad'):
                        grad_tensors.append(tensor)
            
            # Synchronize once before starting to ensure clean state
            torch.cuda.synchronize(self.device)
            
            # 4. Disable GC during timing to prevent GC interference
            # This is wrapped around the timing loop, not the full benchmark
            gc_context = gc_disabled() if getattr(config, 'disable_gc_during_timing', True) else nullcontext()
            
            # Run benchmark iterations with accurate per-iteration timing
            # CUDA Events provide accurate timing with minimal overhead
            # 
            # Cross-validation: Also track wall clock time to detect timing anomalies
            # This protects against cases where CUDA event timing is manipulated
            wall_clock_times_ms: List[float] = []
            
            # Adaptive iterations setup (Triton-style best practice)
            # If enabled, dynamically adjust iterations to achieve target duration
            use_adaptive = getattr(config, 'adaptive_iterations', False)
            min_total_duration_ms = getattr(config, 'min_total_duration_ms', 100.0)
            max_adaptive_iterations = getattr(config, 'max_adaptive_iterations', 10000)
            target_iterations = config.iterations  # Fixed iterations (or initial if adaptive)
            if use_adaptive and max_adaptive_iterations < target_iterations:
                raise ValueError("max_adaptive_iterations must be >= iterations for adaptive CUDA timing")
            total_duration_ms = 0.0
            iteration_count = 0
            
            # CUDA Graph mode setup (Triton-style best practice)
            # Captures the benchmark function once, then replays for each iteration
            # This reduces CPU overhead significantly for repetitive kernel launches
            use_cuda_graph = getattr(config, 'enable_cuda_graph', False)
            cuda_graph = None
            cuda_graph_captured = False
            graph_cheat_detector = GraphCaptureCheatDetector(self.device) if use_cuda_graph else None
            internal_stream_ids: Set[int] = set()
            graph_replay_warning_emitted = False
            
            def _run_single_iteration():
                """Helper to run a single benchmark iteration and return timing."""
                nonlocal iteration_count, total_duration_ms, cuda_graph, cuda_graph_captured
                nonlocal graph_replay_warning_emitted, force_eval_warning_emitted
                
                # Clear L2 cache before each iteration (Triton best practice)
                # This ensures each iteration measures "cold cache" performance
                if l2_cache_buffer is not None:
                    l2_cache_buffer.zero_()
                    torch.cuda.synchronize(self.device)
                
                # Clear gradients (Triton best practice)
                for tensor in grad_tensors:
                    tensor.grad = None
                if prepare_timed_iteration is not None:
                    prepare_timed_iteration()
                
                # Start wall clock timer for cross-validation
                wall_start = time.perf_counter()
                
                # Record start event (non-blocking)
                if start_event is not None:
                    start_event.record(timing_stream)
                
                result = None
                
                # CUDA Graph mode (Triton-style best practice)
                # If enabled and already captured, replay the graph instead of running fn()
                if use_cuda_graph and cuda_graph_captured and cuda_graph is not None:
                    # Replay captured graph (much faster than re-running fn())
                    if graph_cheat_detector is not None:
                        graph_cheat_detector.start_replay()
                    cuda_graph.replay()
                else:
                    # Execute function under test with NVTX
                    with self._nvtx_range(range_name):
                        result = fn()

                if is_cuda and getattr(config, "force_synchronize", False):
                    torch.cuda.synchronize(self.device)
                
                # Record end event (non-blocking)
                if end_event is not None:
                    end_event.record(timing_stream)
                
                # The event waits for its own stream. Device synchronization also
                # waits for work issued on side streams of the selected device.
                if getattr(config, 'full_device_sync', True):
                    torch.cuda.synchronize(self.device)
                else:
                    end_event.synchronize()  # Only wait for this event's stream (faster but less safe)
                
                # Stop wall clock timer
                wall_end = time.perf_counter()
                wall_elapsed_ms = (wall_end - wall_start) * 1000
                wall_clock_times_ms.append(wall_elapsed_ms)
                
                if start_event is not None and end_event is not None:
                    elapsed_ms = start_event.elapsed_time(end_event)
                else:
                    elapsed_ms = wall_elapsed_ms
                if use_cuda_graph and cuda_graph_captured and cuda_graph is not None and graph_cheat_detector is not None:
                    try:
                        graph_cheat_detector.end_replay(elapsed_ms)
                    except Exception as exc:
                        if not graph_replay_warning_emitted:
                            _emit_harness_warning(
                                "Graph cheat detector replay finalization failed; graph-capture audit may be incomplete",
                                exc=exc,
                            )
                            graph_replay_warning_emitted = True
                if use_reported_time:
                    reported = getattr(benchmark_obj, "last_time_ms", None)
                    if reported is not None:
                        elapsed_ms = reported
                times_ms.append(elapsed_ms)
                result = self._finalize_timed_iteration(benchmark_obj, result, elapsed_ms, wall_elapsed_ms)
                
                # Check if function returned inference timing data (only if not graph replay)
                if result is not None and isinstance(result, dict):
                    if "ttft_times_ms" in result and isinstance(result["ttft_times_ms"], list):
                        ttft_times_ms.extend(result["ttft_times_ms"])
                    if "tpot_times_ms" in result and isinstance(result["tpot_times_ms"], list):
                        tpot_times_ms.extend(result["tpot_times_ms"])
                
                iteration_count += 1
                total_duration_ms += elapsed_ms
                
                # Force evaluation of lazy tensors after timing to prevent skipped compute
                if getattr(config, 'force_tensor_evaluation', True) and result is not None:
                    try:
                        tensors_to_force: Dict[str, Any] = {}
                        if isinstance(result, torch.Tensor):
                            tensors_to_force["result"] = result
                        elif isinstance(result, dict):
                            for k, v in result.items():
                                if isinstance(v, torch.Tensor):
                                    tensors_to_force[k] = v
                        if tensors_to_force:
                            force_tensor_evaluation(tensors_to_force)
                    except Exception as exc:
                        if not force_eval_warning_emitted:
                            _emit_harness_warning(
                                "Failed to force eager tensor evaluation after timing; lazy-evaluation protection may be incomplete",
                                exc=exc,
                            )
                            force_eval_warning_emitted = True
                return elapsed_ms, result
            
            def _capture_cuda_graph():
                """Capture the benchmark function as a CUDA graph for fast replay."""
                nonlocal cuda_graph, cuda_graph_captured, internal_stream_ids
                
                try:
                    # CUDA graphs must be captured on a non-default stream. Capturing on
                    # the default stream can leave RNG in an invalid state on failure.
                    graph_warmup_iters = getattr(config, 'cuda_graph_warmup_iters', 3)
                    capture_stream = torch.cuda.Stream(device=self.device)
                    internal_stream_ids.add(int(capture_stream.cuda_stream))
                    # Ensure capture stream sees prior work.
                    capture_stream.wait_stream(torch.cuda.current_stream(self.device))
                    for _ in range(graph_warmup_iters):
                        with torch.cuda.stream(capture_stream):
                            fn()
                        torch.cuda.synchronize(self.device)
                    
                    # Capture the CUDA graph
                    # Note: The benchmark function must be deterministic and have no CPU work
                    cuda_graph = torch.cuda.CUDAGraph()
                    
                    # Warm up before capture (ensures allocations are complete)
                    with torch.cuda.stream(capture_stream):
                        fn()
                    torch.cuda.synchronize(self.device)
                    
                    # Capture the graph
                    if graph_cheat_detector is not None:
                        graph_cheat_detector.start_capture()
                    with torch.cuda.graph(cuda_graph, stream=capture_stream):
                        fn()
                    if graph_cheat_detector is not None:
                        graph_cheat_detector.end_capture()
                    torch.cuda.synchronize(self.device)
                    
                    cuda_graph_captured = True
                except Exception as exc:
                    raise RuntimeError(f"Harness CUDA Graph capture failed: {exc}") from exc
            
            audit_streams_enabled = getattr(config, 'audit_stream_sync', True)
            pre_streams: List[int] = []
            declared_streams: List[Any] = []
            if audit_streams_enabled and hasattr(benchmark_obj, "get_custom_streams"):
                try:
                    streams = benchmark_obj.get_custom_streams()
                    if streams:
                        declared_streams = [streams] if isinstance(streams, torch.cuda.Stream) else list(streams)
                except Exception as exc:
                    raise RuntimeError(f"get_custom_streams() failed: {exc}")
            stream_auditor = None
            stream_context = audit_streams(self.device) if audit_streams_enabled else nullcontext()
            if audit_streams_enabled:
                pre_streams = get_active_streams(self.device, declared_streams)

            # Wrap timing loop with GC context to prevent GC interference
            with gc_context:
                with stream_context as stream_auditor:
                    if audit_streams_enabled and stream_auditor is not None:
                        for stream in declared_streams:
                            stream_auditor.record_stream_event(stream, operation="declared_stream")
                    # CUDA Graph capture (if enabled)
                    # Capture before starting timed iterations for graph replay mode
                    if use_cuda_graph:
                        _capture_cuda_graph()
                    
                    if use_adaptive:
                        # Stop on observed device time, not an extrapolation from
                        # the first (often much slower) launch. Respect both the
                        # requested sample minimum and the explicit safety cap.
                        while iteration_count < max_adaptive_iterations and (
                            iteration_count < target_iterations
                            or total_duration_ms < min_total_duration_ms
                        ):
                            _run_single_iteration()
                    else:
                        # Fixed iterations mode (original behavior)
                        for _ in range(config.iterations):
                            _run_single_iteration()
            
            # Stream audit check - verify all streams are properly synchronized
            # This detects the Locus/KernelBench stream timing vulnerability
            if audit_streams_enabled:
                post_streams = get_active_streams(self.device, declared_streams)
                sync_complete, sync_warning = check_stream_sync_completeness(pre_streams, post_streams)
                audit_ok = True
                audit_warnings: List[str] = []
                if stream_auditor is not None:
                    audit_ok, audit_warnings = stream_auditor.check_issues()
                    if audit_ok and not audit_warnings and LOGGER_AVAILABLE:
                        try:
                            info = stream_auditor.get_info()
                            logger.debug(
                                f"Stream audit passed (custom_streams={info.custom_streams_detected}, unsync_warning={info.unsync_warning})"
                            )
                        except Exception:
                            logger.debug("Stream audit passed")
                issues: List[str] = []
                if not sync_complete:
                    issues.append("Stream synchronization incomplete")
                if sync_warning:
                    issues.append(sync_warning)
                if stream_auditor is not None:
                    try:
                        info = stream_auditor.get_info()
                        declared_ids = set(post_streams)
                        if info.default_stream_id is not None:
                            declared_ids.add(info.default_stream_id)
                        if internal_stream_ids:
                            declared_ids.update(internal_stream_ids)
                        if getattr(benchmark_obj, "declare_all_streams", False):
                            declared_ids.update(info.stream_ids)
                        elif declared_streams:
                            # Only add explicitly declared streams when auto-declare is disabled
                            declared_ids.update({s.cuda_stream for s in declared_streams if hasattr(s, "cuda_stream")})
                        undeclared_streams = info.stream_ids - declared_ids
                        if undeclared_streams:
                            issues.append(
                                f"UNDECLARED STREAMS: {len(undeclared_streams)} stream(s) were created/used without being declared via get_custom_streams()."
                            )
                    except Exception as exc:
                        issues.append(f"Failed to inspect stream audit info: {exc}")
                if not audit_ok or audit_warnings:
                    issues.extend(audit_warnings)
                if issues:
                    raise RuntimeError(
                        "STREAM TIMING VIOLATION: " +
                        " | ".join(issues) +
                        " | All streams must be synchronized to avoid under-timing (see Locus/KernelBench 2025)."
                    )
            
            # Graph capture cheat detection: fail fast if capture vs replay looks suspicious
            if graph_cheat_detector is not None:
                ratio_thresh = getattr(config, 'graph_capture_cheat_ratio_threshold', 10.0)
                mem_thresh = getattr(config, 'graph_capture_memory_threshold_mb', 100.0)
                is_cheating, cheat_reason = graph_cheat_detector.check_for_cheat(
                    capture_replay_ratio_threshold=ratio_thresh,
                    memory_threshold_mb=mem_thresh,
                )
                if is_cheating:
                    raise RuntimeError(f"Graph capture cheat detected: {cheat_reason}")
                elif LOGGER_AVAILABLE:
                    try:
                        stats = graph_cheat_detector.get_stats()
                        logger.debug(f"Graph capture check passed (ratio<= {ratio_thresh}, mem<= {mem_thresh}MB): {stats}")
                    except Exception:
                        logger.debug("Graph capture check passed")
            
            # Cross-validate CUDA event timing vs wall clock timing
            # Flag anomalies where CUDA events report much less time than wall clock
            # (this could indicate timing manipulation or missing stream sync)
            timing_cross_validation_ratio = None
            if (
                timing_method == "cuda_event"
                and getattr(config, 'cross_validate_timing', True)
                and wall_clock_times_ms
                and times_ms
            ):
                cuda_median = sorted(times_ms)[len(times_ms) // 2]
                wall_median = sorted(wall_clock_times_ms)[len(wall_clock_times_ms) // 2]
                
                # Calculate the ratio for reporting
                timing_cross_validation_ratio = cuda_median / wall_median if wall_median > 0 else 1.0
                
                # Configurable threshold (default 0.5 = warn if CUDA < 50% of wall)
                threshold = getattr(config, 'timing_cross_validation_threshold', 0.5)
                
                if timing_cross_validation_ratio < threshold:
                    message = (
                        f"TIMING CROSS-VALIDATION FAILURE: CUDA event timing ({cuda_median:.3f}ms) "
                        f"is only {timing_cross_validation_ratio*100:.1f}% of wall clock timing ({wall_median:.3f}ms). "
                        f"This likely indicates timing manipulation or missing stream synchronization. "
                        f"Set full_device_sync=True and ensure all streams are synchronized."
                    )
                    if _is_chapter_or_labs_benchmark(benchmark_obj):
                        raise RuntimeError(message)
                    import warnings
                    warnings.warn(message, RuntimeWarning)
        else:
            # CPU: use high-resolution timer
            for _ in range(config.iterations):
                if prepare_timed_iteration is not None:
                    prepare_timed_iteration()
                start_time = time.perf_counter()
                with self._nvtx_range(range_name):
                    result = fn()
                end_time = time.perf_counter()
                elapsed_ms = (end_time - start_time) * 1000
                if use_reported_time:
                    reported = getattr(benchmark_obj, "last_time_ms", None)
                    if reported is not None:
                        elapsed_ms = reported
                times_ms.append(elapsed_ms)
                result = self._finalize_timed_iteration(benchmark_obj, result, elapsed_ms, elapsed_ms)
                
                # Check if function returned inference timing data
                if isinstance(result, dict):
                    if "ttft_times_ms" in result and isinstance(result["ttft_times_ms"], list):
                        ttft_times_ms.extend(result["ttft_times_ms"])
                    if "tpot_times_ms" in result and isinstance(result["tpot_times_ms"], list):
                        tpot_times_ms.extend(result["tpot_times_ms"])
                
                if getattr(config, 'force_tensor_evaluation', True) and result is not None:
                    try:
                        tensors_to_force: Dict[str, Any] = {}
                        if isinstance(result, torch.Tensor):
                            tensors_to_force["result"] = result
                        elif isinstance(result, dict):
                            for k, v in result.items():
                                if isinstance(v, torch.Tensor):
                                    tensors_to_force[k] = v
                        if tensors_to_force:
                            force_tensor_evaluation(tensors_to_force)
                    except Exception as exc:
                        if not force_eval_warning_emitted:
                            _emit_harness_warning(
                                "Failed to force eager tensor evaluation after timing; lazy-evaluation protection may be incomplete",
                                exc=exc,
                            )
                            force_eval_warning_emitted = True
        
        # Build inference timing data if collected
        if ttft_times_ms or tpot_times_ms:
            inference_timing_data = {
                "ttft_times_ms": ttft_times_ms,
                "tpot_times_ms": tpot_times_ms,
            }
        
        # Verify harness config wasn't modified during benchmark execution
        if config_snapshot is not None:
            unchanged, error_msg = config.verify_config_unchanged(config_snapshot)
            if not unchanged:
                raise RuntimeError(
                    f"BENCHMARK CONFIG MANIPULATION DETECTED: {error_msg}. "
                    "Benchmarks must not mutate harness configuration during execution. "
                    "Set enforce_config_immutability=False to disable this check (not recommended)."
                )

        # Detect RNG seed mutation during performance runs.
        expected_torch_seed = getattr(self, "_seed_info", {}).get("torch_seed")
        if expected_torch_seed is not None:
            current_seed = int(torch.initial_seed())
            if current_seed != expected_torch_seed:
                raise RuntimeError(
                    "Seed mutation detected during benchmark execution. "
                    f"Expected torch.initial_seed()={expected_torch_seed}, got {current_seed}. "
                    "Benchmarks MUST NOT reseed during setup/warmup/measurement; rely on harness-configured seeds."
                )
        if torch.cuda.is_available():
            expected_cuda_seed = getattr(self, "_seed_info", {}).get("cuda_seed")
            if expected_cuda_seed is not None:
                current_cuda_seed = int(torch.cuda.initial_seed())
                if current_cuda_seed != expected_cuda_seed:
                    raise RuntimeError(
                        "CUDA seed mutation detected during benchmark execution. "
                        f"Expected torch.cuda.initial_seed()={expected_cuda_seed}, got {current_cuda_seed}. "
                        "Benchmarks MUST NOT reseed during setup/warmup/measurement; rely on harness-configured seeds."
                    )
        
        # ===== VALIDITY PROTECTIONS (Post-benchmark) =====
        # Check backend precision policy for unexpected mutation
        if precision_policy_before is not None and getattr(config, 'monitor_backend_policy', True):
            precision_policy_after = capture_precision_policy_state()
            _, policy_warnings = check_precision_policy_consistency(
                precision_policy_before,
                precision_policy_after,
            )
            if policy_warnings:
                message = "BACKEND POLICY MUTATION DETECTED: " + " | ".join(policy_warnings)
                enforce_policy = bool(getattr(config, "enforce_backend_policy_immutability", True))
                if enforce_policy and (_is_chapter_or_labs_benchmark(benchmark_obj) if benchmark_obj else False):
                    raise RuntimeError(message)
                import warnings as warn_module
                warn_module.warn(message, RuntimeWarning)

        # Check GPU state consistency to detect throttling/thermal issues
        if gpu_state_before is not None and getattr(config, 'monitor_gpu_state', True):
            from core.harness.validity_checks import check_gpu_state_consistency
            gpu_state_after = capture_gpu_state(self.device.index or 0)
            is_consistent, gpu_warnings = check_gpu_state_consistency(gpu_state_before, gpu_state_after)
            
            if gpu_warnings:
                for warning in gpu_warnings:
                    import warnings as warn_module
                    warn_module.warn(f"GPU STATE WARNING: {warning}", RuntimeWarning)
        
        # Check memory allocation patterns for suspicious behavior
        if memory_tracker is not None:
            memory_tracker.stop()
            no_mem_issues, mem_warnings = memory_tracker.check_patterns()
            
            if mem_warnings:
                for warning in mem_warnings:
                    import warnings as warn_module
                    warn_module.warn(f"MEMORY TRACKING WARNING: {warning}", RuntimeWarning)

        # ===== OPT-IN GRAPHED TIMING SUPPLEMENT (env: AISP_BENCH_TIMING_MODE) =====
        # Reports a pure-GPU per-iteration figure ALONGSIDE the default frame-mode
        # numbers. times_ms (the comparable, banked metric) is never replaced; the
        # supplement runs only after every default-path protection above has
        # completed. With the env var unset this block is a no-op and the default
        # timing path is bit-for-bit identical.
        if timing_mode == "graphed":
            if not is_cuda:
                raise RuntimeError(
                    "AISP_BENCH_TIMING_MODE=graphed requires a CUDA device."
                )
            graphed_metrics = self._graphed_timing_supplement(fn, config, times_ms)
            if benchmark_obj is not None:
                setattr(benchmark_obj, "_aisp_graphed_timing_metrics", graphed_metrics)

        if getattr(benchmark_obj, "capture_spec", None) is not None:
            receipt = benchmark_obj.get_native_capture_receipt()
            if receipt is not None and (timed_repeats := receipt.get("timed_repeats")) is not None:
                times_ms = _ObservedTimings(
                    times_ms, sample_scope="block_mean", iterations_per_sample=timed_repeats,
                )
        return times_ms, inference_timing_data

    def _graphed_timing_supplement(
        self,
        fn: Callable,
        config: BenchmarkConfig,
        frame_times_ms: List[float],
    ) -> Dict[str, float]:
        """Opt-in (AISP_BENCH_TIMING_MODE=graphed) pure-GPU timing supplement.

        Captures ``capture_iters`` calls of ``benchmark_fn`` into ONE CUDA graph
        and times whole-graph replays with a single event bracket, dividing by
        the iteration count. This removes the per-iteration timing frame
        (drained-queue launch exposure, event-bracket floor, Python dispatch)
        from the measurement, yielding the pure-GPU per-iteration figure.

        Contract:
        - NEVER replaces the default frame-mode ``times_ms``; the default path
          (including all validity protections and verification hooks) has
          already completed by the time this runs. Both numbers are reported.
        - REFUSES LOUDLY if benchmark_fn cannot be graph-captured (dynamic
          shapes, host-side work, CPU-GPU syncs in the hot path). There is no
          silent eager fallback by design (B45 audit rule).
        """
        capture_iters = max(1, int(os.environ.get("AISP_BENCH_GRAPHED_CAPTURE_ITERS", "50")))
        replays = max(3, int(os.environ.get("AISP_BENCH_GRAPHED_REPLAYS", "30")))

        # Cold-L2 comparability: the default frame clears L2 before every timed
        # iteration. The warm graphed figure has no clears (iterations run
        # back-to-back), so for working sets that fit in L2 it measures
        # L2-resident performance. We therefore also build an interleaved
        # (clear+fn) graph plus a clears-only graph and report the difference
        # as the cold-L2 pure-GPU figure -- that is the number comparable to
        # the harness's cold-L2 timing contract.
        l2_buffer = None
        if getattr(config, "clear_l2_cache", False):
            from core.harness.l2_cache_utils import create_l2_flush_buffer
            l2_buffer = create_l2_flush_buffer(self.device)

        try:
            capture_stream = torch.cuda.Stream(device=self.device)
            capture_stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(capture_stream):
                for _ in range(3):
                    fn()
            torch.cuda.synchronize(self.device)
            graph_warm = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph_warm, stream=capture_stream):
                for _ in range(capture_iters):
                    fn()
            torch.cuda.synchronize(self.device)
            graph_cold = None
            graph_clears = None
            if l2_buffer is not None:
                graph_cold = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph_cold, stream=capture_stream):
                    for _ in range(capture_iters):
                        l2_buffer.zero_()
                        fn()
                torch.cuda.synchronize(self.device)
                graph_clears = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph_clears, stream=capture_stream):
                    for _ in range(capture_iters):
                        l2_buffer.zero_()
                torch.cuda.synchronize(self.device)
        except Exception as exc:
            raise RuntimeError(
                "AISP_BENCH_TIMING_MODE=graphed: CUDA graph capture of benchmark_fn FAILED -- "
                "this benchmark cannot be measured in graphed mode (dynamic shapes, host-side "
                "work, or CPU-GPU syncs in the hot path). No eager fallback by design; unset "
                f"AISP_BENCH_TIMING_MODE to use the default frame-mode timing. Cause: {exc!r}"
            ) from exc

        # Capture-fidelity audit (B45 rule, hardened): a kernel launched on the
        # legacy default stream inside benchmark_fn is silently DROPPED from a
        # side-stream capture (measured on labs/training_hotpath: the fused
        # reduction kernel vanished; replay timed only the fill kernel). Compare
        # per-iteration kernel-launch counts between one eager call and one
        # graph replay; refuse loudly on mismatch instead of reporting a number
        # that times a subset of the workload.
        def _kernel_signature(run_once: Callable[[], Any]) -> Tuple[int, float]:
            from core.profiling.torch_profiler_compat import (
                prepare_torch_cuda_profiler,
            )
            from torch.profiler import ProfilerActivity
            from torch.profiler import profile as torch_profile
            torch.cuda.synchronize(self.device)
            prepare_torch_cuda_profiler(cuda_profile_requested=True)
            with torch_profile(activities=[ProfilerActivity.CUDA]) as prof:
                run_once()
                torch.cuda.synchronize(self.device)
            count = 0
            total_us = 0.0
            for evt in prof.key_averages():
                device_time = float(getattr(evt, "self_device_time_total", 0.0) or 0.0)
                if device_time > 0.0:
                    count += int(evt.count)
                    total_us += device_time
            return count, total_us / 1000.0

        eager_kernel_count, eager_kernel_ms = _kernel_signature(fn)
        replay_kernel_count, _ = _kernel_signature(graph_warm.replay)
        if eager_kernel_count <= 0:
            raise RuntimeError(
                "AISP_BENCH_TIMING_MODE=graphed: benchmark_fn launches no CUDA kernels; "
                "graphed timing is meaningless for this benchmark. No fallback by design."
            )
        if replay_kernel_count != eager_kernel_count * capture_iters:
            raise RuntimeError(
                "AISP_BENCH_TIMING_MODE=graphed: CAPTURE-FIDELITY VIOLATION -- one eager "
                f"benchmark_fn() launches {eager_kernel_count} kernel(s), but the captured "
                f"{capture_iters}-iteration graph replays {replay_kernel_count} "
                f"(expected {eager_kernel_count * capture_iters}). Kernels were dropped or "
                "duplicated during capture (typical cause: a raw <<<...>>> launch on the "
                "legacy default stream instead of at::cuda::getCurrentCUDAStream(), which a "
                "side-stream capture silently skips). Refusing to report a graphed number "
                "that does not time the full workload; no eager fallback by design."
            )

        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

        def _time_graph_per_iter(graph: "torch.cuda.CUDAGraph") -> List[float]:
            samples: List[float] = []
            for _ in range(replays):
                torch.cuda.synchronize(self.device)
                start_event.record()
                graph.replay()
                end_event.record()
                torch.cuda.synchronize(self.device)
                samples.append(start_event.elapsed_time(end_event) / capture_iters)
            return samples

        warm_per_iter_ms = _time_graph_per_iter(graph_warm)
        warm_median = statistics.median(warm_per_iter_ms)
        cold_median: Optional[float] = None
        if graph_cold is not None and graph_clears is not None:
            cold_per_iter_ms = _time_graph_per_iter(graph_cold)
            clears_per_iter_ms = _time_graph_per_iter(graph_clears)
            cold_median = statistics.median(cold_per_iter_ms) - statistics.median(clears_per_iter_ms)

        # Restore benchmark state with one eager call on the default stream so
        # tensors the benchmark exposes for verification reference ordinary
        # allocator memory, NOT the graphs' private pools (those are freed when
        # the graph objects die, which would corrupt the verification payload).
        fn()
        torch.cuda.synchronize(self.device)

        frame_median = statistics.median(frame_times_ms) if frame_times_ms else float("nan")
        graphed_median = cold_median if cold_median is not None else warm_median
        metrics = {
            "graphed_iter_ms_median": graphed_median,
            "graphed_warm_iter_ms_median": warm_median,
            "graphed_warm_iter_ms_min": min(warm_per_iter_ms),
            "graphed_capture_iters": float(capture_iters),
            "graphed_replays": float(replays),
            "graphed_eager_kernel_count": float(eager_kernel_count),
            "graphed_eager_kernel_ms": eager_kernel_ms,
            "frame_iter_ms_median": frame_median,
            "frame_overhead_ms_median": frame_median - graphed_median,
        }
        if cold_median is not None:
            metrics["graphed_cold_iter_ms_median"] = cold_median
        message = (
            "AISP_BENCH_TIMING_MODE=graphed supplement: "
            f"frame-mode median {frame_median * 1000:.2f} us/iter vs "
            f"graphed pure-GPU median {graphed_median * 1000:.2f} us/iter "
            f"({'cold-L2' if cold_median is not None else 'warm-L2'}; "
            f"warm-L2 {warm_median * 1000:.2f} us/iter; "
            f"frame overhead {(frame_median - graphed_median) * 1000:.2f} us/iter; "
            f"{capture_iters} iters/graph x {replays} replays). "
            "Frame-mode numbers remain the comparable metric."
        )
        print(f"[harness] {message}", flush=True)
        if LOGGER_AVAILABLE:
            logger.info(message)
        return metrics

    def _warmup(self, fn: Callable, warmup_iterations: int, config: Optional[BenchmarkConfig] = None) -> None:
        """Perform warmup iterations.
        
        Args:
            fn: The function to warm up
            warmup_iterations: Number of warmup iterations
            config: Optional benchmark config for isolation settings
        """
        is_cuda = self.device.type == "cuda"
        range_name = getattr(fn, "__name__", "warmup")
        for _ in range(warmup_iterations):
            with self._nvtx_range(f"{range_name}_warmup"):
                fn()
            if is_cuda and config and getattr(config, "force_synchronize", False):
                torch.cuda.synchronize(self.device)
        if is_cuda:
            torch.cuda.synchronize(self.device)
            
            # Warmup buffer isolation: Clear L2 cache after warmup (Triton best practice)
            # This prevents warmup from pre-populating caches that artificially
            # speed up measurement iterations.
            # Buffer size is dynamically determined based on GPU architecture:
            # - Blackwell (B100/B200): 96MB L2
            # - Hopper (H100/H200): 50MB L2  
            # - Ampere (A100): 40MB L2
            # See core/harness/l2_cache_utils.py for details
            isolate = getattr(config, 'isolate_warmup_cache', True) if config else True
            if isolate:
                from core.harness.l2_cache_utils import flush_l2_cache
                flush_l2_cache(self.device)
                # Force garbage collection
                import gc
                gc.collect()
                torch.cuda.empty_cache()
    
    def _compute_percentiles(self, values: List[float], percentiles: List[float]) -> Dict[float, float]:
        """Compute percentiles for a list of values.
        
        Args:
            values: List of numeric values
            percentiles: List of percentile values (e.g., [50.0, 90.0, 95.0, 99.0])
            
        Returns:
            Dictionary mapping percentile to value
        """
        if not values:
            return {}
        
        # Ensure percentiles is a list
        if percentiles is None:
            percentiles = [25, 50, 75, 99]
        
        sorted_values = sorted(values)
        n = len(sorted_values)
        percentiles_dict = {}
        
        for p in percentiles:
            idx = int((p / 100.0) * (n - 1))
            idx = min(idx, n - 1)
            percentiles_dict[p] = sorted_values[idx]
        
        return percentiles_dict
    
    def _capture_inference_timing(
        self,
        ttft_times_ms: List[float],
        tpot_times_ms: List[float],
        config: BenchmarkConfig
    ) -> Optional[InferenceTimingStats]:
        """Capture inference timing statistics from raw TTFT and TPOT measurements.
        
        Args:
            ttft_times_ms: List of TTFT measurements (one per request) in milliseconds
            tpot_times_ms: List of TPOT measurements (one per token) in milliseconds
            config: BenchmarkConfig for percentile configuration
            
        Returns:
            InferenceTimingStats object or None if no data
        """
        if not ttft_times_ms or not tpot_times_ms:
            return None
        
        # Compute TTFT percentiles - ensure percentiles is a list
        percentiles = config.percentiles if config.percentiles is not None else [25, 50, 75, 99]
        ttft_percentiles = self._compute_percentiles(ttft_times_ms, percentiles)
        ttft_p50 = ttft_percentiles.get(50.0) or statistics.median(ttft_times_ms)
        ttft_p90 = ttft_percentiles.get(90.0)
        ttft_p95 = ttft_percentiles.get(95.0)
        ttft_p99 = ttft_percentiles.get(99.0)
        
        # Compute TPOT percentiles
        tpot_percentiles = self._compute_percentiles(tpot_times_ms, percentiles)
        tpot_p50 = tpot_percentiles.get(50.0) or statistics.median(tpot_times_ms)
        tpot_p90 = tpot_percentiles.get(90.0)
        tpot_p95 = tpot_percentiles.get(95.0)
        tpot_p99 = tpot_percentiles.get(99.0)
        
        # Count requests and tokens
        num_requests = len(ttft_times_ms)
        total_tokens_generated = len(tpot_times_ms)
        
        return InferenceTimingStats(
            ttft_mean_ms=statistics.mean(ttft_times_ms),
            ttft_p50_ms=ttft_p50,
            ttft_p90_ms=ttft_p90,
            ttft_p95_ms=ttft_p95,
            ttft_p99_ms=ttft_p99,
            ttft_percentiles=ttft_percentiles,
            tpot_mean_ms=statistics.mean(tpot_times_ms),
            tpot_p50_ms=tpot_p50,
            tpot_p90_ms=tpot_p90,
            tpot_p95_ms=tpot_p95,
            tpot_p99_ms=tpot_p99,
            tpot_percentiles=tpot_percentiles,
            num_requests=num_requests,
            total_tokens_generated=total_tokens_generated,
            raw_ttft_times_ms=ttft_times_ms,
            raw_tpot_times_ms=tpot_times_ms,
            schemaVersion="1.0",
        )
    
    def _compute_stats(
        self, times_ms: List[float], config: BenchmarkConfig
    ) -> PydanticBenchmarkResult:
        """Compute statistical measures and return Pydantic BenchmarkResult."""
        if not times_ms:
            raise ValueError("No timing data collected")
        
        # Every observation is evidence. Reject a corrupt sample instead of
        # silently dropping it and reporting statistics for a different run.
        valid_times_ms: List[float] = []
        for index, item in enumerate(times_ms):
            samples = item if isinstance(item, list) else [item]
            for nested_index, sample in enumerate(samples):
                location = f"{index}[{nested_index}]" if isinstance(item, list) else str(index)
                if isinstance(sample, bool) or not isinstance(sample, (int, float)):
                    raise ValueError(
                        f"Invalid timing sample at index {location}: expected a numeric value"
                    )
                value = float(sample)
                if not math.isfinite(value) or value < 0:
                    raise ValueError(
                        f"Invalid timing sample at index {location}: timing values must be finite and nonnegative"
                    )
                valid_times_ms.append(value)
        
        if not valid_times_ms:
            raise ValueError(f"No valid timing data collected. Original times_ms had {len(times_ms)} entries, but none were valid numbers.")
        
        sorted_times = sorted(valid_times_ms)
        n = len(sorted_times)
        
        # Compute percentiles - ensure percentiles is a list
        sample_scope = getattr(times_ms, "sample_scope", None)
        process_wall = sample_scope == "process_wall"
        warmup_iterations = 0 if process_wall else config.warmup
        if sample_scope == "rank0_iteration_mean":
            warmup_iterations = None
        percentiles = [] if process_wall else (config.percentiles if config.percentiles is not None else [25, 50, 75, 99])
        percentiles_dict = {}
        for p in percentiles:
            idx = int((p / 100.0) * (n - 1))
            idx = min(idx, n - 1)
            percentiles_dict[p] = sorted_times[idx]
        
        # Extract p50/p90/p95/p99 from percentiles
        p50 = None if process_wall else (percentiles_dict.get(50.0) or statistics.median(valid_times_ms))
        p90 = percentiles_dict.get(90.0)
        p95 = percentiles_dict.get(95.0)
        p99 = percentiles_dict.get(99.0)
        
        timing = TimingStats(
            mean_ms=statistics.mean(valid_times_ms),
            median_ms=statistics.median(valid_times_ms),
            std_ms=statistics.stdev(valid_times_ms) if n > 1 else 0.0,
            min_ms=min(valid_times_ms),
            max_ms=max(valid_times_ms),
            p50_ms=p50,
            p90_ms=p90,
            p95_ms=p95,
            p99_ms=p99,
            percentiles=percentiles_dict,
            iterations=n,
            warmup_iterations=warmup_iterations,
            raw_times_ms=valid_times_ms,  # Store cleaned data, not original
            sample_scope=sample_scope,
            iterations_per_sample=getattr(times_ms, "iterations_per_sample", None),
            schemaVersion="1.0",
        )
        return self._result_from_timing(timing, config)

    def _result_from_timing(
        self, timing: TimingStats, config: BenchmarkConfig
    ) -> PydanticBenchmarkResult:
        """Wrap reported timing without inventing missing samples or percentiles."""
        device_index = None
        if torch.cuda.is_available():
            device_index = self.device.index if getattr(self.device, "index", None) is not None else torch.cuda.current_device()
        gpu_metrics = query_gpu_telemetry(device_index=device_index)

        result = PydanticBenchmarkResult(
            timing=timing,
            inference_timing=None,
            memory=None,
            artifacts=None,
            profiler_metrics=None,
            errors=[],
            validation_status=None,
            validation_message=None,
            benchmark_name=None,
            device=str(self.device),
            mode=self.mode.value,
            timeout_stage=None,
            timeout_duration_seconds=None,
            timeout_limit_seconds=None,
            gpu_metrics=gpu_metrics,
            seeds=copy.deepcopy(getattr(self, "_seed_info", None)),
            schemaVersion="1.0",
        )
        self._annotate_launch_metadata(result, config)
        return result

    @staticmethod
    def _validate_timing_summary(timing: TimingStats) -> None:
        """Reject unusable summary-only child results without inventing samples."""
        warmup_iterations = timing.warmup_iterations
        if timing.iterations <= 0 or (warmup_iterations is not None and warmup_iterations < 0):
            raise ValueError("Invalid timing summary: iteration counts must describe an executed run")
        for name in ("mean_ms", "median_ms", "std_ms", "min_ms", "max_ms"):
            value = getattr(timing, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid timing summary: {name} must be finite and nonnegative")
        if not timing.min_ms <= timing.mean_ms <= timing.max_ms:
            raise ValueError("Invalid timing summary: mean_ms must be within min_ms/max_ms")
        if not timing.min_ms <= timing.median_ms <= timing.max_ms:
            raise ValueError("Invalid timing summary: median_ms must be within min_ms/max_ms")
        for percentile, value in timing.percentiles.items():
            if not math.isfinite(percentile) or not 0 <= percentile <= 100:
                raise ValueError("Invalid timing summary: percentile must be between 0 and 100")
            if not math.isfinite(value) or not timing.min_ms <= value <= timing.max_ms:
                raise ValueError("Invalid timing summary: percentile value must be within min_ms/max_ms")
        for name in ("p50_ms", "p90_ms", "p95_ms", "p99_ms"):
            value = getattr(timing, name)
            if value is not None and (not math.isfinite(value) or not timing.min_ms <= value <= timing.max_ms):
                raise ValueError(f"Invalid timing summary: {name} must be within min_ms/max_ms")

    def _resolve_workload_metadata(self, benchmark: BaseBenchmark) -> Optional[WorkloadMetadata]:
        """Resolve workload metadata declared by the benchmark (if any)."""
        metadata: Optional[WorkloadMetadata] = None
        getter = getattr(benchmark, "get_workload_metadata", None)
        if callable(getter):
            try:
                metadata = getter()
            except Exception as exc:  # pragma: no cover - defensive
                if LOGGER_AVAILABLE:
                    logger.debug(f"get_workload_metadata() raised: {exc}")
        if metadata is None:
            candidate = getattr(benchmark, "workload_metadata", None)
            if isinstance(candidate, WorkloadMetadata):
                metadata = candidate
        if metadata is None:
            metadata = self._infer_workload_metadata_from_attributes(benchmark)
        return metadata

    def _resolve_custom_metrics(self, benchmark: BaseBenchmark) -> Optional[Dict[str, float]]:
        """Resolve benchmark-specific custom metrics if provided."""
        numeric_metrics: Dict[str, float] = {}
        getter = getattr(benchmark, "get_custom_metrics", None)
        if callable(getter):
            try:
                metrics = getter()
                if isinstance(metrics, dict) and metrics:
                    for key, value in metrics.items():
                        if isinstance(value, bool):
                            numeric_metrics[key] = float(value)
                        elif isinstance(value, (int, float)):
                            numeric_metrics[key] = float(value)
            except Exception as exc:  # pragma: no cover - defensive
                if LOGGER_AVAILABLE:
                    logger.debug(f"get_custom_metrics() raised: {exc}")
        # Opt-in graphed timing supplement metrics (AISP_BENCH_TIMING_MODE=graphed).
        # The attribute exists only when the supplement ran; the default path is
        # unaffected when the env var is unset.
        graphed_metrics = getattr(benchmark, "_aisp_graphed_timing_metrics", None)
        if isinstance(graphed_metrics, dict):
            for key, value in graphed_metrics.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    numeric_metrics.setdefault(str(key), float(value))
        return numeric_metrics or None

    def _resolve_story_metadata(self, benchmark: BaseBenchmark) -> Optional[Dict[str, Any]]:
        """Resolve benchmark story metadata if provided."""
        getter = getattr(benchmark, "get_story_metadata", None)
        if callable(getter):
            try:
                payload = getter()
                if isinstance(payload, dict) and payload:
                    return copy.deepcopy(payload)
            except Exception as exc:  # pragma: no cover - defensive
                if LOGGER_AVAILABLE:
                    logger.debug(f"get_story_metadata() raised: {exc}")
        return None

    def _infer_workload_metadata_from_attributes(self, benchmark: BaseBenchmark) -> Optional[WorkloadMetadata]:
        """Workload inference is disabled; benchmarks must register explicitly."""
        return None

    def _compute_throughput_stats(
        self,
        timing: Optional[TimingStats],
        workload: Optional[WorkloadMetadata],
    ) -> Optional[ThroughputStats]:
        """Convert timing + workload metadata into throughput statistics."""
        if timing is None or timing.mean_ms <= 0:
            return None
        mean_seconds = timing.mean_ms / 1000.0
        requests_per_iteration = 1.0
        tokens_per_iteration = None
        samples_per_iteration = None
        bytes_per_iteration = None
        custom_units_per_iteration = None
        custom_unit_name = None
        goodput = None
        
        if workload is not None:
            if workload.requests_per_iteration is not None:
                requests_per_iteration = max(float(workload.requests_per_iteration), 0.0)
            if workload.tokens_per_iteration is not None:
                tokens_per_iteration = float(workload.tokens_per_iteration)
            if workload.samples_per_iteration is not None:
                samples_per_iteration = float(workload.samples_per_iteration)
            if workload.bytes_per_iteration is not None:
                bytes_per_iteration = float(workload.bytes_per_iteration)
            if workload.custom_units_per_iteration is not None:
                custom_units_per_iteration = float(workload.custom_units_per_iteration)
            custom_unit_name = workload.custom_unit_name
            goodput = workload.goodput
        
        requests_per_s = requests_per_iteration / mean_seconds if mean_seconds > 0 else None
        tokens_per_s = (
            tokens_per_iteration / mean_seconds if tokens_per_iteration is not None and mean_seconds > 0 else None
        )
        samples_per_s = (
            samples_per_iteration / mean_seconds if samples_per_iteration is not None and mean_seconds > 0 else None
        )
        bytes_per_s = (
            bytes_per_iteration / mean_seconds if bytes_per_iteration is not None and mean_seconds > 0 else None
        )
        custom_unit_per_s = (
            custom_units_per_iteration / mean_seconds
            if custom_units_per_iteration is not None and mean_seconds > 0
            else None
        )
        
        return ThroughputStats(
            requests_per_s=requests_per_s,
            tokens_per_s=tokens_per_s,
            samples_per_s=samples_per_s,
            bytes_per_s=bytes_per_s,
            custom_unit_per_s=custom_unit_per_s,
            custom_unit_name=custom_unit_name,
            latency_ms=timing.mean_ms,
            goodput=goodput,
        )

    def _attach_throughput_metrics(self, result: PydanticBenchmarkResult, benchmark: BaseBenchmark) -> None:
        """Attach throughput metrics to the benchmark result when possible."""
        workload = self._resolve_workload_metadata(benchmark)
        throughput_stats = self._compute_throughput_stats(result.timing, workload)
        if throughput_stats:
            result.throughput = throughput_stats


def compare_benchmarks(
    baseline: BaseBenchmark,
    optimized: BaseBenchmark,
    harness: Optional[BenchmarkHarness] = None,
    name: str = "Comparison",
    regression_threshold_pct: float = 5.0
) -> Dict[str, Any]:
    """Compare baseline vs optimized benchmarks and return metrics.
    
    Args:
        baseline: Baseline benchmark instance
        optimized: Optimized benchmark instance
        harness: BenchmarkHarness instance (creates new if None)
        name: Name for the comparison
        regression_threshold_pct: Percentage degradation to consider a regression (default: 5%)
        
    Returns:
        Dictionary with comparison metrics including regression detection
    """
    from core.benchmark.verified_comparison import (
        compare_verified_benchmark_runs, require_comparison_available,
    )

    require_comparison_available(baseline, optimized)
    if harness is None:
        harness = BenchmarkHarness()

    baseline_run = harness.benchmark_with_manifest(baseline, capture_input_hashes=True)
    optimized_run = harness.benchmark_with_manifest(optimized, capture_input_hashes=True)
    return compare_verified_benchmark_runs(
        baseline, optimized, baseline_run, optimized_run,
        name=name, regression_threshold_pct=regression_threshold_pct,
    )


def benchmark_main(
    get_benchmark_fn: Callable[[], 'BaseBenchmark'],
    iterations: int = 10,
    warmup: int = 5,
    name: Optional[str] = None,
    force_sync: Optional[bool] = None,
) -> None:
    """Safe helper for standalone scripts that need to run a benchmark factory.
    
    This function avoids CUDA initialization issues by NOT calling get_benchmark_fn()
    in the parent process when using subprocess mode. Instead, it:
    1. Checks if subprocess mode would be used
    2. If so, runs the benchmark directly without harness subprocess (single process)
    3. If not, uses the harness normally
    
    Usage in standalone scripts:
        if __name__ == "__main__":
            from core.harness.benchmark_harness import benchmark_main
            benchmark_main(get_benchmark)

    Discovery, compare.py, and ``cli.aisp bench run`` only require
    ``get_benchmark()``. Harness-discoverable benchmark modules should expose the
    factory and avoid defining ``__main__`` blocks so the supported execution
    path stays consistent across the repo.
    
    This prevents the common mistake of:
        if __name__ == "__main__":
            bench = get_benchmark()  # <-- This initializes CUDA!
            harness = BenchmarkHarness(...)
            harness.benchmark(bench)  # <-- Subprocess inherits corrupted CUDA
    
    Args:
        get_benchmark_fn: Callable that returns a benchmark instance
        iterations: Number of timed iterations
        warmup: Number of warmup iterations
        name: Optional name for output
        force_sync: If True, synchronize the whole device after each iteration.
            If None, honors CLI flags/env, otherwise defaults to True for ad-hoc
            runs (unless explicitly disabled).
    """
    # Run directly without harness to avoid CUDA subprocess issues
        # The harness subprocess mode is designed for run_benchmarks.py
    # which properly manages CUDA context by spawning fresh subprocesses
    
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=None)
    sync_group = parser.add_mutually_exclusive_group()
    sync_group.add_argument("--force-sync", action="store_true", default=None)
    sync_group.add_argument("--no-force-sync", action="store_true", default=None)
    cli_args, _ = parser.parse_known_args()

    if cli_args.iterations is not None:
        iterations = cli_args.iterations
    if cli_args.warmup is not None:
        warmup = cli_args.warmup

    if force_sync is None:
        if cli_args.force_sync:
            force_sync = True
        elif cli_args.no_force_sync:
            force_sync = False

    if force_sync is None:
        env_force_sync = os.getenv("AISP_FORCE_SYNC", "").strip().lower()
        if env_force_sync:
            if env_force_sync in {"1", "true", "yes", "on"}:
                force_sync = True
            elif env_force_sync in {"0", "false", "no", "off"}:
                force_sync = False
        if force_sync is None:
            force_sync = True
            warn_msg = (
                "WARNING: ad-hoc benchmark_main run detected; enabling device-wide "
                "synchronize after each iteration. Use --no-force-sync (or "
                "AISP_FORCE_SYNC=0) to disable."
            )
            print(warn_msg, file=sys.stderr)
            warnings.warn(warn_msg, RuntimeWarning, stacklevel=1)

    benchmark = get_benchmark_fn()
    bench_name = name or getattr(benchmark, 'name', None) or benchmark.__class__.__name__
    
    benchmark.setup()
    times_ms: List[float] = []
    try:
        device = torch.device(benchmark.device)
        is_cuda = device.type == "cuda"
        if is_cuda:
            torch.cuda.synchronize(device)
        for _ in range(warmup):
            benchmark.benchmark_fn()
            if is_cuda:
                torch.cuda.synchronize(device)

        use_reported_time = bool(getattr(benchmark, "use_reported_time", False))
        prepare = getattr(benchmark, "prepare_timed_iteration", None)
        start_event = torch.cuda.Event(enable_timing=True) if is_cuda else None
        end_event = torch.cuda.Event(enable_timing=True) if is_cuda else None
        stream = torch.cuda.current_stream(device) if is_cuda else None

        for _ in range(iterations):
            if callable(prepare):
                prepare()
            wall_start = time.perf_counter()
            if start_event is not None:
                start_event.record(stream)
            result = benchmark.benchmark_fn()
            if is_cuda and force_sync:
                torch.cuda.synchronize(device)
            if end_event is not None:
                end_event.record(stream)
                end_event.synchronize()
            wall_ms = (time.perf_counter() - wall_start) * 1000
            elapsed_ms = (
                start_event.elapsed_time(end_event)
                if start_event is not None and end_event is not None
                else wall_ms
            )
            if use_reported_time:
                reported = getattr(benchmark, "last_time_ms", None)
                if reported is not None:
                    elapsed_ms = reported
            BenchmarkHarness._finalize_timed_iteration(benchmark, result, elapsed_ms, wall_ms)
            times_ms.append(elapsed_ms)
    finally:
        benchmark.teardown()
    
    # Report results
    mean = sum(times_ms) / len(times_ms) if times_ms else 0.0
    std = (sum((t - mean) ** 2 for t in times_ms) / len(times_ms)) ** 0.5 if len(times_ms) > 1 else 0.0
    min_t = min(times_ms) if times_ms else 0.0
    max_t = max(times_ms) if times_ms else 0.0
    
    print(f"\n{bench_name}: {mean:.3f} ms/iter (std={std:.3f}, min={min_t:.3f}, max={max_t:.3f})")
