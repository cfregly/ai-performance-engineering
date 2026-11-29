#!/usr/bin/env python3
import json
import os
import signal
import socket
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Dict, Any

if __package__ in {None, ""}:
    _repo_root = Path(__file__).resolve().parents[2]
    _env = os.environ.copy()
    _pythonpath = _env.get("PYTHONPATH")
    _env["PYTHONPATH"] = str(_repo_root) if not _pythonpath else os.pathsep.join([str(_repo_root), _pythonpath])
    os.execvpe(
        sys.executable,
        [sys.executable, "-m", "cluster.scripts.nccl_lock_wrapper", *sys.argv[1:]],
        _env,
    )

from core.common.device_utils import resolve_local_rank
from core.harness.benchmark_harness import (  # type: ignore
    lock_gpu_clocks,
    ramp_gpu_clocks,
    _resolve_physical_device_index,
)
from core.utils.logger import setup_logging, get_logger
from core.utils.cooperative_subprocess import (
    PROCESS_QUIT_SIGNALS,
    PROCESS_TERMINATION_SIGNALS,
    CooperativeProcessInterrupted,
    run_cooperative_process,
)
from core.utils.exception_notes import exception_notes

from cluster.scripts.process_group_custody import (
    CLOCK_CUSTODY_SIGNALS,
    ClockSignalOwner,
    drain_owned_process_group,
    finalize_clock_custody_streams,
    normalize_subprocess_returncode,
    run_clock_custody_entrypoint,
)


def _get_env_int(key: str, default: int) -> int:
    val = os.environ.get(key)
    if val is None:
        return default
    try:
        return int(val)
    except ValueError:
        return default


def _env_bool(key: str, default: bool = False) -> bool:
    val = os.environ.get(key)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "y", "on"}


def _app_clock_snapshot(device_index: int) -> Dict[str, Any]:
    try:
        import pynvml
    except ImportError as exc:
        return {"error": f"pynvml import failed: {exc}"}
    try:
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        app_sm = int(pynvml.nvmlDeviceGetApplicationsClock(handle, pynvml.NVML_CLOCK_SM))
        app_mem = int(pynvml.nvmlDeviceGetApplicationsClock(handle, pynvml.NVML_CLOCK_MEM))
        cur_sm = int(pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM))
        cur_mem = int(pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_MEM))
        return {
            "applications_sm_mhz": app_sm,
            "applications_mem_mhz": app_mem,
            "current_sm_mhz": cur_sm,
            "current_mem_mhz": cur_mem,
        }
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass


def _termination_signal(error: SystemExit) -> signal.Signals | None:
    """Return the termination signal encoded by a cleanup-safe exit."""
    if not isinstance(error.code, int):
        return None
    try:
        received = signal.Signals(error.code - 128)
    except ValueError:
        return None
    return received if received in CLOCK_CUSTODY_SIGNALS else None


def _run_rank(cmd: list[str], *, world_rank: int, local_rank: int, ramp_requested: bool) -> int:
    restore_started = None
    custody_error = False
    completed = None
    command_started = False
    lock_unavailable = False
    pending_error: Exception | None = None
    group_receipt = {
        "process_group_id": None,
        "status": "not_started",
        "survivors_after_direct_child": [],
    }

    def _record_acquisition_signal(_signum: signal.Signals) -> None:
        nonlocal restore_started
        if restore_started is None:
            restore_started = time.monotonic()

    def _record_owned_signal(receipt: Dict[str, Any], received: signal.Signals) -> None:
        preserve_error = receipt.get("outcome") == "error"
        receipt["cancellation"] = {
            "signal": received.name,
            "received_signal": received.name,
            "process_group_id": group_receipt.get("process_group_id"),
            "status": "cleanup_completed" if command_started else "not_started",
            "repeated_interrupts": 0,
            "signal_forwarded": False,
        }
        if not preserve_error:
            receipt["outcome"] = (
                "interrupted_after_command" if command_started else "interrupted_before_command"
            )
            receipt["returncode"] = 128 + received

    with ClockSignalOwner(_record_acquisition_signal) as signal_owner:
        def _record_process_state(state: str, details: Dict[str, Any]) -> None:
            nonlocal command_started
            signal_owner.record_child_state(state, details)
            if state == "started":
                command_started = True

        try:
            stack = ExitStack()
            try:
                theoretical_tflops, theoretical_mem_gbps = stack.enter_context(
                    lock_gpu_clocks(device=local_rank)
                )
                lock_meta = {
                    "locked": bool(theoretical_tflops) or bool(theoretical_mem_gbps),
                    "theoretical_tflops_fp16": theoretical_tflops,
                    "theoretical_mem_gbps": theoretical_mem_gbps,
                }
                physical_index = _resolve_physical_device_index(local_rank)
                payload = {
                    "global_rank": world_rank,
                    "local_rank": local_rank,
                    "node": socket.gethostname(),
                    "physical_gpu": physical_index,
                    "lock": lock_meta,
                    "clocks": _app_clock_snapshot(physical_index),
                }
                print(f"APP_CLOCKS {json.dumps(payload, sort_keys=True)}", flush=True)

                logger = get_logger("nccl_lock_wrapper")
                if not lock_meta["locked"]:
                    logger.error(
                        "Clock lock required but lock_gpu_clocks did not lock clocks; aborting."
                    )
                    lock_unavailable = True
                else:
                    signal_owner.acquisition_complete()
                    # Ramp the GPU before nccl-tests starts measuring.
                    if ramp_requested:
                        try:
                            ramp_gpu_clocks(device=local_rank)
                        except Exception as exc:
                            logger.warning("ramp_gpu_clocks failed (continuing): %s", exc)

                    try:
                        completed = run_cooperative_process(
                            cmd,
                            capture_output=False,
                            cancellation_signal=None,
                            signal_forward_map={
                                signum: signal.SIGTERM for signum in PROCESS_QUIT_SIGNALS
                            },
                            interrupt_signals=(
                                signal.SIGINT,
                                *PROCESS_TERMINATION_SIGNALS,
                                *PROCESS_QUIT_SIGNALS,
                            ),
                            state_callback=_record_process_state,
                        )
                    except CooperativeProcessInterrupted as interrupted:
                        completed = interrupted.result
                        group_receipt, _ = drain_owned_process_group(completed)
                        raise
                    else:
                        group_receipt, custody_error = drain_owned_process_group(completed)
            finally:
                signal_owner.acquisition_complete()
                if restore_started is None:
                    restore_started = time.monotonic()
                stack.__exit__(*sys.exc_info())
        except CooperativeProcessInterrupted as interrupted:
            completed = interrupted.result
            cancellation = completed["cancellation"]
            receipt = {
                "cancellation": cancellation,
                "cleanup_diagnostics": exception_notes(interrupted),
                "outcome": (
                    "interrupted_before_command"
                    if interrupted.result.get("execution", {}).get("launch_skipped")
                    else "command_interrupted"
                ),
                "returncode": 128 + signal.Signals[cancellation["received_signal"]],
            }
        except SystemExit as interrupted:
            received = signal_owner.received or _termination_signal(interrupted)
            if received is None:
                raise
            receipt = {"cleanup_diagnostics": exception_notes(interrupted)}
            _record_owned_signal(receipt, received)
        except Exception as error:
            pending_error = error
            receipt = {
                "error": str(error),
                "cleanup_diagnostics": exception_notes(error),
                "outcome": "error",
                "returncode": 1,
            }
        else:
            if lock_unavailable:
                receipt = {
                    "error": "clock_lock_required_but_unavailable",
                    "outcome": "clock_lock_unavailable",
                    "returncode": 3,
                }
            else:
                process_returncode = int(completed["returncode"])
                wrapper_returncode = normalize_subprocess_returncode(process_returncode)
                receipt = {
                    "outcome": (
                        "process_group_custody_error" if custody_error else "command_completed"
                    ),
                    "returncode": (
                        wrapper_returncode
                        if wrapper_returncode != 0 or not custody_error
                        else 1
                    ),
                }

        if signal_owner.received is not None and "cancellation" not in receipt:
            _record_owned_signal(receipt, signal_owner.received)
        receipt.update(
            global_rank=world_rank,
            local_rank=local_rank,
            process_returncode=completed["returncode"] if completed is not None else None,
            process_group_cleanup=group_receipt,
        )
        if restore_started is not None:
            receipt["clock_restore_elapsed_seconds"] = time.monotonic() - restore_started
        print(f"CLOCK_COMMAND_RESULT {json.dumps(receipt, sort_keys=True)}", flush=True)

    if pending_error is not None:
        raise pending_error
    return int(receipt["returncode"])


def main() -> int:
    try:
        return _main()
    finally:
        finalize_clock_custody_streams()


def _executable_main() -> int:
    return run_clock_custody_entrypoint(main)


def _main() -> int:
    if "--" not in sys.argv:
        print("Usage: nccl_lock_wrapper.py -- <command...>", file=sys.stderr)
        return 2
    idx = sys.argv.index("--")
    cmd = sys.argv[idx + 1 :]
    if not cmd:
        print("Missing command after --", file=sys.stderr)
        return 2

    setup_logging(level="INFO")
    logger = get_logger("nccl_lock_wrapper")

    local_rank = resolve_local_rank(
        local_rank_env="OMPI_COMM_WORLD_LOCAL_RANK",
        world_size_env="OMPI_COMM_WORLD_SIZE",
    )
    world_rank = _get_env_int("OMPI_COMM_WORLD_RANK", 0)
    world_size = _get_env_int("OMPI_COMM_WORLD_SIZE", 1)
    node = socket.gethostname()
    ramp_requested = _env_bool("RAMP_GPU_CLOCKS", default=True)

    # Leave CUDA_VISIBLE_DEVICES unchanged so nccl-tests can map local_rank -> GPU index.
    physical_index = _resolve_physical_device_index(local_rank)

    logger.info(
        "Rank %d/%d on %s using local_rank=%d -> physical GPU %d",
        world_rank,
        world_size,
        node,
        local_rank,
        physical_index,
    )

    return _run_rank(cmd, world_rank=world_rank, local_rank=local_rank, ramp_requested=ramp_requested)


if __name__ == "__main__":
    raise SystemExit(_executable_main())
