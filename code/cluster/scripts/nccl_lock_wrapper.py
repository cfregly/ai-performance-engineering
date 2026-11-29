#!/usr/bin/env python3
import json
import os
import signal
import socket
import sys
import time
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

from cluster.scripts.process_group_custody import drain_owned_process_group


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


def _run_rank(cmd: list[str], *, world_rank: int, local_rank: int, ramp_requested: bool) -> int:
    restore_started = None
    custody_error = False
    try:
        with lock_gpu_clocks(device=local_rank) as locked:
            theoretical_tflops, theoretical_mem_gbps = locked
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
                logger.error("Clock lock required but lock_gpu_clocks did not lock clocks; aborting.")
                return 3

            # Ramp the GPU before nccl-tests starts measuring.
            if ramp_requested:
                try:
                    ramp_gpu_clocks(device=local_rank)
                except Exception as exc:
                    logger.warning("ramp_gpu_clocks failed (continuing): %s", exc)

            try:
                completed = run_cooperative_process(
                    cmd, capture_output=False, cancellation_signal=None,
                    signal_forward_map={signum: signal.SIGTERM for signum in PROCESS_QUIT_SIGNALS},
                    interrupt_signals=(signal.SIGINT, *PROCESS_TERMINATION_SIGNALS, *PROCESS_QUIT_SIGNALS),
                )
            except CooperativeProcessInterrupted as interrupted:
                completed = interrupted.result
                group_receipt, _ = drain_owned_process_group(completed)
                raise
            else:
                group_receipt, custody_error = drain_owned_process_group(completed)
            finally:
                restore_started = time.monotonic()
    except CooperativeProcessInterrupted as interrupted:
        completed = interrupted.result
        cancellation = completed["cancellation"]
        receipt = {
            "cancellation": cancellation,
            "cleanup_diagnostics": exception_notes(interrupted),
            "outcome": "command_interrupted",
            "returncode": 128 + signal.Signals[cancellation["received_signal"]],
        }
    else:
        process_returncode = int(completed["returncode"])
        receipt = {
            "outcome": (
                "process_group_custody_error" if custody_error else "command_completed"
            ),
            "returncode": (
                process_returncode if process_returncode != 0 or not custody_error else 1
            ),
        }

    receipt.update(
        global_rank=world_rank,
        local_rank=local_rank,
        process_returncode=completed["returncode"],
        process_group_cleanup=group_receipt,
    )
    if restore_started is not None:
        receipt["clock_restore_elapsed_seconds"] = time.monotonic() - restore_started
    print(f"CLOCK_COMMAND_RESULT {json.dumps(receipt, sort_keys=True)}", flush=True)
    return int(receipt["returncode"])


def main() -> int:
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
    raise SystemExit(main())
