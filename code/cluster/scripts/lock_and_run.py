#!/usr/bin/env python3
"""Lock GPU clocks (strict) and run a command.

This is intended for cluster evaluation scripts where we require stable clocks.
It uses the repo harness `lock_gpu_clocks()` (which uses `sudo -n nvidia-smi`
when available) and fails fast if clock locking cannot be acquired.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

if __package__ in {None, ""}:
    _repo_root = Path(__file__).resolve().parents[2]
    _env = os.environ.copy()
    _pythonpath = _env.get("PYTHONPATH")
    _env["PYTHONPATH"] = str(_repo_root) if not _pythonpath else os.pathsep.join([str(_repo_root), _pythonpath])
    os.execvpe(
        sys.executable,
        [sys.executable, "-m", "cluster.scripts.lock_and_run", *sys.argv[1:]],
        _env,
    )

from core.harness.benchmark_harness import lock_gpu_clocks, _resolve_physical_device_index  # type: ignore
from core.utils.cooperative_subprocess import (
    PROCESS_QUIT_SIGNALS,
    PROCESS_TERMINATION_SIGNALS,
    CooperativeProcessInterrupted,
    normalize_subprocess_returncode,
    run_cooperative_process,
)
from core.utils.exception_notes import exception_notes

from .process_group_custody import (
    CLOCK_CUSTODY_SIGNALS,
    ClockSignalOwner,
    drain_owned_process_group,
    finalize_clock_custody_streams,
    run_clock_custody_entrypoint,
)


def _comma_ints(raw: str) -> List[int]:
    out: List[int] = []
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        out.append(int(tok))
    return out


def _app_clock_snapshot(physical_device_index: int) -> Dict[str, Any]:
    try:
        import pynvml
    except ImportError as exc:
        return {"error": f"pynvml import failed: {exc}"}
    try:
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(physical_device_index)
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


def _print_lock_failure_help() -> None:
    msg = (
        "ERROR: GPU clock lock is required but was not acquired.\n"
        "\n"
        "Fix:\n"
        "  1) Ensure `sudo -n true` works for this user (passwordless sudo).\n"
        "  2) Ensure `nvidia-smi` supports clock locking on this system.\n"
        "  3) Re-run the command.\n"
    )
    print(msg, file=sys.stderr)


def _termination_signal(error: SystemExit) -> signal.Signals | None:
    """Return the termination signal encoded by a cleanup-safe exit."""
    if not isinstance(error.code, int):
        return None
    try:
        received = signal.Signals(error.code - 128)
    except ValueError:
        return None
    return received if received in CLOCK_CUSTODY_SIGNALS else None


def main() -> int:
    try:
        return _run()
    finally:
        finalize_clock_custody_streams()


def _executable_main() -> int:
    return run_clock_custody_entrypoint(main)


def _run() -> int:
    parser = argparse.ArgumentParser(description="Lock GPU clocks and run a command (strict by default).")
    parser.add_argument("--run-id", default=os.environ.get("RUN_ID", ""), help="Run id for structured metadata")
    parser.add_argument("--label", default=os.environ.get("LABEL", ""), help="Label for structured metadata")
    parser.add_argument(
        "--devices",
        default="",
        help="Comma-separated logical CUDA device indices to lock (default: all visible devices).",
    )
    parser.add_argument(
        "--lock-meta-out",
        default="",
        help="Optional path to write lock metadata JSON (includes per-device app clocks).",
    )
    parser.add_argument("cmd", nargs=argparse.REMAINDER, help="Command to run (prefix with --).")
    args = parser.parse_args()

    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        raise SystemExit("No command provided. Use: lock_and_run.py -- <command> [args...]")

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available; cannot lock GPU clocks.")

    require_lock = True

    if args.devices:
        devices = _comma_ints(args.devices)
    else:
        devices = list(range(torch.cuda.device_count()))

    if not devices:
        raise SystemExit("No CUDA devices selected.")

    cmd_str = shlex.join(cmd)
    run_meta: Dict[str, Any] = {
        "run_id": args.run_id,
        "label": args.label,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "require_clock_lock": True,
        "devices": devices,
        "cmd": cmd_str,
        "locks": [],
    }

    out_path: Optional[Path] = None
    if args.lock_meta_out:
        out_path = Path(args.lock_meta_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)

    def _write_meta() -> None:
        if out_path is None:
            return
        out_path.write_text(json.dumps(run_meta, indent=2, sort_keys=True))

    restore_started = None
    custody_error = False
    command_started = False
    lock_unavailable = False

    def _record_acquisition_signal(signum: signal.Signals) -> None:
        nonlocal restore_started
        if restore_started is None:
            restore_started = time.monotonic()

    def _record_owned_signal(received: signal.Signals) -> None:
        preserve_error = run_meta.get("outcome") == "error"
        run_meta.setdefault("process_returncode", None)
        group_cleanup = run_meta.get("process_group_cleanup")
        process_group_id = (
            group_cleanup.get("process_group_id")
            if isinstance(group_cleanup, dict)
            else None
        )
        run_meta["cancellation"] = {
            "signal": received.name,
            "received_signal": received.name,
            "process_group_id": process_group_id,
            "status": "cleanup_completed" if command_started else "not_started",
            "repeated_interrupts": 0,
            "signal_forwarded": False,
        }
        if not preserve_error:
            run_meta["outcome"] = (
                "interrupted_after_command" if command_started else "interrupted_before_command"
            )
            run_meta["returncode"] = 128 + received

    with ClockSignalOwner(_record_acquisition_signal) as signal_owner:
        def _record_process_state(state: str, details: Dict[str, Any]) -> None:
            nonlocal command_started
            signal_owner.record_child_state(state, details)
            if state == "started":
                command_started = True

        try:
            stack = ExitStack()
            try:
                for device in devices:
                    theoretical_tflops, theoretical_mem_gbps = stack.enter_context(
                        lock_gpu_clocks(device=device)
                    )
                    locked = bool(theoretical_tflops) or bool(theoretical_mem_gbps)
                    physical = _resolve_physical_device_index(device)
                    clocks = _app_clock_snapshot(physical)
                    payload = {
                        "device": device,
                        "physical_gpu": physical,
                        "lock": {
                            "locked": locked,
                            "theoretical_tflops_fp16": theoretical_tflops,
                            "theoretical_mem_gbps": theoretical_mem_gbps,
                        },
                        "clocks": clocks,
                    }
                    run_meta["locks"].append(payload)
                    print(f"APP_CLOCKS {json.dumps(payload, sort_keys=True)}", flush=True)
                    _write_meta()
                    if require_lock and not locked:
                        run_meta["error"] = "clock_lock_required_but_unavailable"
                        run_meta["outcome"] = "clock_lock_unavailable"
                        run_meta["process_returncode"] = None
                        run_meta["returncode"] = 3
                        restore_started = time.monotonic()
                        lock_unavailable = True
                        _print_lock_failure_help()
                        break

                signal_owner.acquisition_complete()
                if not lock_unavailable:
                    run_meta["command_start_ts"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
                    _write_meta()
                    print(f"== running: {cmd_str}", flush=True)
                    env = os.environ.copy()
                    env["AISP_CLOCK_LOCKED"] = "1"
                    try:
                        try:
                            completed = run_cooperative_process(
                                cmd,
                                env=env,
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
                            run_meta["process_returncode"] = completed["returncode"]
                            group_receipt, _ = drain_owned_process_group(completed)
                            run_meta["process_group_cleanup"] = group_receipt
                            raise
                        else:
                            run_meta["process_returncode"] = completed["returncode"]
                            group_receipt, custody_error = drain_owned_process_group(completed)
                            run_meta["process_group_cleanup"] = group_receipt
                    finally:
                        run_meta["command_end_ts"] = time.strftime(
                            "%Y-%m-%dT%H:%M:%S%z"
                        )
                        restore_started = time.monotonic()
            finally:
                signal_owner.acquisition_complete()
                if restore_started is None:
                    restore_started = time.monotonic()
                stack.__exit__(*sys.exc_info())
        except CooperativeProcessInterrupted as interrupted:
            cancellation = interrupted.result["cancellation"]
            run_meta["cancellation"] = cancellation
            run_meta["cleanup_diagnostics"] = exception_notes(interrupted)
            launch_skipped = bool(
                interrupted.result.get("execution", {}).get("launch_skipped")
            )
            run_meta["outcome"] = (
                "interrupted_before_command" if launch_skipped else "command_interrupted"
            )
            run_meta["returncode"] = 128 + signal.Signals[cancellation["received_signal"]]
        except SystemExit as interrupted:
            received = signal_owner.received or _termination_signal(interrupted)
            if received is None:
                raise
            run_meta["cleanup_diagnostics"] = exception_notes(interrupted)
            _record_owned_signal(received)
        except Exception as error:
            run_meta["error"] = str(error)
            run_meta["cleanup_diagnostics"] = exception_notes(error)
            run_meta.setdefault("process_returncode", None)
            run_meta["outcome"] = "error"
            run_meta["returncode"] = 1
            raise
        else:
            if not lock_unavailable:
                run_meta["outcome"] = (
                    "process_group_custody_error" if custody_error else "command_completed"
                )
                process_returncode = int(run_meta["process_returncode"])
                wrapper_returncode = normalize_subprocess_returncode(process_returncode)
                run_meta["returncode"] = (
                    wrapper_returncode
                    if wrapper_returncode != 0 or not custody_error
                    else 1
                )
        finally:
            if signal_owner.received is not None and "cancellation" not in run_meta:
                _record_owned_signal(signal_owner.received)
            if restore_started is not None:
                run_meta["clock_restore_elapsed_seconds"] = time.monotonic() - restore_started
            run_meta["terminal_timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            _write_meta()
            if signal_owner.received is not None and "cancellation" not in run_meta:
                _record_owned_signal(signal_owner.received)
                run_meta["terminal_timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
                _write_meta()

    return int(run_meta["returncode"])


if __name__ == "__main__":
    raise SystemExit(_executable_main())
