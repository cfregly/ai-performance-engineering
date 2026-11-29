#!/usr/bin/env python3
"""Isolated subprocess runner for benchmarks.

This script receives benchmark configuration via stdin JSON and runs the benchmark
in complete isolation from the parent process. This prevents CUDA context corruption
that can occur when forking after CUDA initialization.

Protocol:
- Input (stdin JSON):
  {
    "benchmark_module_path": "/path/to/benchmark.py",
    "benchmark_class_name": "MyBenchmark" | "get_benchmark",
    "config_dict": {...},
    "target_override_argv": ["--flag", "value"] | null,
    "device": "cuda:0" | null,
    "initial_state": {...} | null,
    "progress_fd": 7 | null
  }
  
- Output (stdout JSON):
  {
    "success": true/false,
    "result_json": "<serialized PydanticBenchmarkResult>",
    "errors": [...],
    "worker_exit_cleanup": {"live_descendant_pids": [...], "process_names": {...}, "errors": [...]}
  }

The cleanup receipt is present when the exit sweep observed live descendants
or could not verify cleanup.
"""

from __future__ import annotations

import copy
import gc
import io
import json
import os
import signal
import statistics
import sys
import time
import traceback
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any, Dict, List, Optional

import psutil

from core.harness.triton_cache_utils import (
    get_triton_runtime_env_overrides,
    reset_triton_runtime_cache,
)
from core.utils.cooperative_subprocess import defer_process_signals


def _emit_runner_warning(message: str, **details: Any) -> None:
    payload: Dict[str, Any] = {"event": "isolated_runner_warning", "message": message}
    payload.update(details)
    try:
        print(json.dumps(payload, default=str), file=sys.stderr)
    except Exception:
        try:
            print(f"[isolated_runner_warning] {message}", file=sys.stderr)
        except Exception:
            pass


def _emit_progress_phase(progress_fd: Optional[int], stage: str) -> None:
    """Publish a delivery-stage transition to the parent supervisor."""
    if progress_fd is None:
        return
    event = {
        "stage": stage,
        "status": "running",
        "started_monotonic": time.monotonic(),
    }
    payload = json.dumps(event, separators=(",", ":")) + "\n"
    os.write(progress_fd, payload.encode("utf-8"))


def _apply_owner_markers_from_argv(argv: List[str]) -> None:
    """Mirror owner markers from argv into the process environment.

    `/proc/<pid>/environ` can be transiently unreadable while a process is still
    visible to NVML. Passing the owner markers in argv gives the validator a
    second, exec-time-readable ownership channel for same-run worker detection.
    """
    i = 0
    while i < len(argv):
        token = argv[i]
        if token == "--aisp-owner-run-id" and i + 1 < len(argv):
            os.environ["AISP_BENCHMARK_OWNER_RUN_ID"] = argv[i + 1]
            i += 2
            continue
        if token == "--aisp-owner-pid" and i + 1 < len(argv):
            os.environ["AISP_BENCHMARK_OWNER_PID"] = argv[i + 1]
            i += 2
            continue
        i += 1


def _device_may_use_cuda(device: Optional[str]) -> bool:
    if device is None:
        return True
    return str(device).split(":", maxsplit=1)[0].lower() == "cuda"


def _cuda_runtime_initialized(torch_module: Any) -> bool:
    is_initialized = getattr(getattr(torch_module, "cuda", None), "is_initialized", None)
    if not callable(is_initialized):
        # Older/fake torch modules used by tests lack this probe; keep legacy cleanup.
        return True
    try:
        return bool(is_initialized())
    except Exception as exc:
        _emit_runner_warning("Failed to query CUDA initialization state", error=str(exc))
        return True


def reset_cuda_state(device: Optional[str] = None) -> None:
    """Reset CUDA state before benchmark to ensure clean environment."""
    if not _device_may_use_cuda(device):
        gc.collect()
        return

    try:
        import torch
        if _cuda_runtime_initialized(torch) and torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            
            # Reset CUDA graph pool
            if hasattr(torch.cuda, 'graph_pool_trim'):
                try:
                    torch.cuda.graph_pool_trim()
                except Exception as exc:
                    _emit_runner_warning("Failed to reset CUDA graph pool", error=str(exc))
            
            # Reset CUDA RNG state
            try:
                device_idx = torch.cuda.current_device()
                gen = torch.cuda.default_generators[device_idx]
                gen.set_offset(0)
                gen.manual_seed(0)
            except Exception as exc:
                _emit_runner_warning("Failed to reset CUDA RNG state", error=str(exc))
            
            # Reset dynamo/inductor state
            try:
                torch._dynamo.reset()
            except Exception as exc:
                _emit_runner_warning("Failed to reset torch._dynamo state", error=str(exc))
            
            try:
                torch._inductor.cudagraph_trees.reset_cudagraph_trees()
            except Exception as exc:
                _emit_runner_warning("Failed to reset torch._inductor cudagraph trees", error=str(exc))
        reset_triton_runtime_cache(
            lambda message, exc: _emit_runner_warning(message, error=str(exc))
        )
    except ImportError as exc:
        _emit_runner_warning(
            "PyTorch import unavailable during isolated runner CUDA reset",
            error=str(exc),
        )
    
    gc.collect()


def _reap_descendant_processes(grace_seconds: float = 5.0) -> dict[str, Any]:
    """Reap descendants, including children that started a separate session."""
    from core.harness.benchmark_harness import (
        _snapshot_descendant_processes,
        _terminate_snapshotted_descendants,
    )

    descendants, errors = _snapshot_descendant_processes(
        os.getpid(),
        owner_label="isolated benchmark worker",
    )
    live = []
    for child in descendants:
        try:
            if child.is_running() and child.status() != psutil.STATUS_ZOMBIE:
                live.append(child)
        except psutil.NoSuchProcess:
            continue
        except psutil.AccessDenied:
            errors.append(f"Could not inspect isolated benchmark worker descendant PID {child.pid}")
            live.append(child)
    process_names = {}
    for child in live:
        try:
            process_names[child.pid] = child.name()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    errors.extend(
        _terminate_snapshotted_descendants(
            live,
            grace_seconds=grace_seconds,
            owner_label="Isolated benchmark worker",
        )
    )
    receipt = {
        "live_descendant_pids": sorted(child.pid for child in live),
        "process_names": process_names,
        "errors": errors,
    }
    if live:
        _emit_runner_warning("Isolated worker reclaimed live descendants at exit", **receipt)
    for error in errors:
        _emit_runner_warning(error)
    return receipt


def run_benchmark(input_data: Dict[str, Any]) -> Dict[str, Any]:
    """Run benchmark and return results in harness-expected format."""
    import importlib.util
    from core.benchmark.wrapper_utils import attach_benchmark_metadata
    from core.harness.verify_output_codec import serialize_verify_tensor, snapshot_verify_output

    progress_fd_raw = input_data.get("progress_fd")
    delivery_progress_fd = int(progress_fd_raw) if progress_fd_raw is not None else None
    serialization_started = False

    def _start_serialization() -> None:
        nonlocal serialization_started
        if serialization_started:
            return
        _emit_progress_phase(delivery_progress_fd, "serialization")
        serialization_started = True

    def _execute() -> Dict[str, Any]:
        """Execute a single benchmark inside an isolated subprocess.

        CRITICAL: This subprocess must run the *same* BenchmarkHarness timing path
        as in-process execution to keep all validity protections identical.
        """
        errors: List[str] = []

        # Extract input
        module_path = Path(input_data["benchmark_module_path"])
        class_name = input_data["benchmark_class_name"]
        config_dict = dict(input_data.get("config_dict", {}) or {})
        device_str = input_data.get("device")
        initial_state = input_data.get("initial_state")
        mode_str = input_data.get("mode") or config_dict.pop("mode", None)
        verify_output_path = input_data.get("verify_output_path")
        verify_output_max_bytes = int(input_data.get("verify_output_max_bytes", 0) or 0)
        progress_fd_raw = input_data.get("progress_fd")
        progress_fd = int(progress_fd_raw) if progress_fd_raw is not None else None
        raw_target_override_argv = input_data.get("target_override_argv") or []
        if not isinstance(raw_target_override_argv, list) or not all(
            isinstance(arg, str) for arg in raw_target_override_argv
        ):
            errors.append("target_override_argv must be a list of strings")
            return _make_error_response(errors)
        target_override_argv = list(raw_target_override_argv)

        benchmark_name = class_name
        original_argv = sys.argv

        try:
            # Reset CUDA state BEFORE loading the module
            reset_cuda_state(device_str)

            # Some target modules bind their CLI configuration at import time.
            # Present only the resolved override for this target while the
            # dedicated worker loads and executes it.
            sys.argv = [str(module_path), *target_override_argv]
            spec = importlib.util.spec_from_file_location("benchmark_module", str(module_path))
            if spec is None or spec.loader is None:
                errors.append(f"Failed to load module spec from {module_path}")
                return _make_error_response(errors)

            module = importlib.util.module_from_spec(spec)
            sys.modules["benchmark_module"] = module
            spec.loader.exec_module(module)

            # Get benchmark instance
            if class_name == "get_benchmark":
                if not hasattr(module, "get_benchmark"):
                    errors.append(f"Module {module_path} has no get_benchmark() function")
                    return _make_error_response(errors)
                benchmark = module.get_benchmark()
                if (
                    benchmark is not None
                    and benchmark.__class__.__module__ != module.__name__
                    and not getattr(benchmark, "_module_file_override", None)
                ):
                    attach_benchmark_metadata(benchmark, str(module_path))
                benchmark_name = getattr(benchmark, "name", None) or benchmark.__class__.__name__
            else:
                if not hasattr(module, class_name):
                    errors.append(f"Module {module_path} has no class {class_name}")
                    return _make_error_response(errors)
                benchmark_class = getattr(module, class_name)
                benchmark = benchmark_class()
                benchmark_name = class_name

            # Apply initial state if provided
            if initial_state:
                for key, value in initial_state.items():
                    if hasattr(benchmark, key):
                        setattr(benchmark, key, value)

            # Build harness config from parent dict, but never recurse into subprocess/torchrun
            from core.harness.benchmark_harness import (
                BenchmarkConfig,
                BenchmarkHarness,
                BenchmarkMode,
                ExecutionMode,
                LaunchVia,
            )

            import torch  # local import after benchmark module load

            config = BenchmarkConfig(**config_dict)
            for nullable_stage_budget in (
                "warmup_timeout_seconds",
                "profiling_timeout_seconds",
            ):
                if (
                    nullable_stage_budget in config_dict
                    and config_dict[nullable_stage_budget] is None
                ):
                    # BenchmarkConfig supplies finite defaults for omitted stage
                    # limits. Preserve explicitly transported unbounded settings.
                    setattr(config, nullable_stage_budget, None)
            if device_str is not None:
                # The parent transports the device separately from config_dict.
                # Preserve explicit CPU timing even on a CUDA-capable host.
                config.device = torch.device(device_str)
            config.use_subprocess = False
            config.execution_mode = ExecutionMode.THREAD
            config.launch_via = LaunchVia.PYTHON
            config._sync_execution_mode()
            config._sync_launch_via()

            mode = BenchmarkMode(mode_str) if mode_str else BenchmarkMode.CUSTOM
            harness = BenchmarkHarness(mode=mode, config=config)
            if progress_fd is not None:
                def _emit_phase_transition(event: Dict[str, Any]) -> None:
                    payload = json.dumps(event, separators=(",", ":")) + "\n"
                    os.write(progress_fd, payload.encode("utf-8"))

                harness._phase_transition_callback = _emit_phase_transition

            # Capture verification artifacts at teardown-time to preserve the exact
            # timing-run state before benchmark.teardown() mutates benchmark fields.
            capture_state: Dict[str, Any] = {
                "captured": False,
                "error": None,
                "verify_output": None,
                "output_tolerance": None,
                "output_tolerances": None,
                "input_signature": None,
            }

            original_teardown = benchmark.teardown

            def _capture_verification_artifacts() -> None:
                if capture_state["captured"]:
                    return
                try:
                    verify_output_obj = getattr(benchmark, "_thread_verify_output", None)
                    if verify_output_obj is None:
                        verify_output_obj = snapshot_verify_output(benchmark.get_verify_output())
                    capture_state["verify_output"] = verify_output_obj
                    output_tol_obj = benchmark.get_output_tolerance()
                    from core.benchmark.verification import get_output_tolerances

                    output_tolerances_obj = get_output_tolerances(benchmark)
                    signature_obj = benchmark.get_input_signature()

                    output_names = (
                        {"output"}
                        if isinstance(verify_output_obj, torch.Tensor)
                        else set(verify_output_obj)
                    )
                    if (
                        output_tolerances_obj is not None
                        and set(output_tolerances_obj) != output_names
                    ):
                        missing = sorted(output_names - set(output_tolerances_obj))
                        extra = sorted(set(output_tolerances_obj) - output_names)
                        raise ValueError(
                            "get_output_tolerances() must exactly cover captured output keys "
                            f"(missing={missing}, extra={extra})"
                        )

                    capture_state["output_tolerance"] = (
                        float(output_tol_obj[0]),
                        float(output_tol_obj[1]),
                    )
                    capture_state["output_tolerances"] = output_tolerances_obj
                    capture_state["input_signature"] = (
                        signature_obj.to_dict()
                        if hasattr(signature_obj, "to_dict")
                        else copy.deepcopy(signature_obj)
                    )
                    native_receipt = getattr(benchmark, "get_native_capture_receipt", None)
                    if callable(native_receipt):
                        capture_state["native_capture"] = native_receipt()
                    capture_state["captured"] = True
                except Exception as exc:
                    capture_state["error"] = f"Failed to capture verification artifacts pre-teardown: {exc}"

            def _wrapped_teardown() -> None:
                _capture_verification_artifacts()
                original_teardown()

            benchmark.teardown = _wrapped_teardown  # type: ignore[method-assign]

            # Run through the real harness (includes all protections)
            bench_result = harness.benchmark(benchmark, name=benchmark_name)
            _start_serialization()
            bench_result.runtime_env.update(get_triton_runtime_env_overrides())

            # If the benchmark already failed, propagate its errors without
            # attempting verification extraction (avoid masking root cause).
            if bench_result.errors:
                return {
                    "success": False,
                    "result_json": bench_result.model_dump_json(),
                    "errors": bench_result.errors,
                    "timeout_stage": bench_result.timeout_stage,
                }

            if not capture_state["captured"]:
                _capture_verification_artifacts()
            if capture_state["error"]:
                raise RuntimeError(capture_state["error"])

            # Strictly extract verification artifacts captured from the timing run
            verify_output = capture_state["verify_output"]
            output_tol = capture_state["output_tolerance"]
            output_tolerances = capture_state["output_tolerances"]
            signature = capture_state["input_signature"]
            import torch  # local import after module load

            def _tensor_nbytes(t: "torch.Tensor") -> int:
                return int(t.numel() * t.element_size())

            def _dict_nbytes(tensors: Dict[str, "torch.Tensor"]) -> int:
                return int(sum(_tensor_nbytes(t) for t in tensors.values()))

            if isinstance(verify_output, torch.Tensor):
                if verify_output_max_bytes and _tensor_nbytes(verify_output) > verify_output_max_bytes:
                    if not verify_output_path:
                        raise RuntimeError(
                            "verify_output_path required when verify_output exceeds max bytes"
                        )
                    torch.save(verify_output.detach().cpu(), verify_output_path)
                    verify_output_data = {"kind": "tensor_file", "path": verify_output_path}
                else:
                    verify_output_data = {"kind": "tensor", **serialize_verify_tensor(verify_output)}
            elif isinstance(verify_output, dict):
                tensor_map: Dict[str, torch.Tensor] = {}
                for name, tensor in verify_output.items():
                    if not isinstance(tensor, torch.Tensor):
                        raise TypeError(f"verify_output['{name}'] must be a torch.Tensor, got {type(tensor)}")
                    tensor_map[name] = tensor
                if verify_output_max_bytes and _dict_nbytes(tensor_map) > verify_output_max_bytes:
                    if not verify_output_path:
                        raise RuntimeError(
                            "verify_output_path required when verify_output exceeds max bytes"
                        )
                    torch.save({name: t.detach().cpu() for name, t in tensor_map.items()}, verify_output_path)
                    verify_output_data = {"kind": "dict_file", "path": verify_output_path}
                else:
                    tensors: Dict[str, Any] = {}
                    for name, tensor in tensor_map.items():
                        tensors[name] = serialize_verify_tensor(tensor)
                    verify_output_data = {"kind": "dict", "tensors": tensors}
            else:
                raise TypeError(
                    f"get_verify_output() must return torch.Tensor or Dict[str, torch.Tensor], got {type(verify_output)}"
                )

            result_payload: Dict[str, Any] = {
                "success": True,
                "result_json": bench_result.model_dump_json(),
                "applied_config": getattr(benchmark, "_applied_config_receipt", None),
                "verify_output": verify_output_data,
                "output_tolerance": {"rtol": float(output_tol[0]), "atol": float(output_tol[1])},
                "output_tolerances": (
                    {
                        name: {"rtol": values[0], "atol": values[1]}
                        for name, values in sorted(output_tolerances.items())
                    }
                    if output_tolerances is not None
                    else None
                ),
                "input_signature": signature,
                "errors": bench_result.errors or [],
            }
            native_capture = capture_state.get("native_capture")
            if native_capture is not None:
                result_payload["native_capture"] = native_capture
            input_hashes = getattr(benchmark, "_verification_input_hashes", None)
            if input_hashes is not None:
                result_payload["input_hashes"] = input_hashes
            return result_payload

        except Exception as e:
            tb = traceback.format_exc()
            errors.append(f"Benchmark execution failed: {e}")
            errors.append(tb)
            return _make_error_response(errors)
        finally:
            sys.argv = original_argv
    
    benchmark_stdout_fd = input_data.get("benchmark_stdout_fd")
    if benchmark_stdout_fd is not None:
        # Stream Python diagnostics separately from the result JSON on fd 1.
        # A cancelled worker may never return from _execute() to flush a buffer.
        with os.fdopen(int(benchmark_stdout_fd), "wb", buffering=0) as raw_stdout:
            os.set_inheritable(raw_stdout.fileno(), False)
            with io.TextIOWrapper(raw_stdout, encoding="utf-8", write_through=True) as benchmark_stdout:
                with redirect_stdout(benchmark_stdout):
                    result = _execute()
        _start_serialization()
        return result

    stdout_buffer = io.StringIO()
    with redirect_stdout(stdout_buffer):
        result = _execute()
    _start_serialization()
    captured = stdout_buffer.getvalue().strip()
    if captured:
        try:
            lines = [ln for ln in captured.splitlines() if ln]
            print(json.dumps({"event": "benchmark_stdout", "lines": lines}), file=sys.stderr)
        except Exception:
            print(captured, file=sys.stderr)
    return result


def _make_error_response(errors: List[str], seed_info: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Create error response in harness-expected format."""
    # Build a minimal BenchmarkResult with errors
    from core.benchmark.models import BenchmarkResult, TimingStats
    
    result = BenchmarkResult(
        timing=TimingStats(
            mean_ms=0.0,
            median_ms=0.0,
            std_ms=0.0,
            min_ms=0.0,
            max_ms=0.0,
            iterations=0,
            warmup_iterations=0,
            raw_times_ms=[],
        ),
        errors=errors,
        seeds=seed_info,
    )
    
    return {
        "success": False,
        "result_json": result.model_dump_json(),
        "errors": errors,
    }


def _make_success_response(
    times_ms: List[float],
    iterations: int,
    warmup: int,
    memory_peak_mb: Optional[float],
    memory_allocated_mb: Optional[float],
    benchmark_name: str,
    device_str: Optional[str],
    inference_timing_data: Optional[Dict[str, List[float]]],
    verify_output_data: Optional[Dict[str, Any]],
    errors: List[str],
    seed_info: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Create success response in harness-expected format."""
    from core.benchmark.models import BenchmarkResult, TimingStats, MemoryStats, InferenceTimingStats
    
    # Calculate timing statistics
    if times_ms:
        mean_ms = statistics.mean(times_ms)
        median_ms = statistics.median(times_ms)
        std_ms = statistics.stdev(times_ms) if len(times_ms) > 1 else 0.0
        min_ms = min(times_ms)
        max_ms = max(times_ms)
    else:
        mean_ms = median_ms = std_ms = min_ms = max_ms = 0.0
    
    # Build timing stats
    timing = TimingStats(
        mean_ms=mean_ms,
        median_ms=median_ms,
        std_ms=std_ms,
        min_ms=min_ms,
        max_ms=max_ms,
        iterations=iterations,
        warmup_iterations=warmup,
        raw_times_ms=times_ms,
    )
    
    # Build memory stats
    memory = None
    if memory_peak_mb is not None:
        memory = MemoryStats(
            peak_mb=memory_peak_mb,
            allocated_mb=memory_allocated_mb,
        )
    
    # Build inference timing stats
    inference_timing = None
    if inference_timing_data:
        inference_timing = InferenceTimingStats(**inference_timing_data)
    
    # Build full result
    result = BenchmarkResult(
        timing=timing,
        memory=memory,
        inference_timing=inference_timing,
        benchmark_name=benchmark_name,
        device=device_str,
        errors=errors,
        seeds=seed_info,
    )
    
    return {
        "success": True,
        "result_json": result.model_dump_json(),
        "verify_output": verify_output_data,
        "errors": errors,
    }


def main() -> None:
    """Main entry point - read JSON from stdin, run benchmark, write JSON to stdout."""
    input_data: Optional[Dict[str, Any]] = None
    worker_pid = os.getpid()

    def terminate(signum: int, _frame: Any) -> None:
        exit_code = 128 + signum
        if os.getpid() != worker_pid:
            # A forked child inherits this handler and the worker's progress
            # pipe. Unwinding there would repeat the parent's benchmark teardown.
            os._exit(exit_code)
        raise SystemExit(exit_code)

    previous_sigterm = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, terminate)
    cleanup_done = False
    try:
        _apply_owner_markers_from_argv(sys.argv[1:])
        os.environ["AISP_ISOLATED_BENCHMARK_WORKER"] = "1"
        # Read input JSON from stdin
        input_json = sys.stdin.read()
        input_data = json.loads(input_json)
        
        # Run benchmark
        result = run_benchmark(input_data)

        progress_fd_raw = input_data.get("progress_fd")
        progress_fd = int(progress_fd_raw) if progress_fd_raw is not None else None
        timed_out = result.get("timeout_stage") is not None
        if not timed_out:
            with defer_process_signals():
                cleanup = _reap_descendant_processes()
                cleanup_done = True
            if cleanup["live_descendant_pids"] or cleanup["errors"]:
                result["worker_exit_cleanup"] = cleanup

        # Keep serialization and stdout delivery under the active lifecycle budget.
        serialized_result = json.dumps(result)
        _emit_progress_phase(progress_fd, "client_exit")
        print(serialized_result, flush=True)
        if timed_out:
            # The timed-out executor may still have a running thread. The parent
            # reaps this process group after the worker publishes its result.
            _reap_descendant_processes()
            sys.stderr.flush()
            os._exit(0)
        
    except json.JSONDecodeError as e:
        error_result = _make_error_response([f"Failed to parse input JSON: {e}"])
        print(json.dumps(error_result))
        sys.exit(1)
    except Exception as e:
        error_result = _make_error_response([f"Runner failed: {e}", traceback.format_exc()])
        print(json.dumps(error_result))
        sys.exit(1)
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        try:
            if not cleanup_done:
                _reap_descendant_processes()
            if input_data is not None and input_data.get("progress_fd") is not None:
                try:
                    os.close(int(input_data["progress_fd"]))
                except OSError:
                    pass
        finally:
            signal.signal(signal.SIGTERM, previous_sigterm)


if __name__ == "__main__":
    main()
