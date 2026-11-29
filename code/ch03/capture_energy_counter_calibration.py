#!/usr/bin/env python3
"""Capture an exact-UUID NVML cumulative-energy calibration receipt."""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import tempfile
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

from core.utils.cooperative_subprocess import defer_process_signals
from core.utils.power_sampling import load_energy_counter_calibration


class _CaptureSignal(BaseException):
    def __init__(self, signum: int):
        self.signum = signum
        super().__init__(f"capture received signal {signum}")


class _EnergyCounterReadError(Exception):
    """NVML failed while reading the cumulative-energy counter."""


def _full_gpu_uuid(value: object) -> str:
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    text = str(value).strip()
    if not text.startswith("GPU-"):
        raise ValueError("A full GPU-<UUID> value is required.")
    try:
        parsed = uuid.UUID(text[4:])
    except ValueError as exc:
        raise ValueError("A full GPU-<UUID> value is required.") from exc
    return f"GPU-{parsed}"


def _gpu_uuid_argument(value: str) -> str:
    try:
        return _full_gpu_uuid(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _positive_finite(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive and finite")
    return parsed


def _boundary_fraction(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or not 0 < parsed < 1:
        raise argparse.ArgumentTypeError("value must be between zero and one")
    return parsed


def _parse_conditions(raw_conditions: Sequence[str]) -> dict[str, str]:
    conditions: dict[str, str] = {}
    for raw_condition in raw_conditions:
        key, separator, value = raw_condition.partition("=")
        key = key.strip()
        value = value.strip()
        if not separator or not key or not value:
            raise ValueError(
                f"Invalid condition {raw_condition!r}. Use a nonempty key=value pair."
            )
        if key in conditions:
            raise ValueError(f"Condition {key!r} was supplied more than once.")
        conditions[key] = value
    return conditions


def _resolve_exact_handle(nvml: Any, requested_uuid: str) -> Any:
    handle = nvml.nvmlDeviceGetHandleByUUID(requested_uuid)
    observed_uuid = _full_gpu_uuid(nvml.nvmlDeviceGetUUID(handle))
    if observed_uuid != requested_uuid:
        raise RuntimeError(
            f"Requested {requested_uuid}, but NVML resolved {observed_uuid}."
        )
    return handle


def _observed_state(value: object, source: str) -> dict[str, object]:
    return {"status": "observed", "value": value, "source": source}


def _unavailable_state(source: str, reason: str) -> dict[str, object]:
    return {
        "status": "unavailable",
        "value": None,
        "source": source,
        "reason": reason,
    }


def _read_device_state_value(
    nvml: Any,
    handle: Any,
    reader_name: str,
    *,
    transform: Callable[[object], object],
) -> dict[str, object]:
    reader = getattr(nvml, reader_name, None)
    if not callable(reader):
        return _unavailable_state(reader_name, f"{reader_name} is unavailable")
    try:
        return _observed_state(transform(reader(handle)), reader_name)
    except Exception as exc:
        return _unavailable_state(reader_name, f"{reader_name} failed: {exc}")


def _read_clock_state(
    nvml: Any,
    handle: Any,
    clock_constant_name: str,
) -> dict[str, object]:
    clock_domain = getattr(nvml, clock_constant_name, None)
    if clock_domain is None:
        return _unavailable_state(
            "NVML clock domain",
            f"{clock_constant_name} is unavailable",
        )

    failures: list[str] = []
    for reader_name in (
        "nvmlDeviceGetApplicationsClock",
        "nvmlDeviceGetClockInfo",
    ):
        reader = getattr(nvml, reader_name, None)
        if not callable(reader):
            failures.append(f"{reader_name} is unavailable")
            continue
        try:
            return _observed_state(int(reader(handle, clock_domain)), reader_name)
        except Exception as exc:
            failures.append(f"{reader_name} failed: {exc}")
    return _unavailable_state("NVML clock read", " | ".join(failures))


def _capture_device_state(nvml: Any, handle: Any) -> dict[str, dict[str, object]]:
    return {
        "configured_power_limit_watts": _read_device_state_value(
            nvml,
            handle,
            "nvmlDeviceGetPowerManagementLimit",
            transform=lambda value: float(value) / 1000.0,
        ),
        "enforced_power_limit_watts": _read_device_state_value(
            nvml,
            handle,
            "nvmlDeviceGetEnforcedPowerLimit",
            transform=lambda value: float(value) / 1000.0,
        ),
        "sm_clock_mhz": _read_clock_state(nvml, handle, "NVML_CLOCK_SM"),
        "memory_clock_mhz": _read_clock_state(nvml, handle, "NVML_CLOCK_MEM"),
        "persistence_mode_enabled": _read_device_state_value(
            nvml,
            handle,
            "nvmlDeviceGetPersistenceMode",
            transform=lambda value: bool(int(value)),
        ),
    }


@contextmanager
def _preserve_receipt_on_termination() -> Iterator[None]:
    handled_signals = [signal.SIGTERM]
    if hasattr(signal, "SIGHUP"):
        handled_signals.append(signal.SIGHUP)
    previous_handlers: dict[signal.Signals, Any] = {}

    def request_stop(signum: int, _frame: object) -> None:
        raise _CaptureSignal(signum)

    try:
        for handled_signal in handled_signals:
            previous_handlers[handled_signal] = signal.signal(
                handled_signal,
                request_stop,
            )
        yield
    finally:
        for handled_signal, previous_handler in previous_handlers.items():
            signal.signal(handled_signal, previous_handler)


def _iter_energy_samples(
    nvml: Any,
    handle: Any,
    poll_interval_s: float,
    *,
    clock: Callable[[], float] = time.perf_counter,
    sleep: Callable[[float], None] = time.sleep,
) -> Iterator[dict[str, object]]:
    while True:
        query_started_s = float(clock())
        try:
            raw_energy_millijoules = nvml.nvmlDeviceGetTotalEnergyConsumption(handle)
        except StopIteration:
            return
        except Exception as exc:
            raise _EnergyCounterReadError(
                f"NVML cumulative-energy read failed: {exc}"
            ) from exc
        energy_millijoules = int(raw_energy_millijoules)
        query_finished_s = float(clock())
        if energy_millijoules < 0:
            raise RuntimeError("NVML returned a negative cumulative-energy value.")
        if (
            not math.isfinite(query_started_s)
            or not math.isfinite(query_finished_s)
            or query_finished_s < query_started_s
        ):
            raise RuntimeError("The monotonic query timestamps are invalid.")
        yield {
            "monotonic_s": query_finished_s,
            "query_started_monotonic_s": query_started_s,
            "query_finished_monotonic_s": query_finished_s,
            "energy_millijoules": energy_millijoules,
        }
        sleep(poll_interval_s)


def _build_receipt(
    *,
    device_uuid: str,
    samples: Sequence[dict[str, object]],
    maximum_boundary_time_fraction: float,
    poll_interval_s: float,
    operator_supplied_context: dict[str, str],
    driver_version: str,
    started_utc: str,
    stopped_utc: str,
    stop_reason: str,
    stop_signal_number: int | None,
    capture_error: str | None,
    opening_device_state: dict[str, dict[str, object]],
    closing_device_state: dict[str, dict[str, object]],
) -> dict[str, object]:
    return {
        "schema_version": 1,
        "device_uuid": device_uuid,
        "counter_samples": list(samples),
        "maximum_boundary_time_fraction": maximum_boundary_time_fraction,
        "operator_supplied_context": dict(operator_supplied_context),
        "capture_metadata": {
            "poll_interval_seconds": poll_interval_s,
            "nvml_driver_version": driver_version,
            "capture_started_utc": started_utc,
            "capture_stopped_utc": stopped_utc,
            "stop_reason": stop_reason,
            "stop_signal_number": stop_signal_number,
            "capture_error": capture_error,
        },
        "device_state_boundaries": {
            "opening": opening_device_state,
            "closing": closing_device_state,
        },
        "comparison_qualification": {
            "status": "not_evaluated",
            "reason": (
                "Operator-supplied context and observed state are descriptive. "
                "This receipt does not establish comparability with another run."
            ),
        },
    }


def _validate_output_destination(output: Path) -> None:
    """Prove the receipt directory is writable before starting NVML polling."""
    output.parent.mkdir(parents=True, exist_ok=True)
    if not output.parent.is_dir():
        raise NotADirectoryError(
            f"destination directory is not a directory: {output.parent}"
        )
    probe_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=output.parent,
            prefix=f".{output.name}.preflight.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            probe_path = Path(stream.name)
            stream.flush()
            os.fsync(stream.fileno())
    finally:
        if probe_path is not None:
            probe_path.unlink(missing_ok=True)


def _write_receipt(output: Path, receipt: dict[str, object]) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    keep_pending = False
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=output.parent,
            prefix=f".{output.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            json.dump(receipt, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        try:
            try:
                os.link(temporary_path, output)
            except FileExistsError as exc:
                raise FileExistsError(
                    f"Refusing to overwrite existing receipt: {output}"
                ) from exc
            directory_fd = os.open(output.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except OSError as exc:
            keep_pending = True
            setattr(exc, "pending_path", temporary_path)
            raise
    finally:
        if (
            temporary_path is not None
            and not keep_pending
            and temporary_path.exists()
        ):
            temporary_path.unlink(missing_ok=True)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Read one GPU's cumulative-energy counter until Ctrl-C, SIGTERM or SIGHUP. "
            "The command does not change GPU settings."
        )
    )
    parser.add_argument("--device-uuid", required=True, type=_gpu_uuid_argument)
    parser.add_argument(
        "--poll-interval-seconds",
        required=True,
        type=_positive_finite,
        help="Caller-selected delay between NVML reads.",
    )
    parser.add_argument(
        "--maximum-boundary-time-fraction",
        required=True,
        type=_boundary_fraction,
        help="Accepted time-scope fraction for the later comparison.",
    )
    parser.add_argument(
        "--condition",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help=(
            "Operator-supplied workload context. It is stored separately from observed "
            "device state and does not establish comparability. Repeat as needed."
        ),
    )
    parser.add_argument("--output", required=True, type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        conditions = _parse_conditions(args.condition)
    except ValueError as exc:
        parser.error(str(exc))
    output = args.output.expanduser().resolve()
    if output.exists():
        parser.error(f"refusing to overwrite existing receipt: {output}")
    try:
        _validate_output_destination(output)
    except OSError as exc:
        print(
            f"ERROR: destination directory for {output} is not usable: {exc}",
            file=sys.stderr,
        )
        return 2

    try:
        import pynvml
    except ImportError as exc:
        print("ERROR: install nvidia-ml-py to capture an NVML receipt.", file=sys.stderr)
        print(str(exc), file=sys.stderr)
        return 2

    started_utc = datetime.now(timezone.utc).isoformat()
    samples: list[dict[str, object]] = []
    stop_reason = "counter_stream_eof"
    stop_signal_number: int | None = None
    signal_exit_code: int | None = None
    capture_exit_code = 0
    capture_error: str | None = None
    opening_device_state: dict[str, dict[str, object]] = {}
    closing_device_state: dict[str, dict[str, object]] = {}
    nvml_initialized = False
    pynvml.nvmlInit()
    nvml_initialized = True
    try:
        handle = _resolve_exact_handle(pynvml, args.device_uuid)
        raw_driver_version = pynvml.nvmlSystemGetDriverVersion()
        if isinstance(raw_driver_version, bytes):
            raw_driver_version = raw_driver_version.decode("utf-8")
        driver_version = str(raw_driver_version)
        opening_device_state = _capture_device_state(pynvml, handle)
        print(
            f"Capturing {args.device_uuid} every {args.poll_interval_seconds:g} s. "
            "Press Ctrl-C after the selected conditions are covered.",
            flush=True,
        )
        try:
            with _preserve_receipt_on_termination():
                for sample in _iter_energy_samples(
                    pynvml,
                    handle,
                    args.poll_interval_seconds,
                ):
                    samples.append(sample)
        except KeyboardInterrupt:
            stop_reason = "operator_keyboard_interrupt"
        except _CaptureSignal as exc:
            stop_signal_number = exc.signum
            stop_name = signal.Signals(exc.signum).name
            stop_reason = f"signal:{stop_name}"
            signal_exit_code = 128 + exc.signum
        except _EnergyCounterReadError as exc:
            stop_reason = "nvml_read_error"
            capture_error = str(exc)
            capture_exit_code = 1
        except Exception as exc:
            stop_reason = "capture_error"
            capture_error = f"{type(exc).__name__}: {exc}"
            capture_exit_code = 1

        with defer_process_signals():
            closing_device_state = _capture_device_state(pynvml, handle)
            try:
                pynvml.nvmlShutdown()
            except Exception as exc:
                shutdown_error = f"NVML shutdown failed: {exc}"
                capture_error = (
                    f"{capture_error}. {shutdown_error}"
                    if capture_error
                    else shutdown_error
                )
                capture_exit_code = 1
                if stop_reason == "counter_stream_eof":
                    stop_reason = "capture_error"
            finally:
                nvml_initialized = False

            receipt = _build_receipt(
                device_uuid=args.device_uuid,
                samples=samples,
                maximum_boundary_time_fraction=args.maximum_boundary_time_fraction,
                poll_interval_s=args.poll_interval_seconds,
                operator_supplied_context=conditions,
                driver_version=driver_version,
                started_utc=started_utc,
                stopped_utc=datetime.now(timezone.utc).isoformat(),
                stop_reason=stop_reason,
                stop_signal_number=stop_signal_number,
                capture_error=capture_error,
                opening_device_state=opening_device_state,
                closing_device_state=closing_device_state,
            )
            try:
                _write_receipt(output, receipt)
            except OSError as exc:
                print(f"ERROR: {exc}", file=sys.stderr)
                pending_path = getattr(exc, "pending_path", None)
                if pending_path is not None:
                    print(
                        f"Fsynced pending receipt retained at: {pending_path}",
                        file=sys.stderr,
                    )
                return 2
            print(f"Wrote {len(samples)} raw reads to {output}.")
            print(f"Capture stop reason: {stop_reason}")
            if capture_error is not None:
                print(f"Capture error: {capture_error}", file=sys.stderr)
            qualification_exit_code = 0
            try:
                calibration = load_energy_counter_calibration(output)
            except ValueError as exc:
                print(
                    f"INCOMPLETE: retained receipt is not qualifying: {exc}",
                    file=sys.stderr,
                )
                qualification_exit_code = 3
            else:
                print(
                    f"Qualifying span: {calibration.calibration_observation_span_s:.9g} s. "
                    f"Derived minimum window: {calibration.minimum_window_s:.9g} s."
                )
                condition_detail = (
                    f" ({calibration.condition_evidence_reason})"
                    if calibration.condition_evidence_reason
                    else ""
                )
                print(
                    "Condition evidence: "
                    f"{calibration.condition_evidence_status}{condition_detail}."
                )
                if calibration.condition_evidence_status != "captured":
                    print(
                        "INCOMPLETE: retained receipt condition evidence is "
                        f"{calibration.condition_evidence_status}{condition_detail}.",
                        file=sys.stderr,
                    )
                    qualification_exit_code = 3
            if signal_exit_code is not None:
                return signal_exit_code
            if capture_exit_code:
                return capture_exit_code
            return qualification_exit_code
    finally:
        if nvml_initialized:
            pynvml.nvmlShutdown()


if __name__ == "__main__":
    raise SystemExit(main())
