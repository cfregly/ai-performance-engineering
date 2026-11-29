#!/usr/bin/env python3
"""Capture an exact-UUID NVML cumulative-energy calibration receipt."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

from core.utils.power_sampling import load_energy_counter_calibration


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
        energy_millijoules = int(
            nvml.nvmlDeviceGetTotalEnergyConsumption(handle)
        )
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
    observation_conditions: dict[str, str],
    driver_version: str,
    started_utc: str,
    stopped_utc: str,
) -> dict[str, object]:
    return {
        "schema_version": 1,
        "device_uuid": device_uuid,
        "counter_samples": list(samples),
        "maximum_boundary_time_fraction": maximum_boundary_time_fraction,
        "observation_conditions": {
            **observation_conditions,
            "poll_interval_seconds": poll_interval_s,
            "nvml_driver_version": driver_version,
            "capture_started_utc": started_utc,
            "capture_stopped_utc": stopped_utc,
            "stop_reason": "operator_keyboard_interrupt",
        },
    }


def _write_receipt(output: Path, receipt: dict[str, object]) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing receipt: {output}")
    temporary_path: Path | None = None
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
        os.replace(temporary_path, output)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink(missing_ok=True)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Read one GPU's cumulative-energy counter until Ctrl-C. "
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
            "Retained workload or device condition. Only supplied values are written. "
            "Repeat as needed."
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
        import pynvml
    except ImportError as exc:
        print("ERROR: install nvidia-ml-py to capture an NVML receipt.", file=sys.stderr)
        print(str(exc), file=sys.stderr)
        return 2

    started_utc = datetime.now(timezone.utc).isoformat()
    samples: list[dict[str, object]] = []
    pynvml.nvmlInit()
    try:
        handle = _resolve_exact_handle(pynvml, args.device_uuid)
        raw_driver_version = pynvml.nvmlSystemGetDriverVersion()
        if isinstance(raw_driver_version, bytes):
            raw_driver_version = raw_driver_version.decode("utf-8")
        driver_version = str(raw_driver_version)
        print(
            f"Capturing {args.device_uuid} every {args.poll_interval_seconds:g} s. "
            "Press Ctrl-C after the selected conditions are covered."
        )
        try:
            for sample in _iter_energy_samples(
                pynvml,
                handle,
                args.poll_interval_seconds,
            ):
                samples.append(sample)
        except KeyboardInterrupt:
            pass
    finally:
        pynvml.nvmlShutdown()

    receipt = _build_receipt(
        device_uuid=args.device_uuid,
        samples=samples,
        maximum_boundary_time_fraction=args.maximum_boundary_time_fraction,
        poll_interval_s=args.poll_interval_seconds,
        observation_conditions=conditions,
        driver_version=driver_version,
        started_utc=started_utc,
        stopped_utc=datetime.now(timezone.utc).isoformat(),
    )
    _write_receipt(output, receipt)
    print(f"Wrote {len(samples)} raw reads to {output}.")
    try:
        calibration = load_energy_counter_calibration(output)
    except ValueError as exc:
        print(f"INCOMPLETE: retained receipt is not qualifying: {exc}", file=sys.stderr)
        return 3
    print(
        f"Qualifying span: {calibration.calibration_observation_span_s:.9g} s. "
        f"Derived minimum window: {calibration.minimum_window_s:.9g} s."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
