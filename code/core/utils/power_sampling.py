"""NVML power and cumulative-energy measurement utilities."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import threading
import time
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Literal, Optional, Tuple, TypeVar

import torch

from core.profiling.gpu_telemetry import normalize_gpu_uuid, resolve_nvml_device_handle
from core.utils.cooperative_subprocess import defer_process_signals

try:
    import pynvml  # type: ignore
except ImportError:  # pragma: no cover - optional for CPU-only callers
    pynvml = None  # type: ignore

_NVML_INITIALIZED = False
_WorkResult = TypeVar("_WorkResult")


@dataclass(frozen=True)
class _EnergyReading:
    device_uuid: str
    energy_millijoules: Optional[int]
    timestamp_s: float
    unsupported_reason: Optional[str] = None


@dataclass(frozen=True)
class EnergyCounterCalibration:
    """Observed cumulative-counter cadence and its accepted boundary budget.

    Each retained transition is bracketed by its preceding poll and first changed
    poll. An adjacent transition interval is bounded above from the prior
    transition's preceding poll to the next transition's first changed poll. The
    maximum of those bounds applies only to the retained calibration conditions.
    The minimum window covers two bounded periods divided by the accepted fraction
    of boundary time. This is a time-scope bound. It is not a bound on energy error
    when power varies.
    """

    device_uuid: str
    observed_max_update_period_s: float
    maximum_boundary_time_fraction: float
    calibration_observation_span_s: float
    source: str
    source_sha256: Optional[str] = None
    calibration_sample_count: Optional[int] = None
    observed_transition_count: Optional[int] = None
    condition_evidence_status: str = "legacy_unavailable"
    condition_evidence_reason: Optional[str] = None
    driver_version: Optional[str] = None
    configured_power_limit_watts: Optional[float] = None
    enforced_power_limit_watts: Optional[float] = None
    capture_stop_reason: Optional[str] = None
    capture_error: Optional[str] = None

    def __post_init__(self) -> None:
        device_uuid = normalize_gpu_uuid(self.device_uuid)
        if device_uuid is None:
            raise ValueError("Energy counter calibration requires a device UUID.")
        if (
            not math.isfinite(self.observed_max_update_period_s)
            or self.observed_max_update_period_s <= 0
        ):
            raise ValueError("Observed energy counter update period must be positive and finite.")
        if (
            not math.isfinite(self.maximum_boundary_time_fraction)
            or not 0 < self.maximum_boundary_time_fraction < 1
        ):
            raise ValueError(
                "Maximum counter boundary-time fraction must be between zero and one."
            )
        if (
            not math.isfinite(self.calibration_observation_span_s)
            or self.calibration_observation_span_s <= 0
        ):
            raise ValueError(
                "Energy counter calibration observation span must be positive and finite."
            )
        if self.calibration_observation_span_s < self.minimum_window_s:
            raise ValueError(
                "Energy counter calibration observation span "
                f"{self.calibration_observation_span_s:.9g} s is shorter than the derived "
                f"minimum window {self.minimum_window_s:.9g} s."
            )
        if not self.source.strip():
            raise ValueError("Energy counter calibration requires a source receipt.")
        if self.source_sha256 is not None and (
            len(self.source_sha256) != 64
            or any(character not in "0123456789abcdef" for character in self.source_sha256)
        ):
            raise ValueError("Energy counter calibration SHA-256 is invalid.")
        for field_name, value in (
            ("calibration_sample_count", self.calibration_sample_count),
            ("observed_transition_count", self.observed_transition_count),
        ):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value <= 0
            ):
                raise ValueError(f"{field_name} must be a positive integer when supplied.")
        if self.condition_evidence_status not in {
            "legacy_unavailable",
            "captured",
            "incomplete",
        }:
            raise ValueError("Energy counter calibration condition evidence status is invalid.")
        if self.condition_evidence_status == "legacy_unavailable":
            if self.condition_evidence_reason is None:
                object.__setattr__(
                    self,
                    "condition_evidence_reason",
                    "The legacy calibration receipt does not record driver and "
                    "power-limit conditions.",
                )
        elif self.condition_evidence_status == "incomplete":
            if not self.condition_evidence_reason:
                raise ValueError(
                    "Incomplete calibration condition evidence requires a reason."
                )
        else:
            if not self.driver_version or not self.driver_version.strip():
                raise ValueError(
                    "Captured calibration condition evidence requires a driver version."
                )
            for field_name, value in (
                ("configured_power_limit_watts", self.configured_power_limit_watts),
                ("enforced_power_limit_watts", self.enforced_power_limit_watts),
            ):
                if value is None or not math.isfinite(value) or value <= 0:
                    raise ValueError(
                        f"Captured calibration condition evidence requires {field_name}."
                    )
        object.__setattr__(self, "device_uuid", device_uuid)

    @property
    def required_window_periods(self) -> float:
        return 2.0 / self.maximum_boundary_time_fraction

    @property
    def minimum_window_s(self) -> float:
        return self.observed_max_update_period_s * self.required_window_periods


def load_energy_counter_calibration(path: Path | str) -> EnergyCounterCalibration:
    """Load an exact device calibration receipt without inventing a cadence."""

    receipt_path = Path(path).expanduser().resolve()
    raw_bytes = receipt_path.read_bytes()
    try:
        payload = json.loads(raw_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid energy counter calibration JSON at {receipt_path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("Energy counter calibration requires schema_version 1.")
    schema_version = payload.get("schema_version")
    if (
        isinstance(schema_version, bool)
        or not isinstance(schema_version, int)
        or schema_version != 1
    ):
        raise ValueError("Energy counter calibration requires schema_version 1.")
    samples = payload.get("counter_samples")
    if not isinstance(samples, list) or len(samples) < 3:
        raise ValueError(
            "Energy counter calibration requires at least three raw counter_samples."
        )
    parsed_samples: List[Tuple[float, int, float, float]] = []
    for index, raw_sample in enumerate(samples):
        if not isinstance(raw_sample, dict):
            raise ValueError(f"Energy counter sample {index} is not an object.")
        timestamp = raw_sample.get("monotonic_s")
        energy = raw_sample.get("energy_millijoules")
        if (
            isinstance(timestamp, bool)
            or not isinstance(timestamp, (int, float))
            or not math.isfinite(float(timestamp))
        ):
            raise ValueError(f"Energy counter sample {index} has an invalid monotonic_s.")
        if isinstance(energy, bool) or not isinstance(energy, int) or energy < 0:
            raise ValueError(
                f"Energy counter sample {index} has invalid energy_millijoules."
            )
        start_field = "query_started_monotonic_s"
        finish_field = "query_finished_monotonic_s"
        if (start_field in raw_sample) != (finish_field in raw_sample):
            raise ValueError(f"Energy counter sample {index} requires both query timestamps.")
        query_start = raw_sample.get(start_field, timestamp)
        query_finish = raw_sample.get(finish_field, timestamp)
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            for value in (query_start, query_finish)
        ) or not query_start <= timestamp <= query_finish:
            raise ValueError(f"Energy counter sample {index} has an invalid query interval.")
        parsed_samples.append((float(timestamp), energy, float(query_start), float(query_finish)))
    if any(
        right[0] <= left[0]
        for left, right in zip(parsed_samples, parsed_samples[1:], strict=False)
    ):
        raise ValueError("Energy counter sample timestamps must be strictly increasing.")
    if any(
        right[1] < left[1]
        for left, right in zip(parsed_samples, parsed_samples[1:], strict=False)
    ):
        raise ValueError("Energy counter samples must not decrease.")
    transition_brackets = [
        (preceding_query_start, changed_query_finish)
        for (_, old_counter, preceding_query_start, _), (_, new_counter, _, changed_query_finish)
        in zip(parsed_samples, parsed_samples[1:], strict=False)
        if new_counter > old_counter
    ]
    if len(transition_brackets) < 2:
        raise ValueError(
            "Energy counter calibration requires at least two observed counter transitions."
        )
    observed_interval_upper_bounds = [
        next_first_changed_s - prior_preceding_poll_s
        for (prior_preceding_poll_s, _), (_, next_first_changed_s) in zip(
            transition_brackets,
            transition_brackets[1:],
            strict=False,
        )
    ]
    calibration_observation_span_s = parsed_samples[-1][3] - parsed_samples[0][2]
    boundary_fraction = payload.get("maximum_boundary_time_fraction")
    if isinstance(boundary_fraction, bool) or not isinstance(boundary_fraction, (int, float)):
        raise ValueError(
            "Energy counter calibration requires numeric maximum_boundary_time_fraction."
        )
    condition_bundle_present = (
        "capture_metadata" in payload or "device_state_boundaries" in payload
    )
    condition_status = "legacy_unavailable"
    condition_reason: Optional[str] = None
    driver_version: Optional[str] = None
    configured_power_limit_watts: Optional[float] = None
    enforced_power_limit_watts: Optional[float] = None
    capture_stop_reason: Optional[str] = None
    capture_error: Optional[str] = None
    if condition_bundle_present:
        condition_errors: List[str] = []
        capture_metadata = payload.get("capture_metadata")
        if isinstance(capture_metadata, dict):
            raw_driver_version = capture_metadata.get("nvml_driver_version")
            if isinstance(raw_driver_version, str) and raw_driver_version.strip():
                driver_version = raw_driver_version.strip()
            else:
                condition_errors.append("capture driver version is unavailable")
            raw_stop_reason = capture_metadata.get("stop_reason")
            if isinstance(raw_stop_reason, str) and raw_stop_reason.strip():
                capture_stop_reason = raw_stop_reason.strip()
            elif raw_stop_reason is not None:
                condition_errors.append("capture stop reason is invalid")
            raw_capture_error = capture_metadata.get("capture_error")
            if isinstance(raw_capture_error, str) and raw_capture_error.strip():
                capture_error = raw_capture_error.strip()
                condition_errors.append(f"capture reported an error: {capture_error}")
            elif raw_capture_error is not None:
                condition_errors.append("capture error is invalid")
            if (
                capture_stop_reason in {"nvml_read_error", "capture_error"}
                and capture_error is None
            ):
                condition_errors.append(
                    f"capture stopped because of {capture_stop_reason}"
                )
        else:
            condition_errors.append("capture metadata is unavailable")

        boundaries = payload.get("device_state_boundaries")
        if not isinstance(boundaries, dict):
            condition_errors.append("device state boundaries are unavailable")
        else:
            stable_limits: Dict[str, float] = {}
            for field_name, label in (
                ("configured_power_limit_watts", "configured power limit"),
                ("enforced_power_limit_watts", "enforced power limit"),
            ):
                values: List[float] = []
                for boundary_name in ("opening", "closing"):
                    boundary = boundaries.get(boundary_name)
                    raw_field = (
                        boundary.get(field_name)
                        if isinstance(boundary, dict)
                        else None
                    )
                    raw_value = (
                        raw_field.get("value")
                        if isinstance(raw_field, dict)
                        and raw_field.get("status") == "observed"
                        else None
                    )
                    if (
                        isinstance(raw_value, bool)
                        or not isinstance(raw_value, (int, float))
                        or not math.isfinite(float(raw_value))
                        or float(raw_value) <= 0
                    ):
                        condition_errors.append(
                            f"{boundary_name} {label} is unavailable"
                        )
                        values = []
                        break
                    values.append(float(raw_value))
                if len(values) == 2:
                    if not math.isclose(values[0], values[1], rel_tol=0.0, abs_tol=1e-9):
                        condition_errors.append(
                            f"{label} changed between opening and closing"
                        )
                    else:
                        stable_limits[field_name] = values[0]
            configured_power_limit_watts = stable_limits.get(
                "configured_power_limit_watts"
            )
            enforced_power_limit_watts = stable_limits.get(
                "enforced_power_limit_watts"
            )
        if condition_errors:
            condition_status = "incomplete"
            condition_reason = ". ".join(condition_errors)
        else:
            condition_status = "captured"
    return EnergyCounterCalibration(
        device_uuid=str(payload.get("device_uuid") or ""),
        observed_max_update_period_s=max(observed_interval_upper_bounds),
        maximum_boundary_time_fraction=float(boundary_fraction),
        calibration_observation_span_s=calibration_observation_span_s,
        source=str(receipt_path),
        source_sha256=hashlib.sha256(raw_bytes).hexdigest(),
        calibration_sample_count=len(parsed_samples),
        observed_transition_count=len(transition_brackets),
        condition_evidence_status=condition_status,
        condition_evidence_reason=condition_reason,
        driver_version=driver_version,
        configured_power_limit_watts=configured_power_limit_watts,
        enforced_power_limit_watts=enforced_power_limit_watts,
        capture_stop_reason=capture_stop_reason,
        capture_error=capture_error,
    )


def _initialize_nvml() -> None:
    if pynvml is None:
        raise RuntimeError("NVML power sampling requires pynvml (nvidia-ml-py).")
    try:
        pynvml.nvmlInit()
    except Exception as exc:
        raise RuntimeError(f"NVML initialization failed: {exc}") from exc


def ensure_nvml_initialized() -> None:
    global _NVML_INITIALIZED
    if _NVML_INITIALIZED:
        return
    _initialize_nvml()
    _NVML_INITIALIZED = True


def shutdown_nvml() -> None:
    global _NVML_INITIALIZED
    if not _NVML_INITIALIZED:
        return
    try:
        pynvml.nvmlShutdown()
    except Exception as exc:
        raise RuntimeError(f"NVML shutdown failed: {exc}") from exc
    _NVML_INITIALIZED = False


def resolve_cuda_nvml_handle(nvml_module, logical_index: int):
    """Use the selected CUDA device's UUID when looking up its NVML handle."""
    props = torch.cuda.get_device_properties(logical_index)
    cuda_uuid = getattr(props, "uuid", None)
    try:
        return resolve_nvml_device_handle(nvml_module, logical_index, cuda_device_uuid=cuda_uuid)
    except nvml_module.NVMLError_NotFound:
        # A bare CUDA UUID can belong to a full GPU or a MIG instance.
        normalized = normalize_gpu_uuid(cuda_uuid)
        raw_uuid = cuda_uuid.decode() if isinstance(cuda_uuid, bytes) else str(cuda_uuid)
        if (
            normalized is None
            or not normalized.startswith("GPU-")
            or raw_uuid.strip().startswith("GPU-")
        ):
            raise
        return resolve_nvml_device_handle(
            nvml_module, logical_index, cuda_device_uuid=f"MIG-{normalized[4:]}",
        )


def resolve_full_cuda_nvml_device(
    nvml_module,
    logical_index: int,
) -> Tuple[Any, str]:
    """Resolve a CUDA device to its full-GPU NVML handle and canonical UUID."""

    handle = resolve_cuda_nvml_handle(nvml_module, logical_index)
    nvml_uuid = normalize_gpu_uuid(nvml_module.nvmlDeviceGetUUID(handle))
    if nvml_uuid is None:
        raise RuntimeError("NVML returned an empty UUID for the selected CUDA device")
    if nvml_uuid.startswith("MIG-"):
        raise RuntimeError(
            "The selected CUDA device is a MIG instance. This operation requires "
            "a full CUDA GPU."
        )
    return handle, nvml_uuid


class PowerSampler:
    """Measure selected GPUs without attributing energy from unrelated devices.

    NVML's cumulative counter is the primary source for attributed energy. A
    UUID-bound receipt supplies the observed counter cadence and accepted boundary
    budget. Power samples remain a labeled peak-power diagnostic and an explicitly
    unqualified fallback for callers that do not request attributed energy.
    """

    def __init__(
        self,
        gpu_indices: Iterable[int],
        interval: float,
        *,
        index_kind: Literal["physical", "logical"] = "physical",
        energy_counter_calibration: Optional[EnergyCounterCalibration] = None,
    ) -> None:
        if index_kind not in {"physical", "logical"}:
            raise ValueError(f"Unsupported GPU index kind: {index_kind!r}")
        if not math.isfinite(interval) or interval <= 0:
            raise ValueError("Power sampling interval must be positive and finite.")
        self.interval = interval
        self.gpu_indices = list(gpu_indices)
        self.samples: List[tuple[float, List[float], float]] = []
        self._sample_monotonic_s: List[float] = []
        self._thread: Optional[threading.Thread] = None
        self._stop_event: Optional[threading.Event] = None
        self._error: Optional[BaseException] = None
        self._error_lock = threading.Lock()
        self._handles = []
        self._device_uuids: List[str] = []
        self._energy_start: List[_EnergyReading] = []
        self._energy_end: List[_EnergyReading] = []
        self._energy_counter_calibration = energy_counter_calibration
        self._power_limit_control_active = False
        self._clock_event_reason_samples: List[List[int]] = []
        self._clock_event_reason_sources: List[Optional[str]] = []
        self._clock_event_reason_errors: List[Optional[str]] = []
        self._active_power_limit_receipt: Optional[Dict[str, object]] = None
        self._measurement_driver_version: Optional[str] = None
        self._measurement_driver_version_reason: Optional[str] = None
        self._measurement_start_power_limits: List[Dict[str, object]] = []
        self._measurement_stop_power_limits: List[Dict[str, object]] = []
        self._attributed_energy_requested = False
        self._last_metrics: Optional[Dict[str, object]] = None
        self._closed = False
        with ExitStack() as session:
            if self.gpu_indices:
                _initialize_nvml()
                session.callback(pynvml.nvmlShutdown)
                if index_kind == "logical":
                    self._handles = [resolve_cuda_nvml_handle(pynvml, idx) for idx in self.gpu_indices]
                else:
                    self._handles = [pynvml.nvmlDeviceGetHandleByIndex(idx) for idx in self.gpu_indices]
                for handle in self._handles:
                    device_uuid = normalize_gpu_uuid(pynvml.nvmlDeviceGetUUID(handle))
                    if device_uuid is None:
                        raise RuntimeError("NVML returned an empty UUID for a sampled GPU")
                    self._device_uuids.append(device_uuid)
            self._session = session.pop_all()
        self._reset_power_cap_observations()

    def __enter__(self) -> PowerSampler:
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def device_handle(self, gpu_index: int):
        """Return the handle for a configured GPU for the life of this sampler."""
        if self._closed:
            raise RuntimeError("PowerSampler is closed.")
        return self._handles[self.gpu_indices.index(gpu_index)]

    @property
    def last_metrics(self) -> Optional[Dict[str, object]]:
        """Return the most recent completed measurement, if any."""
        return self._last_metrics

    @property
    def device_uuids(self) -> Tuple[str, ...]:
        """Return the exact NVML UUIDs selected by this sampler."""
        return tuple(self._device_uuids)

    def set_energy_counter_calibration(
        self,
        calibration: Optional[EnergyCounterCalibration],
    ) -> None:
        """Select the receipt for the next measurement while the sampler is idle."""
        if self._closed:
            raise RuntimeError("PowerSampler is closed.")
        if self._thread is not None:
            raise RuntimeError("Cannot change energy calibration during a measurement.")
        self._energy_counter_calibration = calibration

    @contextmanager
    def control_power_limit(
        self, gpu_index: int,
    ) -> Iterator[Callable[[float], Dict[str, object]]]:
        """Keep temporary cap changes and restoration on the sampled GPU."""
        handle = self.device_handle(gpu_index)
        original_limit = pynvml.nvmlDeviceGetPowerManagementLimit(handle)
        mutation_attempted = False
        self._power_limit_control_active = True

        def set_limit(limit_watts: float) -> Dict[str, object]:
            nonlocal mutation_attempted
            self._reset_power_cap_observations()
            min_limit, max_limit = pynvml.nvmlDeviceGetPowerManagementLimitConstraints(handle)
            limit_mw = int(limit_watts * 1000)
            if limit_mw < min_limit or limit_mw > max_limit:
                raise ValueError(
                    f"Requested power limit {limit_watts:.1f} W outside supported range "
                    f"{min_limit / 1000:.1f}-{max_limit / 1000:.1f} W."
                )
            # A setter can change the cap before reporting an error.
            mutation_attempted = True
            pynvml.nvmlDeviceSetPowerManagementLimit(handle, limit_mw)
            configured_limit = int(pynvml.nvmlDeviceGetPowerManagementLimit(handle))
            if configured_limit != limit_mw:
                raise RuntimeError(
                    f"GPU {gpu_index} power limit read-back failed: requested {limit_mw} mW, "
                    f"observed {configured_limit} mW."
                )
            receipt: Dict[str, object] = {
                "device_uuid": self._device_uuids[self.gpu_indices.index(gpu_index)],
                "requested_limit_watts": limit_mw / 1000.0,
                "configured_limit_watts": configured_limit / 1000.0,
                "enforced_limit_watts": None,
                "minimum_limit_watts": min_limit / 1000.0,
                "maximum_limit_watts": max_limit / 1000.0,
                "configured_matches_requested": True,
            }
            enforced_reader = getattr(pynvml, "nvmlDeviceGetEnforcedPowerLimit", None)
            if enforced_reader is None:
                receipt["enforced_limit_reason"] = (
                    "pynvml does not expose nvmlDeviceGetEnforcedPowerLimit"
                )
            else:
                try:
                    receipt["enforced_limit_watts"] = int(enforced_reader(handle)) / 1000.0
                except Exception as exc:
                    receipt["enforced_limit_reason"] = (
                        f"NVML enforced power limit read failed: {exc}"
                    )
            self._active_power_limit_receipt = receipt
            return receipt

        try:
            yield set_limit
        finally:
            try:
                if mutation_attempted:
                    with defer_process_signals():
                        try:
                            self._stop_worker()
                        finally:
                            pynvml.nvmlDeviceSetPowerManagementLimit(handle, int(original_limit))
                            restored = pynvml.nvmlDeviceGetPowerManagementLimit(handle)
                            if restored != original_limit:
                                raise RuntimeError(
                                    f"GPU {gpu_index} power limit restoration failed: "
                                    f"expected {original_limit} mW, observed {restored} mW."
                                )
            finally:
                self._power_limit_control_active = False
                self._active_power_limit_receipt = None

    def _condition_receipt_required(self) -> bool:
        calibration = self._energy_counter_calibration
        return self._power_limit_control_active or (
            calibration is not None
            and calibration.condition_evidence_status != "legacy_unavailable"
        )

    def _read_measurement_driver_version(self) -> None:
        self._measurement_driver_version = None
        self._measurement_driver_version_reason = None
        reader = getattr(pynvml, "nvmlSystemGetDriverVersion", None)
        if not callable(reader):
            self._measurement_driver_version_reason = (
                "pynvml does not expose nvmlSystemGetDriverVersion"
            )
            return
        try:
            raw_version = reader()
            if isinstance(raw_version, bytes):
                raw_version = raw_version.decode("utf-8")
            version = str(raw_version).strip()
            if not version:
                raise ValueError("NVML returned an empty driver version")
            self._measurement_driver_version = version
        except Exception as exc:
            self._measurement_driver_version_reason = (
                f"NVML driver version read failed: {exc}"
            )

    def _read_measurement_power_limits(self) -> List[Dict[str, object]]:
        states: List[Dict[str, object]] = []
        configured_reader = getattr(pynvml, "nvmlDeviceGetPowerManagementLimit", None)
        enforced_reader = getattr(pynvml, "nvmlDeviceGetEnforcedPowerLimit", None)
        for handle, device_uuid in zip(self._handles, self._device_uuids):
            state: Dict[str, object] = {"device_uuid": device_uuid}
            if not callable(configured_reader):
                state["configured_limit_watts"] = None
                state["configured_limit_reason"] = (
                    "pynvml does not expose nvmlDeviceGetPowerManagementLimit"
                )
            else:
                try:
                    state["configured_limit_watts"] = (
                        int(configured_reader(handle)) / 1000.0
                    )
                except Exception as exc:
                    state["configured_limit_watts"] = None
                    state["configured_limit_reason"] = (
                        f"NVML configured power limit read failed: {exc}"
                    )
            if not callable(enforced_reader):
                state["enforced_limit_watts"] = None
                state["enforced_limit_reason"] = (
                    "pynvml does not expose nvmlDeviceGetEnforcedPowerLimit"
                )
            else:
                try:
                    state["enforced_limit_watts"] = (
                        int(enforced_reader(handle)) / 1000.0
                    )
                except Exception as exc:
                    state["enforced_limit_watts"] = None
                    state["enforced_limit_reason"] = (
                        f"NVML enforced power limit read failed: {exc}"
                    )
            states.append(state)
        return states

    def _copy_active_cap_bracket(
        self,
        boundary: str,
        states: List[Dict[str, object]],
    ) -> None:
        receipt = self._active_power_limit_receipt
        if receipt is None:
            return
        device_uuid = receipt.get("device_uuid")
        state = next(
            (item for item in states if item.get("device_uuid") == device_uuid),
            None,
        )
        if state is None:
            receipt[f"measurement_{boundary}_configured_limit_watts"] = None
            receipt[f"measurement_{boundary}_configured_limit_reason"] = (
                "the controlled device was absent from the measurement bracket"
            )
            receipt[f"measurement_{boundary}_enforced_limit_watts"] = None
            receipt[f"measurement_{boundary}_enforced_limit_reason"] = (
                "the controlled device was absent from the measurement bracket"
            )
            return
        for limit_kind in ("configured", "enforced"):
            value_key = f"{limit_kind}_limit_watts"
            reason_key = f"{limit_kind}_limit_reason"
            receipt[f"measurement_{boundary}_{value_key}"] = state.get(value_key)
            if reason_key in state:
                receipt[f"measurement_{boundary}_{reason_key}"] = state[reason_key]

    def start(self, *, attributed_energy: bool = False) -> None:
        if self._closed:
            raise RuntimeError("PowerSampler is closed.")
        if self._thread is not None:
            raise RuntimeError("PowerSampler already running.")
        self._error = None
        self.samples = []
        self._sample_monotonic_s = []
        self._last_metrics = None
        self._attributed_energy_requested = attributed_energy
        self._energy_start = []
        self._energy_end = []
        self._measurement_driver_version = None
        self._measurement_driver_version_reason = None
        self._measurement_start_power_limits = []
        self._measurement_stop_power_limits = []
        self._reset_power_cap_observations()
        self._sample_once()
        self._stop_event = threading.Event()
        thread = threading.Thread(target=self._run, daemon=True)
        thread.start()
        self._thread = thread
        if self._condition_receipt_required():
            calibration = self._energy_counter_calibration
            if (
                calibration is not None
                and calibration.condition_evidence_status != "legacy_unavailable"
            ):
                self._read_measurement_driver_version()
            self._measurement_start_power_limits = (
                self._read_measurement_power_limits()
            )
            self._copy_active_cap_bracket(
                "start",
                self._measurement_start_power_limits,
            )
        if attributed_energy:
            try:
                self._energy_start = self._read_total_energy()
            except BaseException:
                self._stop_worker()
                raise

    def stop(
        self,
        *,
        work_elapsed_s: Optional[float] = None,
        work_units: Optional[float] = None,
        work_unit: Optional[str] = None,
        completed: bool = True,
        require_valid_energy: bool = False,
    ) -> Dict[str, object]:
        was_running = self._thread is not None
        try:
            if was_running and self._attributed_energy_requested:
                self._energy_end = self._read_total_energy()
            if was_running and self._condition_receipt_required():
                self._measurement_stop_power_limits = (
                    self._read_measurement_power_limits()
                )
                self._copy_active_cap_bracket(
                    "stop",
                    self._measurement_stop_power_limits,
                )
        finally:
            self._stop_worker()
        self._raise_if_error()
        if was_running:
            self._sample_once()
        metrics = self._build_metrics(
            work_elapsed_s=work_elapsed_s,
            work_units=work_units,
            work_unit=work_unit,
            completed=completed,
            require_valid_energy=require_valid_energy,
        )
        self._last_metrics = metrics
        return metrics

    def close(self) -> None:
        """Stop sampling and release this sampler's NVML reference."""
        if self._closed:
            return
        try:
            self._stop_worker()
        finally:
            self._closed = True
            self._handles.clear()
            self._session.close()

    def _stop_worker(self) -> None:
        if self._thread is None:
            return
        if self._stop_event is None:
            raise RuntimeError("PowerSampler stop requested without an active stop event")
        self._stop_event.set()
        self._thread.join()
        self._thread = None
        self._stop_event = None

    def _run(self) -> None:
        if self._stop_event is None:
            raise RuntimeError("PowerSampler worker started without a stop event")
        try:
            while not self._stop_event.wait(self.interval):
                self._sample_once(observe_power_cap_event=True)
        except BaseException as exc:
            self._record_error(exc)
            self._stop_event.set()

    def _sample_once(self, *, observe_power_cap_event: bool = False) -> None:
        timestamp = time.time()
        monotonic_s = time.perf_counter()
        per_device: List[float] = []
        total_power = 0.0
        for position, handle in enumerate(self._handles):
            milliwatts = pynvml.nvmlDeviceGetPowerUsage(handle)
            watts = milliwatts / 1000.0
            per_device.append(float(watts))
            total_power += watts
            if self._power_limit_control_active and observe_power_cap_event:
                self._sample_clock_event_reasons(position, handle)
        self.samples.append((timestamp, per_device, total_power))
        self._sample_monotonic_s.append(monotonic_s)

    def _reset_power_cap_observations(self) -> None:
        self._clock_event_reason_samples = [[] for _ in self._handles]
        self._clock_event_reason_sources = [None for _ in self._handles]
        self._clock_event_reason_errors = [None for _ in self._handles]

    def _sample_clock_event_reasons(self, position: int, handle: object) -> None:
        reader = getattr(pynvml, "nvmlDeviceGetCurrentClocksEventReasons", None)
        source = "nvml_current_clocks_event_reasons"
        if reader is None:
            reader = getattr(pynvml, "nvmlDeviceGetCurrentClocksThrottleReasons", None)
            source = "nvml_current_clocks_throttle_reasons_deprecated"
        if reader is None:
            self._clock_event_reason_errors[position] = (
                "pynvml does not expose current clock event reasons"
            )
            return
        try:
            reasons = int(reader(handle))
        except Exception as exc:
            self._clock_event_reason_errors[position] = (
                f"NVML clock event reason read failed: {exc}"
            )
            return
        self._clock_event_reason_sources[position] = source
        self._clock_event_reason_samples[position].append(reasons)

    def _read_total_energy(self) -> List[_EnergyReading]:
        # NVML reports cumulative millijoules since the driver was last reloaded.
        # Pair readings by immutable UUID so a delta cannot cross device identity.
        reader = getattr(pynvml, "nvmlDeviceGetTotalEnergyConsumption", None)
        if reader is None:
            timestamp = time.perf_counter()
            return [
                _EnergyReading(
                    device_uuid=device_uuid,
                    energy_millijoules=None,
                    timestamp_s=timestamp,
                    unsupported_reason=(
                        "pynvml does not expose nvmlDeviceGetTotalEnergyConsumption"
                    ),
                )
                for device_uuid in self._device_uuids
            ]

        readings: List[_EnergyReading] = []
        not_supported_type = getattr(pynvml, "NVMLError_NotSupported", None)
        not_supported_code = getattr(pynvml, "NVML_ERROR_NOT_SUPPORTED", None)
        for handle, device_uuid in zip(self._handles, self._device_uuids):
            before = time.perf_counter()
            try:
                energy_millijoules = int(reader(handle))
            except Exception as exc:
                after = time.perf_counter()
                unsupported = (
                    not_supported_type is not None and isinstance(exc, not_supported_type)
                ) or (
                    not_supported_code is not None
                    and getattr(exc, "value", None) == not_supported_code
                )
                if unsupported:
                    readings.append(
                        _EnergyReading(
                            device_uuid=device_uuid,
                            energy_millijoules=None,
                            timestamp_s=0.5 * (before + after),
                            unsupported_reason="NVML cumulative energy is not supported",
                        )
                    )
                    continue
                raise RuntimeError(
                    f"NVML cumulative energy read failed for {device_uuid}: {exc}"
                ) from exc
            after = time.perf_counter()
            readings.append(
                _EnergyReading(
                    device_uuid=device_uuid,
                    energy_millijoules=energy_millijoules,
                    timestamp_s=0.5 * (before + after),
                )
            )
        return readings

    def _evaluate_calibration_conditions(self) -> Tuple[str, Optional[str]]:
        calibration = self._energy_counter_calibration
        if calibration is None:
            return "not_supplied", None
        if calibration.condition_evidence_status == "legacy_unavailable":
            return "legacy_unavailable", calibration.condition_evidence_reason
        if calibration.condition_evidence_status == "incomplete":
            return "incomplete", calibration.condition_evidence_reason
        if self._measurement_driver_version is None:
            return (
                "unavailable",
                self._measurement_driver_version_reason
                or "measurement driver version is unavailable",
            )

        mismatches: List[str] = []
        if self._measurement_driver_version != calibration.driver_version:
            mismatches.append(
                f"calibration driver version {calibration.driver_version!r} does not match "
                f"measurement driver version {self._measurement_driver_version!r}"
            )
        for boundary, states in (
            ("start", self._measurement_start_power_limits),
            ("stop", self._measurement_stop_power_limits),
        ):
            state = next(
                (
                    item
                    for item in states
                    if item.get("device_uuid") == calibration.device_uuid
                ),
                None,
            )
            if state is None:
                mismatches.append(
                    f"measurement {boundary} power-limit receipt is unavailable"
                )
                continue
            for limit_kind, expected in (
                ("configured", calibration.configured_power_limit_watts),
                ("enforced", calibration.enforced_power_limit_watts),
            ):
                observed = state.get(f"{limit_kind}_limit_watts")
                if observed is None:
                    reason = state.get(f"{limit_kind}_limit_reason") or "unavailable"
                    mismatches.append(
                        f"measurement {boundary} {limit_kind} limit is unavailable: {reason}"
                    )
                elif expected is None:
                    mismatches.append(
                        f"calibration {limit_kind} limit is unavailable"
                    )
                elif not math.isclose(
                    float(observed),
                    float(expected),
                    rel_tol=0.0,
                    abs_tol=1e-9,
                ):
                    mismatches.append(
                        f"measurement {boundary} {limit_kind} limit "
                        f"{float(observed):.1f} W does not match calibration "
                        f"{float(expected):.1f} W"
                    )
        if mismatches:
            return "mismatch", ". ".join(mismatches)
        return "matched", None

    def _build_metrics(
        self,
        *,
        work_elapsed_s: Optional[float],
        work_units: Optional[float],
        work_unit: Optional[str],
        completed: bool,
        require_valid_energy: bool,
    ) -> Dict[str, object]:
        if len(self.samples) < 2:
            raise RuntimeError(
                "PowerSampler requires at least two samples to compute energy metrics."
            )

        totals = [sample[2] for sample in self.samples]
        timestamps = (
            self._sample_monotonic_s
            if len(self._sample_monotonic_s) == len(self.samples)
            else [sample[0] for sample in self.samples]
        )
        duration = timestamps[-1] - timestamps[0]
        condition_status, condition_reason = self._evaluate_calibration_conditions()

        sampled_energy = 0.0
        for idx in range(1, len(self.samples)):
            dt = timestamps[idx] - timestamps[idx - 1]
            sampled_energy += 0.5 * (totals[idx - 1] + totals[idx]) * dt

        sample_intervals = len(self.samples) - 1
        per_device_stats: List[Dict[str, object]] = []
        per_device_series = list(zip(*[sample[1] for sample in self.samples]))
        cumulative_energy = 0.0
        cumulative_avg_watts = 0.0
        cumulative_durations: List[float] = []
        observed_energy_durations: List[float] = []
        counter_periods_covered: List[float] = []
        qualifying_periods_covered: List[float] = []
        minimum_energy_windows: List[float] = []
        power_cap_observations: List[bool] = []
        power_cap_observation_support: List[bool] = []
        power_cap_positive_sample_counts: List[int] = []
        power_cap_event_sample_counts: List[int] = []
        cumulative_supported = bool(self._handles)
        cumulative_reasons: List[str] = []
        for position, (gpu_idx, device_uuid, series) in enumerate(
            zip(self.gpu_indices, self._device_uuids, per_device_series)
        ):
            series_list = list(series)
            sampled_avg = float(sum(series_list) / len(series_list))
            entry: Dict[str, object] = {
                "gpu_index": gpu_idx,
                "device_uuid": device_uuid,
                "sampled_min_watts": float(min(series_list)),
                "sampled_max_watts": float(max(series_list)),
                "sampled_avg_watts": sampled_avg,
                "energy_joules": None,
                "energy_duration_s": None,
                "avg_watts": None,
                "energy_counter_start_millijoules": None,
                "energy_counter_end_millijoules": None,
                "energy_counter_start_timestamp_s": None,
                "energy_counter_end_timestamp_s": None,
                "energy_counter_delta_millijoules": None,
                "energy_counter_delta_joules": None,
                "energy_counter_update_period_s": None,
                "energy_counter_periods_covered": None,
                "qualifying_energy_window_periods_covered": None,
                "required_energy_counter_periods": None,
                "required_energy_window_s": None,
                "maximum_boundary_time_fraction": None,
                "energy_counter_calibration_source": None,
                "energy_counter_calibration_sha256": None,
                "energy_counter_calibration_sample_count": None,
                "energy_counter_observed_transition_count": None,
                "energy_counter_calibration_observation_span_s": None,
                "energy_counter_calibration_capture_stop_reason": None,
                "energy_counter_calibration_capture_error": None,
                "clock_event_reason_source": None,
                "clock_event_reason_samples": [],
                "clock_event_reason_error": None,
                "software_power_cap_event_observed": None,
                "software_power_cap_event_positive_sample_count": None,
                "clock_event_reason_sample_count": None,
                "software_power_cap_event_sample_fraction": None,
                "energy_counter_condition_qualification_status": condition_status,
                "energy_counter_condition_qualification_reason": condition_reason,
                "measurement_start_power_limits": next(
                    (
                        item
                        for item in self._measurement_start_power_limits
                        if item.get("device_uuid") == device_uuid
                    ),
                    None,
                ),
                "measurement_stop_power_limits": next(
                    (
                        item
                        for item in self._measurement_stop_power_limits
                        if item.get("device_uuid") == device_uuid
                    ),
                    None,
                ),
            }
            if self._power_limit_control_active:
                reason_samples = (
                    list(self._clock_event_reason_samples[position])
                    if position < len(self._clock_event_reason_samples)
                    else []
                )
                reason_source = (
                    self._clock_event_reason_sources[position]
                    if position < len(self._clock_event_reason_sources)
                    else None
                )
                reason_error = (
                    self._clock_event_reason_errors[position]
                    if position < len(self._clock_event_reason_errors)
                    else "clock event reason observation was not initialized"
                )
                power_cap_mask = getattr(
                    pynvml,
                    "nvmlClocksEventReasonSwPowerCap",
                    getattr(pynvml, "nvmlClocksThrottleReasonSwPowerCap", 0x4),
                )
                power_cap_observed = any(
                    reason & int(power_cap_mask) for reason in reason_samples
                )
                positive_sample_count = sum(
                    bool(reason & int(power_cap_mask)) for reason in reason_samples
                )
                event_sample_count = len(reason_samples)
                positive_sample_fraction = (
                    positive_sample_count / event_sample_count
                    if event_sample_count
                    else None
                )
                observation_supported = (
                    reason_source is not None
                    and bool(reason_samples)
                    and reason_error is None
                )
                entry["clock_event_reason_source"] = reason_source
                entry["clock_event_reason_samples"] = reason_samples
                entry["clock_event_reason_error"] = reason_error
                entry["software_power_cap_event_observed"] = power_cap_observed
                entry["software_power_cap_event_positive_sample_count"] = (
                    positive_sample_count
                )
                entry["clock_event_reason_sample_count"] = event_sample_count
                entry["software_power_cap_event_sample_fraction"] = (
                    positive_sample_fraction
                )
                power_cap_observations.append(power_cap_observed)
                power_cap_observation_support.append(observation_supported)
                power_cap_positive_sample_counts.append(positive_sample_count)
                power_cap_event_sample_counts.append(event_sample_count)
            calibration = self._energy_counter_calibration
            if calibration is not None:
                entry["energy_counter_update_period_s"] = (
                    calibration.observed_max_update_period_s
                )
                entry["required_energy_counter_periods"] = (
                    calibration.required_window_periods
                )
                entry["required_energy_window_s"] = calibration.minimum_window_s
                entry["maximum_boundary_time_fraction"] = (
                    calibration.maximum_boundary_time_fraction
                )
                entry["energy_counter_calibration_source"] = calibration.source
                entry["energy_counter_calibration_sha256"] = calibration.source_sha256
                entry["energy_counter_calibration_sample_count"] = (
                    calibration.calibration_sample_count
                )
                entry["energy_counter_observed_transition_count"] = (
                    calibration.observed_transition_count
                )
                entry["energy_counter_calibration_observation_span_s"] = (
                    calibration.calibration_observation_span_s
                )
                entry["energy_counter_calibration_capture_stop_reason"] = (
                    calibration.capture_stop_reason
                )
                entry["energy_counter_calibration_capture_error"] = (
                    calibration.capture_error
                )
            if position >= len(self._energy_start) or position >= len(self._energy_end):
                cumulative_supported = False
                cumulative_reasons.append(f"{device_uuid}: cumulative energy window is incomplete")
            else:
                start_reading = self._energy_start[position]
                end_reading = self._energy_end[position]
                entry["energy_counter_start_millijoules"] = (
                    start_reading.energy_millijoules
                )
                entry["energy_counter_end_millijoules"] = end_reading.energy_millijoules
                entry["energy_counter_start_timestamp_s"] = start_reading.timestamp_s
                entry["energy_counter_end_timestamp_s"] = end_reading.timestamp_s
                if (
                    start_reading.device_uuid != device_uuid
                    or end_reading.device_uuid != device_uuid
                ):
                    cumulative_supported = False
                    cumulative_reasons.append(f"{device_uuid}: cumulative energy identity changed")
                elif (
                    start_reading.energy_millijoules is None
                    or end_reading.energy_millijoules is None
                ):
                    cumulative_supported = False
                    reason = (
                        start_reading.unsupported_reason
                        or end_reading.unsupported_reason
                        or "cumulative energy is unavailable"
                    )
                    cumulative_reasons.append(f"{device_uuid}: {reason}")
                else:
                    delta_millijoules = (
                        end_reading.energy_millijoules - start_reading.energy_millijoules
                    )
                    energy_duration = end_reading.timestamp_s - start_reading.timestamp_s
                    entry["energy_counter_delta_millijoules"] = delta_millijoules
                    entry["energy_counter_delta_joules"] = delta_millijoules / 1000.0
                    entry["energy_duration_s"] = float(energy_duration)
                    if delta_millijoules < 0:
                        cumulative_supported = False
                        cumulative_reasons.append(
                            f"{device_uuid}: cumulative energy counter decreased"
                        )
                    elif energy_duration <= 0:
                        cumulative_supported = False
                        cumulative_reasons.append(
                            f"{device_uuid}: cumulative energy duration is not positive"
                        )
                    else:
                        observed_energy_durations.append(energy_duration)
                        device_energy = delta_millijoules / 1000.0
                        if calibration is None:
                            cumulative_supported = False
                            cumulative_reasons.append(
                                f"{device_uuid}: no energy counter calibration receipt was supplied"
                            )
                        elif calibration.device_uuid != device_uuid:
                            cumulative_supported = False
                            cumulative_reasons.append(
                                f"{device_uuid}: calibration UUID {calibration.device_uuid} "
                                "does not match selected UUID"
                            )
                        elif condition_status in {
                            "mismatch",
                            "incomplete",
                            "unavailable",
                        }:
                            cumulative_supported = False
                            cumulative_reasons.append(
                                f"{device_uuid}: calibration condition qualification "
                                f"{condition_status}: {condition_reason or 'unavailable'}"
                            )
                        else:
                            qualifying_duration = energy_duration
                            calibrated_window_duration = energy_duration
                            if (
                                work_elapsed_s is not None
                                and math.isfinite(work_elapsed_s)
                                and work_elapsed_s > 0
                            ):
                                qualifying_duration = min(qualifying_duration, work_elapsed_s)
                                calibrated_window_duration = max(
                                    calibrated_window_duration,
                                    work_elapsed_s,
                                )
                            raw_counter_periods = (
                                energy_duration / calibration.observed_max_update_period_s
                            )
                            qualified_periods = (
                                qualifying_duration / calibration.observed_max_update_period_s
                            )
                            entry["energy_counter_periods_covered"] = raw_counter_periods
                            entry["qualifying_energy_window_periods_covered"] = (
                                qualified_periods
                            )
                            counter_periods_covered.append(raw_counter_periods)
                            qualifying_periods_covered.append(qualified_periods)
                            minimum_energy_windows.append(calibration.minimum_window_s)
                            if (
                                calibrated_window_duration
                                > calibration.calibration_observation_span_s
                            ):
                                cumulative_supported = False
                                cumulative_reasons.append(
                                    f"{device_uuid}: measured work and counter window span "
                                    f"{calibrated_window_duration:.9g} s, which exceeds the "
                                    "retained calibration observation span "
                                    f"{calibration.calibration_observation_span_s:.9g} s"
                                )
                            elif qualifying_duration < calibration.minimum_window_s:
                                cumulative_supported = False
                                cumulative_reasons.append(
                                    f"{device_uuid}: measured work and counter window cover "
                                    f"{qualifying_duration:.9g} s, which is "
                                    "shorter than the calibrated minimum "
                                    f"{calibration.minimum_window_s:.9g} s"
                                )
                            else:
                                cumulative_energy += device_energy
                                cumulative_avg_watts += device_energy / energy_duration
                                cumulative_durations.append(energy_duration)
                                entry["energy_joules"] = float(device_energy)
            per_device_stats.append(entry)

        invalid_reasons: List[str] = []
        if not completed:
            invalid_reasons.append("measured work did not complete")
        if require_valid_energy and work_elapsed_s is None:
            invalid_reasons.append("measured work duration is missing")
        if work_elapsed_s is not None and (
            not math.isfinite(work_elapsed_s) or work_elapsed_s <= 0
        ):
            invalid_reasons.append("measured work duration is not positive and finite")
        if work_units is not None and (not math.isfinite(work_units) or work_units <= 0):
            invalid_reasons.append("measured work amount is not positive and finite")
        if work_units is not None and not work_unit:
            invalid_reasons.append("measured work unit is missing")

        energy_source: Optional[str] = None
        attributed_energy: Optional[float] = None
        attributed_duration: Optional[float] = None
        attributed_avg_watts: Optional[float] = None
        if cumulative_supported:
            energy_source = "nvml_total_energy"
            attributed_energy = float(cumulative_energy)
            attributed_duration = float(max(cumulative_durations))
            attributed_avg_watts = float(cumulative_avg_watts)
            if attributed_energy <= 0:
                invalid_reasons.append("NVML cumulative energy did not advance")
        else:
            invalid_reasons.append("; ".join(cumulative_reasons) or "no NVML cumulative energy reading")

        measurement_valid = not invalid_reasons and attributed_energy is not None
        if measurement_valid and attributed_avg_watts is not None:
            avg_watts: Optional[float] = attributed_avg_watts
        elif require_valid_energy:
            avg_watts = None
            attributed_energy = None
            energy_source = None
        else:
            avg_watts = float(sum(totals) / len(totals))
            attributed_energy = float(sampled_energy)
            attributed_duration = float(duration)
            energy_source = "unqualified_power_samples"

        for entry in per_device_stats:
            device_energy = entry["energy_joules"]
            device_duration = entry["energy_duration_s"]
            if measurement_valid and device_energy is not None and device_duration is not None:
                entry["avg_watts"] = float(device_energy) / float(device_duration)
            elif not require_valid_energy:
                entry["avg_watts"] = entry["sampled_avg_watts"]
            elif not measurement_valid:
                entry["energy_joules"] = None
            entry["min_watts"] = entry["sampled_min_watts"]
            entry["max_watts"] = entry["sampled_max_watts"]

        calibration = self._energy_counter_calibration
        calibration_receipt = (
            {
                "device_uuid": calibration.device_uuid,
                "observed_max_update_period_s": calibration.observed_max_update_period_s,
                "maximum_boundary_time_fraction": calibration.maximum_boundary_time_fraction,
                "required_window_periods": calibration.required_window_periods,
                "minimum_window_s": calibration.minimum_window_s,
                "calibration_observation_span_s": (
                    calibration.calibration_observation_span_s
                ),
                "source": calibration.source,
                "source_sha256": calibration.source_sha256,
                "calibration_sample_count": calibration.calibration_sample_count,
                "observed_transition_count": calibration.observed_transition_count,
                "condition_evidence_status": calibration.condition_evidence_status,
                "condition_evidence_reason": calibration.condition_evidence_reason,
                "driver_version": calibration.driver_version,
                "configured_power_limit_watts": (
                    calibration.configured_power_limit_watts
                ),
                "enforced_power_limit_watts": calibration.enforced_power_limit_watts,
                "capture_stop_reason": calibration.capture_stop_reason,
                "capture_error": calibration.capture_error,
            }
            if calibration is not None
            else None
        )

        return {
            "avg_watts": avg_watts,
            "max_watts": float(max(totals)),
            "min_watts": float(min(totals)),
            "duration_s": attributed_duration,
            "energy_window_duration_s": (
                float(max(observed_energy_durations)) if observed_energy_durations else None
            ),
            "energy_counter_periods_covered": (
                float(min(counter_periods_covered)) if counter_periods_covered else None
            ),
            "qualifying_energy_window_periods_covered": (
                float(min(qualifying_periods_covered))
                if qualifying_periods_covered
                else None
            ),
            "minimum_energy_window_s": (
                float(max(minimum_energy_windows)) if minimum_energy_windows else None
            ),
            "energy_counter_calibration": calibration_receipt,
            "energy_counter_condition_qualification_status": condition_status,
            "energy_counter_condition_qualification_reason": condition_reason,
            "measurement_driver_version": self._measurement_driver_version,
            "measurement_driver_version_reason": (
                self._measurement_driver_version_reason
            ),
            "measurement_start_power_limits": list(
                self._measurement_start_power_limits
            ),
            "measurement_stop_power_limits": list(
                self._measurement_stop_power_limits
            ),
            "device_uuids": list(self._device_uuids),
            "power_cap_observation_supported": (
                bool(power_cap_observation_support)
                and all(power_cap_observation_support)
                if self._power_limit_control_active
                else None
            ),
            "software_power_cap_event_observed": (
                bool(power_cap_observations) and all(power_cap_observations)
                if self._power_limit_control_active
                else None
            ),
            "software_power_cap_event_positive_sample_count": (
                sum(power_cap_positive_sample_counts)
                if self._power_limit_control_active
                else None
            ),
            "clock_event_reason_sample_count": (
                sum(power_cap_event_sample_counts)
                if self._power_limit_control_active
                else None
            ),
            "software_power_cap_event_sample_fraction": (
                sum(power_cap_positive_sample_counts)
                / sum(power_cap_event_sample_counts)
                if self._power_limit_control_active
                and sum(power_cap_event_sample_counts) > 0
                else None
            ),
            "work_elapsed_s": work_elapsed_s,
            "work_units": work_units,
            "work_unit": work_unit,
            "energy_joules": attributed_energy,
            "energy_source": energy_source,
            "measurement_valid": measurement_valid,
            "measurement_reason": "; ".join(invalid_reasons) or None,
            "sample_count": len(self.samples),
            "sample_intervals": sample_intervals,
            "sample_duration_s": float(duration),
            "sampled_avg_watts": float(sum(totals) / len(totals)),
            "sampled_max_watts": float(max(totals)),
            "sampled_min_watts": float(min(totals)),
            "per_device": per_device_stats,
        }

    def _record_error(self, exc: BaseException) -> None:
        with self._error_lock:
            if self._error is None:
                self._error = exc

    def _raise_if_error(self) -> None:
        with self._error_lock:
            if self._error is None:
                return
            raise RuntimeError("NVML power sampling failed.") from self._error


def energy_measurement_receipt_lines(metrics: Dict[str, object]) -> List[str]:
    """Format the identity, boundaries and cadence behind an energy result."""

    lines: List[str] = []
    per_device = metrics.get("per_device")
    entries = per_device if isinstance(per_device, list) else []
    for raw_entry in entries:
        if not isinstance(raw_entry, dict):
            continue
        device_uuid = raw_entry.get("device_uuid")
        lines.append(f"Selected UUID: {device_uuid or 'unavailable'}")
        start = raw_entry.get("energy_counter_start_millijoules")
        end = raw_entry.get("energy_counter_end_millijoules")
        if start is None or end is None:
            lines.append("Counter boundary: unavailable")
        else:
            lines.append(f"Counter boundary: {int(start)} -> {int(end)} mJ")
        start_time = raw_entry.get("energy_counter_start_timestamp_s")
        end_time = raw_entry.get("energy_counter_end_timestamp_s")
        if start_time is not None and end_time is not None:
            lines.append(
                "Counter read timestamps: "
                f"{float(start_time):.9f} -> {float(end_time):.9f} monotonic s"
            )
        energy_duration = raw_entry.get("energy_duration_s")
        update_period = raw_entry.get("energy_counter_update_period_s")
        periods_covered = raw_entry.get("energy_counter_periods_covered")
        qualifying_periods = raw_entry.get(
            "qualifying_energy_window_periods_covered"
        )
        required_window = raw_entry.get("required_energy_window_s")
        required_periods = raw_entry.get("required_energy_counter_periods")
        if energy_duration is not None:
            lines.append(f"Counter window: {float(energy_duration):.9g} s")
        if update_period is None:
            lines.append("Observed counter update period: unavailable")
        else:
            lines.append(f"Observed counter update period: {float(update_period):.9g} s")
        if periods_covered is not None and required_periods is not None:
            lines.append(
                "Counter-window coverage: "
                f"{float(periods_covered):.3f} periods observed"
            )
        if qualifying_periods is not None and required_periods is not None:
            lines.append(
                "Qualifying work and counter coverage: "
                f"{float(qualifying_periods):.3f} periods observed, "
                f"{float(required_periods):.3f} required"
            )
        if required_window is not None:
            lines.append(f"Required counter window: {float(required_window):.9g} s")
        source = raw_entry.get("energy_counter_calibration_source")
        source_sha256 = raw_entry.get("energy_counter_calibration_sha256")
        if source is not None:
            source_text = f"Counter calibration: {source}"
            if source_sha256 is not None:
                source_text += f" (sha256 {source_sha256})"
            lines.append(source_text)
        sample_count = raw_entry.get("energy_counter_calibration_sample_count")
        transition_count = raw_entry.get("energy_counter_observed_transition_count")
        if sample_count is not None and transition_count is not None:
            lines.append(
                "Counter calibration observations: "
                f"{int(sample_count)} reads, {int(transition_count)} transitions"
            )
        calibration_span = raw_entry.get(
            "energy_counter_calibration_observation_span_s"
        )
        if calibration_span is not None:
            lines.append(f"Counter calibration span: {float(calibration_span):.9g} s")
        capture_stop_reason = raw_entry.get(
            "energy_counter_calibration_capture_stop_reason"
        )
        if capture_stop_reason is not None:
            lines.append(f"Calibration capture stop reason: {capture_stop_reason}")
        capture_error = raw_entry.get("energy_counter_calibration_capture_error")
        if capture_error is not None:
            lines.append(f"Calibration capture error: {capture_error}")
        condition_status = raw_entry.get(
            "energy_counter_condition_qualification_status"
        )
        if condition_status is not None:
            lines.append(f"Calibration condition qualification: {condition_status}")
        condition_reason = raw_entry.get(
            "energy_counter_condition_qualification_reason"
        )
        if condition_reason is not None:
            lines.append(f"Calibration condition detail: {condition_reason}")
        for boundary in ("start", "stop"):
            state = raw_entry.get(f"measurement_{boundary}_power_limits")
            if not isinstance(state, dict):
                continue
            for limit_kind in ("configured", "enforced"):
                value = state.get(f"{limit_kind}_limit_watts")
                label = f"Measurement {boundary} {limit_kind} power limit"
                if value is None:
                    reason = state.get(f"{limit_kind}_limit_reason") or "unavailable"
                    lines.append(f"{label}: unavailable ({reason})")
                else:
                    lines.append(f"{label}: {float(value):.1f} W")
        cap_event_observed = raw_entry.get("software_power_cap_event_observed")
        if cap_event_observed is not None:
            event_source = raw_entry.get("clock_event_reason_source")
            event_samples = raw_entry.get("clock_event_reason_samples")
            event_count = len(event_samples) if isinstance(event_samples, list) else 0
            positive_count = raw_entry.get(
                "software_power_cap_event_positive_sample_count"
            )
            recorded_event_count = raw_entry.get("clock_event_reason_sample_count")
            event_fraction = raw_entry.get("software_power_cap_event_sample_fraction")
            if (
                positive_count is not None
                and recorded_event_count is not None
                and event_fraction is not None
            ):
                lines.append(
                    "Software power-cap clock event: "
                    f"{'observed' if bool(cap_event_observed) else 'not observed'} in "
                    f"{int(positive_count)}/{int(recorded_event_count)} samples "
                    f"({float(event_fraction):.1%})"
                )
            else:
                lines.append(
                    "Software power-cap clock event: "
                    f"{'observed' if bool(cap_event_observed) else 'not observed'} "
                    f"across {event_count} samples"
                )
            if event_source is not None:
                lines.append(f"Clock event source: {event_source}")
            event_error = raw_entry.get("clock_event_reason_error")
            if event_error is not None:
                lines.append(f"Clock event observation error: {event_error}")
    driver_version = metrics.get("measurement_driver_version")
    if driver_version is not None:
        lines.append(f"Measurement driver version: {driver_version}")
    elif metrics.get("measurement_driver_version_reason") is not None:
        lines.append(
            "Measurement driver version: unavailable "
            f"({metrics['measurement_driver_version_reason']})"
        )
    sampled_max = metrics.get("sampled_max_watts")
    if sampled_max is None:
        lines.append("Sampled max power: unavailable")
    else:
        lines.append(f"Sampled max power: {float(sampled_max):.1f} W")
    return lines


def power_cap_receipt_lines(receipt: Dict[str, object]) -> List[str]:
    """Format requested, applied and measurement-boundary power limits."""

    lines = [
        f"Requested power limit: {float(receipt['requested_limit_watts']):.1f} W",
        f"Configured power limit: {float(receipt['configured_limit_watts']):.1f} W",
    ]
    enforced = receipt.get("enforced_limit_watts")
    if enforced is None:
        reason = receipt.get("enforced_limit_reason") or "unavailable"
        lines.append(f"Enforced power limit: unavailable ({reason})")
    else:
        lines.append(f"Enforced power limit: {float(enforced):.1f} W")
    for boundary in ("start", "stop"):
        for limit_kind in ("configured", "enforced"):
            value_key = f"measurement_{boundary}_{limit_kind}_limit_watts"
            reason_key = f"measurement_{boundary}_{limit_kind}_limit_reason"
            label = f"Measured {boundary} {limit_kind} power limit"
            value = receipt.get(value_key)
            if value is None:
                reason = receipt.get(reason_key) or "unavailable"
                lines.append(f"{label}: unavailable ({reason})")
            else:
                lines.append(f"{label}: {float(value):.1f} W")
    return lines


def power_cap_comparison_reason(
    receipt: Dict[str, object],
    power: Dict[str, object],
) -> Optional[str]:
    """Return why an observed cap arm cannot support an efficiency comparison."""

    configured = receipt.get("configured_limit_watts")
    if configured is None or receipt.get("configured_matches_requested") is not True:
        return "the configured NVML limit did not match the request"
    enforced = receipt.get("enforced_limit_watts")
    if enforced is None:
        return "the enforced NVML limit was unavailable"
    if float(enforced) != float(configured):
        return (
            f"the enforced NVML limit {float(enforced):.1f} W did not match "
            f"the configured {float(configured):.1f} W"
        )
    requested = float(receipt["requested_limit_watts"])
    for boundary in ("start", "stop"):
        for limit_kind in ("configured", "enforced"):
            value_key = f"measurement_{boundary}_{limit_kind}_limit_watts"
            reason_key = f"measurement_{boundary}_{limit_kind}_limit_reason"
            value = receipt.get(value_key)
            if value is None:
                reason = receipt.get(reason_key) or "unavailable"
                return (
                    f"measurement {boundary} {limit_kind} limit was unavailable: "
                    f"{reason}"
                )
            if not math.isclose(
                float(value),
                requested,
                rel_tol=0.0,
                abs_tol=1e-9,
            ):
                return (
                    f"measurement {boundary} {limit_kind} limit "
                    f"{float(value):.1f} W did not match requested {requested:.1f} W"
                )
    controlled_uuid = receipt.get("device_uuid")
    if not isinstance(controlled_uuid, str) or not controlled_uuid:
        return "the controlled device UUID was unavailable"
    per_device = power.get("per_device")
    entries = per_device if isinstance(per_device, list) else []
    condition_entry = next(
        (
            entry
            for entry in entries
            if isinstance(entry, dict) and entry.get("device_uuid") == controlled_uuid
        ),
        None,
    )
    if condition_entry is None:
        return (
            "calibration condition qualification for the controlled UUID "
            f"{controlled_uuid} was unavailable"
        )
    condition_status = condition_entry.get(
        "energy_counter_condition_qualification_status"
    )
    if condition_status != "matched":
        reason = (
            f"calibration conditions for the controlled UUID {controlled_uuid} are "
            f"{condition_status or 'unavailable'}"
        )
        condition_detail = condition_entry.get(
            "energy_counter_condition_qualification_reason"
        )
        if condition_detail:
            reason += f": {condition_detail}"
        return reason
    if power.get("power_cap_observation_supported") is not True:
        return "NVML clock event observation was unavailable or incomplete"
    if power.get("software_power_cap_event_observed") is not True:
        return "NVML did not report the software power-cap clock event"
    return None


def measure_powered_work(
    sampler: PowerSampler,
    work: Callable[[], _WorkResult],
    *,
    work_units: float,
    work_unit: str,
) -> tuple[_WorkResult, float, Dict[str, object]]:
    """Run one already-warmed workload inside a paired time and energy window."""
    sampler.start(attributed_energy=True)
    started_at = time.perf_counter()
    try:
        result = work()
    except BaseException:
        elapsed_s = time.perf_counter() - started_at
        with defer_process_signals():
            try:
                sampler.stop(
                    work_elapsed_s=elapsed_s,
                    work_units=None,
                    work_unit=work_unit,
                    completed=False,
                    require_valid_energy=True,
                )
            except Exception:
                logging.getLogger(__name__).warning("Failed to close the interrupted energy window", exc_info=True)
        raise
    elapsed_s = time.perf_counter() - started_at
    metrics = sampler.stop(
        work_elapsed_s=elapsed_s,
        work_units=work_units,
        work_unit=work_unit,
        completed=True,
        require_valid_energy=True,
    )
    return result, elapsed_s, metrics
