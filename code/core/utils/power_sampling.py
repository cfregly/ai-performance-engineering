"""NVML power and cumulative-energy measurement utilities."""

from __future__ import annotations

import math
import threading
import time
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, Iterator, List, Literal, Optional, Tuple, TypeVar

import torch

from core.profiling.gpu_telemetry import normalize_gpu_uuid, resolve_nvml_device_handle
from core.utils.cooperative_subprocess import defer_process_signals

try:
    import pynvml  # type: ignore
except ImportError:  # pragma: no cover - optional for CPU-only callers
    pynvml = None  # type: ignore

_NVML_INITIALIZED = False
MIN_SAMPLED_ENERGY_DURATION_S = 2.0
MIN_SAMPLED_ENERGY_INTERVALS = 20
_WorkResult = TypeVar("_WorkResult")


@dataclass(frozen=True)
class _EnergyReading:
    device_uuid: str
    energy_millijoules: Optional[int]
    timestamp_s: float
    unsupported_reason: Optional[str] = None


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

    NVML's cumulative counter is the primary source for attributed energy. Power
    samples remain useful for a peak-power diagnostic and as a fallback only when
    the measured window contains enough duration and observed intervals.
    """

    def __init__(
        self,
        gpu_indices: Iterable[int],
        interval: float,
        *,
        index_kind: Literal["physical", "logical"] = "physical",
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

    @contextmanager
    def control_power_limit(self, gpu_index: int) -> Iterator[Callable[[float], None]]:
        """Keep temporary cap changes and restoration on the sampled GPU."""
        handle = self.device_handle(gpu_index)
        original_limit = pynvml.nvmlDeviceGetPowerManagementLimit(handle)
        mutation_attempted = False

        def set_limit(limit_watts: float) -> None:
            nonlocal mutation_attempted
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

        try:
            yield set_limit
        finally:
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
        self._sample_once()
        self._stop_event = threading.Event()
        thread = threading.Thread(target=self._run, daemon=True)
        thread.start()
        self._thread = thread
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
        if was_running and self._attributed_energy_requested:
            try:
                self._energy_end = self._read_total_energy()
            finally:
                self._stop_worker()
        else:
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
                self._sample_once()
        except BaseException as exc:
            self._record_error(exc)
            self._stop_event.set()

    def _sample_once(self) -> None:
        timestamp = time.time()
        monotonic_s = time.perf_counter()
        per_device: List[float] = []
        total_power = 0.0
        for handle in self._handles:
            milliwatts = pynvml.nvmlDeviceGetPowerUsage(handle)
            watts = milliwatts / 1000.0
            per_device.append(float(watts))
            total_power += watts
        self.samples.append((timestamp, per_device, total_power))
        self._sample_monotonic_s.append(monotonic_s)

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

        sampled_energy = 0.0
        for idx in range(1, len(self.samples)):
            dt = timestamps[idx] - timestamps[idx - 1]
            sampled_energy += 0.5 * (totals[idx - 1] + totals[idx]) * dt

        sample_intervals = len(self.samples) - 1
        sample_contract_met = (
            duration >= MIN_SAMPLED_ENERGY_DURATION_S
            and sample_intervals >= MIN_SAMPLED_ENERGY_INTERVALS
        )

        per_device_stats: List[Dict[str, object]] = []
        per_device_series = list(zip(*[sample[1] for sample in self.samples]))
        cumulative_energy = 0.0
        cumulative_avg_watts = 0.0
        cumulative_durations: List[float] = []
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
            }
            if position >= len(self._energy_start) or position >= len(self._energy_end):
                cumulative_supported = False
                cumulative_reasons.append(f"{device_uuid}: cumulative energy window is incomplete")
            else:
                start_reading = self._energy_start[position]
                end_reading = self._energy_end[position]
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
                        device_energy = delta_millijoules / 1000.0
                        cumulative_energy += device_energy
                        cumulative_avg_watts += device_energy / energy_duration
                        cumulative_durations.append(energy_duration)
                        entry["energy_joules"] = float(device_energy)
                        entry["energy_duration_s"] = float(energy_duration)
            per_device_stats.append(entry)

        invalid_reasons: List[str] = []
        if not completed:
            invalid_reasons.append("measured work did not complete")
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
        elif sample_contract_met:
            energy_source = "sampled_power_trapezoid"
            attributed_energy = float(sampled_energy)
            attributed_duration = float(duration)
            attributed_avg_watts = attributed_energy / attributed_duration
            if attributed_energy <= 0:
                invalid_reasons.append("sampled energy is not positive")
        else:
            unsupported = "; ".join(cumulative_reasons) or "no sampled GPU"
            invalid_reasons.append(
                f"{unsupported}. Sampling fallback requires at least "
                f"{MIN_SAMPLED_ENERGY_DURATION_S:.1f} s and "
                f"{MIN_SAMPLED_ENERGY_INTERVALS} observed intervals, but saw "
                f"{duration:.6f} s and {sample_intervals} intervals"
            )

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

        publish_sample_extrema = sample_contract_met or not require_valid_energy
        for entry in per_device_stats:
            device_energy = entry["energy_joules"]
            device_duration = entry["energy_duration_s"]
            if measurement_valid and device_energy is not None and device_duration is not None:
                entry["avg_watts"] = float(device_energy) / float(device_duration)
            elif not require_valid_energy:
                entry["avg_watts"] = entry["sampled_avg_watts"]
            entry["min_watts"] = entry["sampled_min_watts"] if publish_sample_extrema else None
            entry["max_watts"] = entry["sampled_max_watts"] if publish_sample_extrema else None

        return {
            "avg_watts": avg_watts,
            "max_watts": float(max(totals)) if publish_sample_extrema else None,
            "min_watts": float(min(totals)) if publish_sample_extrema else None,
            "duration_s": attributed_duration,
            "energy_window_duration_s": (
                float(max(cumulative_durations)) if cumulative_durations else None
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
            "sample_contract_met": sample_contract_met,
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
        sampler.stop(
            work_elapsed_s=elapsed_s,
            work_units=None,
            work_unit=work_unit,
            completed=False,
            require_valid_energy=True,
        )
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
