"""NVML power sampling utilities."""

from __future__ import annotations

import threading
import time
from contextlib import ExitStack, contextmanager
from typing import Any, Callable, Dict, Iterable, Iterator, List, Literal, Optional, Tuple

import torch

from core.profiling.gpu_telemetry import normalize_gpu_uuid, resolve_nvml_device_handle
from core.utils.cooperative_subprocess import defer_process_signals

try:
    import pynvml  # type: ignore
except ImportError:  # pragma: no cover - optional for CPU-only callers
    pynvml = None  # type: ignore

_NVML_INITIALIZED = False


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
    """Sample physical NVML indices by default, or visible logical CUDA indices."""

    def __init__(
        self,
        gpu_indices: Iterable[int],
        interval: float,
        *,
        index_kind: Literal["physical", "logical"] = "physical",
    ) -> None:
        if index_kind not in {"physical", "logical"}:
            raise ValueError(f"Unsupported GPU index kind: {index_kind!r}")
        self.interval = interval
        self.gpu_indices = list(gpu_indices)
        self.samples: List[tuple[float, List[float], float]] = []
        self._thread: Optional[threading.Thread] = None
        self._stop_event: Optional[threading.Event] = None
        self._error: Optional[BaseException] = None
        self._error_lock = threading.Lock()
        self._handles = []
        self._closed = False
        with ExitStack() as session:
            if self.gpu_indices:
                _initialize_nvml()
                session.callback(pynvml.nvmlShutdown)
                if index_kind == "logical":
                    self._handles = [resolve_cuda_nvml_handle(pynvml, idx) for idx in self.gpu_indices]
                else:
                    self._handles = [pynvml.nvmlDeviceGetHandleByIndex(idx) for idx in self.gpu_indices]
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

    def start(self) -> None:
        if self._closed:
            raise RuntimeError("PowerSampler is closed.")
        if self._thread is not None:
            raise RuntimeError("PowerSampler already running.")
        self._error = None
        self.samples = []
        self._sample_once()
        self._stop_event = threading.Event()
        thread = threading.Thread(target=self._run, daemon=True)
        thread.start()
        self._thread = thread

    def stop(self) -> Dict[str, object]:
        was_running = self._thread is not None
        self._stop_worker()
        self._raise_if_error()
        if was_running:
            self._sample_once()
        return self._build_metrics()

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
        per_device: List[float] = []
        total_power = 0.0
        for handle in self._handles:
            milliwatts = pynvml.nvmlDeviceGetPowerUsage(handle)
            watts = milliwatts / 1000.0
            per_device.append(float(watts))
            total_power += watts
        self.samples.append((timestamp, per_device, total_power))

    def _build_metrics(self) -> Dict[str, object]:
        if len(self.samples) < 2:
            raise RuntimeError(
                "PowerSampler requires at least two samples to compute energy metrics."
            )

        totals = [sample[2] for sample in self.samples]
        timestamps = [sample[0] for sample in self.samples]
        duration = timestamps[-1] - timestamps[0]

        energy = 0.0
        for idx in range(1, len(self.samples)):
            dt = timestamps[idx] - timestamps[idx - 1]
            energy += 0.5 * (totals[idx - 1] + totals[idx]) * dt

        per_device_stats: List[Dict[str, float]] = []
        per_device_series = list(zip(*[sample[1] for sample in self.samples]))
        for gpu_idx, series in zip(self.gpu_indices, per_device_series):
            series_list = list(series)
            per_device_stats.append(
                {
                    "gpu_index": gpu_idx,
                    "min_watts": float(min(series_list)),
                    "max_watts": float(max(series_list)),
                    "avg_watts": float(sum(series_list) / len(series_list)),
                }
            )

        return {
            "avg_watts": float(sum(totals) / len(totals)),
            "max_watts": float(max(totals)),
            "min_watts": float(min(totals)),
            "duration_s": float(duration),
            "energy_joules": float(energy),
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
