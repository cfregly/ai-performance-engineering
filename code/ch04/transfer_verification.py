"""Complete verification capture for Ch04 transfer benchmarks."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch

from core.benchmark.verification import InputSignature, PrecisionFlags, coerce_input_signature
from core.profiling import gpu_telemetry
from core.utils.power_sampling import resolve_full_cuda_nvml_device


def create_device_distinct_transfer_source(
    numel: int,
    *,
    device: torch.device | str,
    dtype: torch.dtype,
    source_device_id: int,
) -> torch.Tensor:
    """Give every device a disjoint range of source values."""
    if numel <= 0:
        raise ValueError("Transfer sources must be non-empty")
    if source_device_id < 0:
        raise ValueError("Source device IDs must be non-negative")

    source = torch.rand(numel, device=device, dtype=dtype)
    return source.add_(2 * source_device_id)


def synchronize_transfer_devices(device_ids: Sequence[int]) -> None:
    """Wait for all participating CUDA devices before timed work returns."""
    devices = tuple(sorted({int(device_id) for device_id in device_ids}))
    if not devices:
        raise ValueError("At least one transfer device is required")
    for device_id in devices:
        torch.cuda.synchronize(device_id)


def build_peer_cycle_pairs(
    device_ids: Sequence[int],
    can_access_peer: Callable[[int, int], bool],
) -> list[tuple[int, int]]:
    """Build one deterministic peer-access cycle over every visible device."""
    devices = tuple(int(device_id) for device_id in device_ids)
    if len(devices) < 2:
        raise ValueError("At least two devices are required for a transfer cycle")
    if len(set(devices)) != len(devices):
        raise ValueError("Transfer-cycle device IDs must be unique")

    first = devices[0]

    def find_cycle(path: tuple[int, ...], remaining: tuple[int, ...]) -> tuple[int, ...] | None:
        if not remaining:
            return path if can_access_peer(path[-1], first) else None
        source = path[-1]
        for destination in remaining:
            if not can_access_peer(source, destination):
                continue
            next_remaining = tuple(device for device in remaining if device != destination)
            cycle = find_cycle((*path, destination), next_remaining)
            if cycle is not None:
                return cycle
        return None

    cycle = find_cycle((first,), devices[1:])
    if cycle is None:
        raise RuntimeError(
            "SKIPPED: topology-aware transfer requires one peer-access cycle "
            "covering every visible GPU"
        )
    destinations = (*cycle[1:], cycle[0])
    return list(zip(cycle, destinations, strict=True))


class CompleteTransferVerificationMixin:
    """Expose every transfer source and destination without copying in the timed path."""

    _transfer_verify_inputs: dict[str, torch.Tensor]
    _transfer_verify_outputs: dict[str, torch.Tensor]
    _transfer_input_signature: InputSignature | None = None
    _transfer_cuda_devices: list[dict] | None = None

    @staticmethod
    def _device_label(device: torch.device) -> str:
        return str(device).replace(":", "_")

    @classmethod
    def _transfer_name(
        cls,
        index: int,
        source_device: torch.device,
        destination_device: torch.device,
    ) -> str:
        return (
            f"transfer_{index:03d}_"
            f"{cls._device_label(source_device)}_to_"
            f"{cls._device_label(destination_device)}"
        )

    def _verification_transfers(self) -> Sequence[tuple[torch.Tensor, torch.Tensor]]:
        """Return the live source and destination tensors for this workload."""
        raise NotImplementedError

    def prepare_timed_iteration(self) -> None:
        self._transfer_input_signature = None
        devices: set[torch.device] = set()
        for _, destination in self._verification_transfers():
            destination.fill_(float("nan"))
            if destination.is_cuda:
                devices.add(destination.device)
        for device in sorted(devices, key=str):
            torch.cuda.synchronize(device)

    def capture_verification_payload(self) -> None:
        self._capture_complete_transfers(self._verification_transfers())

    def finalize_iteration_metrics(self) -> None:
        self._validate_complete_transfers(self._verification_transfers())

    def _capture_complete_transfers(
        self,
        transfers: Sequence[tuple[torch.Tensor, torch.Tensor]],
    ) -> None:
        self._transfer_input_signature = None
        self._transfer_cuda_devices = None
        inputs, outputs = self._validate_complete_transfers(transfers)
        all_tensors = (*inputs.values(), *outputs.values())
        self._transfer_input_signature = coerce_input_signature(InputSignature(
            shapes={name: tuple(tensor.shape) for name, tensor in inputs.items()},
            dtypes={name: str(tensor.dtype) for name, tensor in inputs.items()},
            batch_size=len(outputs),
            parameter_count=0,
            precision_flags=PrecisionFlags(
                fp16=all(tensor.dtype == torch.float16 for tensor in all_tensors),
                bf16=all(tensor.dtype == torch.bfloat16 for tensor in all_tensors),
                fp8=False,
                tf32=False,
            ),
        ))
        self._transfer_verify_inputs = inputs
        self._transfer_verify_outputs = outputs
        if getattr(self, "multi_gpu_required", False):
            self._transfer_cuda_devices = self._describe_transfer_cuda_devices(
                {tensor.device for tensor in all_tensors if tensor.is_cuda},
            )

    @staticmethod
    def _describe_transfer_cuda_devices(devices: set[torch.device]) -> list[dict]:
        records = []
        nvml = gpu_telemetry.pynvml
        for device in sorted(devices, key=str):
            try:
                properties = torch.cuda.get_device_properties(device)
            except (AssertionError, RuntimeError):
                records.append({"ordinal": device.index})
                continue
            reported_uuid = gpu_telemetry.normalize_gpu_uuid(getattr(properties, "uuid", None))
            device_uuid = reported_uuid.removeprefix("GPU-") if reported_uuid is not None else None
            if nvml is not None and reported_uuid is not None and device.index is not None:
                try:
                    gpu_telemetry._ensure_nvml_initialized()
                    _, full_uuid = resolve_full_cuda_nvml_device(nvml, device.index)
                    if full_uuid == reported_uuid:
                        device_uuid = full_uuid
                except (AssertionError, RuntimeError, nvml.NVMLError):
                    # Keep the raw CUDA identity for diagnostics when it cannot
                    # establish a full-GPU hardware cohort.
                    pass
            records.append({
                "ordinal": device.index,
                "uuid": device_uuid,
                "model": getattr(properties, "name", None),
            })
        return records

    def get_story_metadata(self) -> dict | None:
        metadata = super().get_story_metadata() or {}
        if self._transfer_cuda_devices is not None:
            metadata["transfer_cuda_devices"] = self._transfer_cuda_devices
        return metadata or None

    def _validate_complete_transfers(
        self,
        transfers: Sequence[tuple[torch.Tensor, torch.Tensor]],
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        if not transfers:
            raise RuntimeError("At least one completed transfer is required for verification")

        inputs: dict[str, torch.Tensor] = {}
        outputs: dict[str, torch.Tensor] = {}
        cuda_devices: set[torch.device] = set()
        for index, (source, destination) in enumerate(transfers):
            if not isinstance(source, torch.Tensor) or not isinstance(destination, torch.Tensor):
                raise TypeError("Transfer sources and destinations must be tensors")
            if source.shape != destination.shape or source.dtype != destination.dtype:
                raise RuntimeError(
                    "Transfer source and destination must have identical shapes and dtypes"
                )
            if source.numel() == 0:
                raise RuntimeError("Transfer tensors must be non-empty")

            source_device = source.device
            destination_device = destination.device
            name = self._transfer_name(index, source_device, destination_device)
            inputs[name] = source
            outputs[name] = destination
            if source_device.type == "cuda":
                cuda_devices.add(source_device)
            if destination_device.type == "cuda":
                cuda_devices.add(destination_device)

        for device in sorted(cuda_devices, key=str):
            torch.cuda.synchronize(device)

        for name, destination in outputs.items():
            if torch.isnan(destination).any().item():
                raise RuntimeError(f"Timed transfer left unwritten values in {name}")
            if not torch.equal(destination, inputs[name].to(destination.device)):
                raise RuntimeError(f"Timed transfer destination differs from its source in {name}")

        return inputs, outputs

    def _clear_complete_transfer_capture(self) -> None:
        # Keep the measured shape and dtype metadata for in-process comparison.
        self._transfer_verify_inputs = {}
        self._transfer_verify_outputs = {}

    def _require_complete_transfer_capture(
        self,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        inputs = getattr(self, "_transfer_verify_inputs", None)
        outputs = getattr(self, "_transfer_verify_outputs", None)
        if not inputs or not outputs:
            raise RuntimeError(
                "capture_verification_payload() must register complete transfers first"
            )
        return inputs, outputs

    def get_verify_inputs(self) -> dict[str, torch.Tensor]:
        inputs, _ = self._require_complete_transfer_capture()
        return dict(inputs)

    def get_verify_output(self) -> dict[str, torch.Tensor]:
        _, outputs = self._require_complete_transfer_capture()
        return dict(outputs)

    def get_input_signature(self) -> InputSignature:
        signature = self._transfer_input_signature
        if signature is None:
            raise RuntimeError("capture_verification_payload() must register complete transfers first")
        return coerce_input_signature(signature.to_dict())

    def get_output_tolerance(self) -> tuple[float, float]:
        return (0.0, 0.0)
