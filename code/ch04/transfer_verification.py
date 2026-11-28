"""Complete verification capture for Ch04 transfer benchmarks."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from core.benchmark.verification import InputSignature, PrecisionFlags, coerce_input_signature


class CompleteTransferVerificationMixin:
    """Expose every transfer source and destination without copying in the timed path."""

    _transfer_verify_inputs: dict[str, torch.Tensor]
    _transfer_verify_outputs: dict[str, torch.Tensor]

    @staticmethod
    def _device_label(device: torch.device) -> str:
        return str(device).replace(":", "_")

    def _capture_complete_transfers(
        self,
        transfers: Sequence[tuple[torch.Tensor, torch.Tensor]],
    ) -> None:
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
            name = (
                f"transfer_{index:03d}_"
                f"{self._device_label(source_device)}_to_"
                f"{self._device_label(destination_device)}"
            )
            inputs[name] = source
            outputs[name] = destination
            if source_device.type == "cuda":
                cuda_devices.add(source_device)
            if destination_device.type == "cuda":
                cuda_devices.add(destination_device)

        for device in sorted(cuda_devices, key=str):
            torch.cuda.synchronize(device)

        self._transfer_verify_inputs = inputs
        self._transfer_verify_outputs = outputs

    def _clear_complete_transfer_capture(self) -> None:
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
        inputs, outputs = self._require_complete_transfer_capture()
        shapes = {name: tuple(tensor.shape) for name, tensor in inputs.items()}
        dtypes = {name: str(tensor.dtype) for name, tensor in inputs.items()}
        all_tensors = (*inputs.values(), *outputs.values())
        signature = InputSignature(
            shapes=shapes,
            dtypes=dtypes,
            batch_size=len(outputs),
            parameter_count=0,
            precision_flags=PrecisionFlags(
                fp16=all(tensor.dtype == torch.float16 for tensor in all_tensors),
                bf16=all(tensor.dtype == torch.bfloat16 for tensor in all_tensors),
                fp8=False,
                tf32=False,
            ),
        )
        return coerce_input_signature(signature)

    def get_output_tolerance(self) -> tuple[float, float]:
        return (0.0, 0.0)
