"""Shared harness support for the Chapter 2 multi-GPU transfer pair."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal
from uuid import UUID

import torch

from core.benchmark.cuda_binary_benchmark import (
    CudaBinaryBenchmark,
    NativeCaptureSpec,
    NativeTensorCaptureSpec,
)
from core.harness.benchmark_harness import BenchmarkConfig

TRANSFER_ELEMENTS = 100 * 1024 * 1024
TRANSFER_BYTES = TRANSFER_ELEMENTS * 4
TRANSFER_INNER_ITERATIONS = 100
TRANSFER_PATTERN_PERIOD = 4093
_TRANSFER_ORDINALS = {"source": 0, "destination": 1}
_DEVICE_RECORD = re.compile(
    r"AISP_TRANSFER_DEVICE_V1 role=(source|destination) ordinal=([01]) "
    r"uuid=([0-9a-f-]{36}) model_hex=([0-9a-f]+)"
)


def _read_transfer_cuda_devices(stdout: str) -> list[dict[str, str | int]]:
    """Read the device metadata from this invocation's capture output."""
    lines = stdout.splitlines()
    markers = [(index, line) for index, line in enumerate(lines) if line.startswith("AISP_TRANSFER_DEVICE_V1")]
    if not markers:
        return []

    timing_lines = [index for index, line in enumerate(lines) if line.startswith("TIME_MS: ")]
    if len(timing_lines) != 1 or timing_lines[0] >= markers[0][0]:
        raise RuntimeError("Native timing must be reported before transfer device records")

    devices = {}
    for _, line in markers:
        match = _DEVICE_RECORD.fullmatch(line)
        if match is None:
            raise RuntimeError("Malformed native transfer device record")
        role, ordinal, value, model_hex = match.groups()
        if role in devices or int(ordinal) != _TRANSFER_ORDINALS[role]:
            raise RuntimeError("Native transfer device records repeat or change an allocation's role")
        try:
            uuid = UUID(value)
            model = bytes.fromhex(model_hex).decode("utf-8").strip()
        except ValueError as exc:
            raise RuntimeError("Malformed UUID or model in native transfer device record") from exc
        if uuid.int == 0 or str(uuid) != value or not model or not model.isprintable():
            raise RuntimeError("Invalid UUID or model in native transfer device record")
        devices[role] = {"role": role, "ordinal": int(ordinal), "uuid": value, "model": model}

    if devices.keys() != _TRANSFER_ORDINALS.keys() or len({device["uuid"] for device in devices.values()}) != 2:
        raise RuntimeError("Native transfer device receipt requires two distinct devices")
    return [devices[role] for role in _TRANSFER_ORDINALS]


def load_complete_transfer_output(path: Path, *, expected_elements: int) -> torch.Tensor:
    """Map one complete raw float32 destination dump, rejecting truncation."""
    expected_bytes = expected_elements * 4
    actual_bytes = path.stat().st_size
    if actual_bytes != expected_bytes:
        raise RuntimeError(
            f"Timed destination dump has {actual_bytes} bytes; expected {expected_bytes} "
            f"for {expected_elements} float32 elements"
        )
    return torch.from_file(
        str(path),
        shared=False,
        size=expected_elements,
        dtype=torch.float32,
    )


def validate_transfer_pattern(output: torch.Tensor) -> None:
    """Validate every element against the deterministic CUDA input pattern."""
    if output.device.type != "cpu" or output.dtype != torch.float32 or output.ndim != 1:
        raise RuntimeError("Timed destination must be a one-dimensional CPU float32 tensor")
    period = torch.arange(TRANSFER_PATTERN_PERIOD, dtype=torch.float32)
    period.sub_(2046).mul_(1.0 / 256.0)
    full_periods, remainder = divmod(output.numel(), TRANSFER_PATTERN_PERIOD)
    covered = full_periods * TRANSFER_PATTERN_PERIOD
    valid = True
    if full_periods:
        valid = torch.equal(
            output[:covered].view(full_periods, TRANSFER_PATTERN_PERIOD),
            period.expand(full_periods, -1),
        )
    if valid and remainder:
        valid = torch.equal(output[covered:], period[:remainder])
    if valid:
        return

    chunk_elements = 1 << 20
    for start in range(0, output.numel(), chunk_elements):
        end = min(start + chunk_elements, output.numel())
        offsets = torch.arange(start, end, dtype=torch.int64)
        expected = period[offsets.remainder(TRANSFER_PATTERN_PERIOD)]
        mismatches = torch.nonzero(output[start:end] != expected, as_tuple=False)
        if mismatches.numel():
            index = start + int(mismatches[0, 0])
            raise RuntimeError(
                "Timed destination data mismatch at element "
                f"{index}: expected {float(expected[index - start])}, got {float(output[index])}"
            )
    raise RuntimeError("Timed destination data mismatch")


class MemoryTransferMultiGPUBenchmark(CudaBinaryBenchmark):
    """CUDA-binary wrapper that retains the complete timed destination."""

    multi_gpu_required = True

    def __init__(self, *, chapter_dir: Path, binary_name: str, friendly_name: str) -> None:
        super().__init__(
            chapter_dir=chapter_dir,
            binary_name=binary_name,
            friendly_name=friendly_name,
            iterations=5,
            warmup=5,
            timeout_seconds=180,
            time_regex=r"(?m)^TIME_MS: ([0-9.eE+-]+)$",
            capture_spec=NativeCaptureSpec(
                inputs=(NativeTensorCaptureSpec("source", "float32", (TRANSFER_ELEMENTS,)),),
                outputs=(NativeTensorCaptureSpec("destination", "float32", (TRANSFER_ELEMENTS,)),),
            ),
            workload_params={
                "device_count": len(_TRANSFER_ORDINALS),
                "elements": TRANSFER_ELEMENTS,
                "bytes": TRANSFER_BYTES,
                "timed_iterations": TRANSFER_INNER_ITERATIONS,
                "dtype": "float32",
                "batch_size": 1,
            },
        )
        self.register_workload_metadata(bytes_per_iteration=float(TRANSFER_BYTES))

    def _load_native_capture(
        self,
        *,
        capture_dir: Path,
        stdout: str,
        provenance: Literal["measured_invocation", "fresh_replay"],
        binary_sha256: str,
        time_ms: float,
    ) -> None:
        devices = _read_transfer_cuda_devices(stdout)
        super()._load_native_capture(
            capture_dir=capture_dir, stdout=stdout, provenance=provenance,
            binary_sha256=binary_sha256, time_ms=time_ms,
        )
        assert self._native_capture_receipt is not None
        self._native_capture_receipt["transfer_cuda_devices"] = devices

    def capture_verification_payload(self) -> None:
        super().capture_verification_payload()
        validate_transfer_pattern(self.get_verify_inputs()["source"])
        validate_transfer_pattern(self.get_verify_output())

    def get_config(self) -> BenchmarkConfig:
        config = super().get_config()
        config.multi_gpu_required = True
        return config
