from __future__ import annotations

from typing import Any, Dict

import torch


def snapshot_verify_output(output: Any) -> torch.Tensor | Dict[str, torch.Tensor]:
    """Retain a standalone copy of the measured output before teardown."""
    if isinstance(output, torch.Tensor):
        return output.detach().to("cpu", copy=True)
    if isinstance(output, dict) and output:
        tensors = {}
        for name, value in output.items():
            if not isinstance(name, str) or not name or not isinstance(value, torch.Tensor):
                raise TypeError(f"Invalid measured output tensor at {name!r}")
            tensors[name] = value.detach().to("cpu", copy=True)
        return tensors
    raise TypeError("get_verify_output() must return a tensor or nonempty tensor dictionary")


def get_captured_verify_output(benchmark: Any) -> torch.Tensor | Dict[str, torch.Tensor]:
    """Read the retained measurement when execution transported or snapshotted it."""
    for attr in ("_thread_verify_output", "_subprocess_verify_output"):
        if hasattr(benchmark, attr):
            output = getattr(benchmark, attr)
            if output is None:
                raise RuntimeError("The retained verification output is unavailable")
            return output
    return benchmark.get_verify_output()


def _parse_torch_dtype(dtype_name: str | None) -> torch.dtype:
    if not dtype_name:
        return torch.float32
    normalized = str(dtype_name).strip()
    if normalized.startswith("torch."):
        normalized = normalized[len("torch.") :]
    dtype = getattr(torch, normalized, None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"Unsupported torch dtype '{dtype_name}' in verify_output payload")
    return dtype


def serialize_verify_tensor(tensor: torch.Tensor) -> Dict[str, Any]:
    cpu_tensor = tensor.detach().cpu()
    return {
        "shape": list(cpu_tensor.shape),
        "dtype": str(cpu_tensor.dtype),
        "data": cpu_tensor.tolist(),
    }


def deserialize_verify_tensor(payload: Dict[str, Any]) -> torch.Tensor:
    data = payload.get("data")
    shape = payload.get("shape")
    dtype = _parse_torch_dtype(payload.get("dtype"))
    if data is None:
        raise ValueError("verify_output missing 'data'")
    tensor = torch.tensor(data, dtype=dtype)
    if shape is not None:
        tensor = tensor.reshape(tuple(int(dim) for dim in shape))
    return tensor
