"""Shared workload and verification helpers for the Chapter 17 memory pair."""

from __future__ import annotations

from collections.abc import Sequence

import torch


def build_memory_verification_inputs(
    raw_batches: Sequence[torch.Tensor],
    model: torch.nn.Module,
) -> dict[str, torch.Tensor]:
    """Expose every raw batch and model parameter with arm-independent names."""
    if not raw_batches:
        raise RuntimeError("The memory workload must contain at least one raw batch")
    first_shape = raw_batches[0].shape
    inputs: dict[str, torch.Tensor] = {}
    for index, batch in enumerate(raw_batches):
        if batch.dtype != torch.uint8 or batch.shape != first_shape:
            raise RuntimeError("Every memory corpus batch must have the same uint8 shape")
        inputs[f"raw_batch_{index:03d}"] = batch

    parameters = tuple(model.parameters())
    if not parameters:
        raise RuntimeError("The memory workload model must contain parameters")
    inputs.update(
        {
            f"model_parameter_{index:03d}": parameter
            for index, parameter in enumerate(parameters)
        }
    )
    return inputs


def poison_replay_outputs(outputs: torch.Tensor) -> None:
    """Clear every replay destination so setup or warmup output cannot qualify."""
    if not outputs.is_floating_point() or outputs.ndim < 2 or outputs.shape[0] <= 0:
        raise RuntimeError("Replay outputs must be a nonempty floating-point batch tensor")
    with torch.no_grad():
        outputs.fill_(torch.nan)


def require_complete_replay_outputs(outputs: torch.Tensor, repetitions: int) -> None:
    """Fail if any repeated output slot was not fully overwritten after poisoning."""
    if outputs.shape[0] != repetitions:
        raise RuntimeError(
            f"Expected {repetitions} replay output slots, found {outputs.shape[0]}"
        )
    finite_by_replay = torch.isfinite(outputs).reshape(repetitions, -1).all(dim=1)
    if not bool(finite_by_replay.all()):
        missing = torch.nonzero(~finite_by_replay, as_tuple=False).flatten().tolist()
        raise RuntimeError(f"Timed replay did not overwrite output slots {missing}")
