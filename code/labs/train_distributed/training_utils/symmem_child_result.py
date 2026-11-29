"""Post-training correctness evidence for the symmetric-memory transport pairs."""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from core.benchmark.verification import PrecisionFlags
from core.harness.torchrun_runtime_provenance import record_torchrun_measured_devices
from labs.train_distributed.training_utils.child_result import (
    TorchrunChildResultContract,
    child_result_requested,
    write_training_child_result,
)

SYMMEM_TRAINING_BATCH_SIZE = 1
SYMMEM_TRAINING_HIDDEN_DIM = 1024
SYMMEM_TRAINING_OUTPUT_DIM = 512
SYMMEM_TRAINING_HIDDEN_LAYERS = 256
SYMMEM_TRAINING_PARAMETER_COUNT = (
    SYMMEM_TRAINING_HIDDEN_LAYERS
    * (SYMMEM_TRAINING_HIDDEN_DIM * SYMMEM_TRAINING_HIDDEN_DIM + SYMMEM_TRAINING_HIDDEN_DIM)
    + SYMMEM_TRAINING_OUTPUT_DIM * SYMMEM_TRAINING_HIDDEN_DIM
    + SYMMEM_TRAINING_OUTPUT_DIM
)

# The two transports copy rank-0 FP32 parameters without arithmetic. Start with
# exact full-output equality and require target-GPU evidence before changing it.
SYMMEM_TRAINING_OUTPUT_TOLERANCE = (0.0, 0.0)


def make_symmem_child_result_contract(*, multigpu: bool) -> TorchrunChildResultContract:
    """Describe the complete fixed-input output published by every worker."""

    return TorchrunChildResultContract(
        profile=(
            "labs/train_distributed:symmem-training-multigpu-final-state-v2"
            if multigpu
            else "labs/train_distributed:symmem-training-final-state-v2"
        ),
        input_names=("probe_input",),
        output_names=("probe_output", "first_hidden", "parameter_digest"),
        per_rank_batch_size=SYMMEM_TRAINING_BATCH_SIZE,
        parameter_count=SYMMEM_TRAINING_PARAMETER_COUNT,
        precision_flags=PrecisionFlags(tf32=False),
        output_tolerance=SYMMEM_TRAINING_OUTPUT_TOLERANCE,
        independent_reference="functional-forward-and-rank-0-parameter-digest",
        collective_type="parameter_broadcast",
        collective_algorithm="rank-0-full-parameter-publish-every-step",
    )


def _module_mlp_outputs(
    model: nn.Sequential, inputs: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Capture a full module output and one input-sensitive hidden tensor."""

    first_hidden: list[torch.Tensor] = []

    def capture_first_hidden(
        _module: nn.Module,
        _inputs: tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        # The next module is an in-place ReLU. Preserve the Linear result before
        # that module mutates its input.
        first_hidden.append(output.clone())

    if not isinstance(model[0], nn.Linear):
        raise RuntimeError("Symmetric-memory child verification requires a leading Linear layer")
    handle = model[0].register_forward_hook(capture_first_hidden)
    try:
        output = model(inputs)
    finally:
        handle.remove()
    if len(first_hidden) != 1:
        raise RuntimeError("Symmetric-memory child verification did not capture one hidden output")
    return {"probe_output": output, "first_hidden": first_hidden[0]}


def _functional_mlp_outputs(
    model: nn.Sequential, inputs: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Evaluate the supported MLP without calling its module forward methods."""

    result = inputs
    first_hidden: torch.Tensor | None = None
    for index, layer in enumerate(model):
        if isinstance(layer, nn.Linear):
            result = F.linear(result, layer.weight, layer.bias)
            if first_hidden is None:
                first_hidden = result
        elif isinstance(layer, nn.ReLU):
            result = F.relu(result, inplace=False)
        else:
            raise RuntimeError(
                "Symmetric-memory child verification supports only Linear and ReLU layers, "
                f"found {type(layer).__name__} at index {index}"
            )
    if first_hidden is None:
        raise RuntimeError("Symmetric-memory child verification found no Linear layer")
    return {"probe_output": result, "first_hidden": first_hidden}


def _parameter_digest(model: nn.Module) -> torch.Tensor:
    """Represent the SHA-256 bytes of every parameter as exact FP32 values."""
    digest = hashlib.sha256()
    for parameter in model.parameters():
        values = parameter.detach().cpu().contiguous()
        digest.update(memoryview(values.numpy()).cast("B"))
    return torch.tensor(
        list(digest.digest()), dtype=torch.float32, device=next(model.parameters()).device
    )


def publish_symmem_child_result(
    *,
    model: nn.Sequential,
    final_training_input: torch.Tensor | None,
    completed_iterations: int,
) -> Path | None:
    """Publish full post-training outputs after the measured transport window."""

    if not child_result_requested():
        return None
    if final_training_input is None:
        raise RuntimeError("Symmetric-memory child verification has no completed training input")
    if final_training_input.ndim != 2 or final_training_input.shape != (
        SYMMEM_TRAINING_BATCH_SIZE,
        SYMMEM_TRAINING_HIDDEN_DIM,
    ):
        raise RuntimeError(
            "Symmetric-memory child verification input differs from the fixed workload shape"
        )

    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    if parameter_count != SYMMEM_TRAINING_PARAMETER_COUNT:
        raise RuntimeError(
            "Symmetric-memory child verification parameter count differs from its contract: "
            f"{parameter_count} != {SYMMEM_TRAINING_PARAMETER_COUNT}"
        )

    record_torchrun_measured_devices(final_training_input)
    probe = final_training_input.detach().clone()
    changed_probe = probe.detach().clone()
    changed_probe[0, 0].add_(1.0)
    training = model.training
    try:
        model.eval()
        with torch.inference_mode():
            parameter_digest = _parameter_digest(model)
            rank_zero_digest = parameter_digest.clone()
            # Independently validate delivery without changing the timed weights.
            dist.broadcast(rank_zero_digest, src=0)
            outputs = _module_mlp_outputs(model, probe)
            reference_outputs = _functional_mlp_outputs(model, probe)
            sensitivity_outputs = _module_mlp_outputs(model, changed_probe)
            sensitivity_reference_outputs = _functional_mlp_outputs(model, changed_probe)
            outputs["parameter_digest"] = parameter_digest
            reference_outputs["parameter_digest"] = rank_zero_digest
            sensitivity_outputs["parameter_digest"] = parameter_digest
            sensitivity_reference_outputs["parameter_digest"] = rank_zero_digest
    finally:
        model.train(training)

    return write_training_child_result(
        inputs={"probe_input": probe},
        outputs=outputs,
        reference_outputs=reference_outputs,
        sensitivity_inputs={"probe_input": changed_probe},
        sensitivity_outputs=sensitivity_outputs,
        sensitivity_reference_outputs=sensitivity_reference_outputs,
        completed_iterations=completed_iterations,
        parameter_count=parameter_count,
    )


__all__ = [
    "SYMMEM_TRAINING_BATCH_SIZE",
    "SYMMEM_TRAINING_HIDDEN_DIM",
    "SYMMEM_TRAINING_HIDDEN_LAYERS",
    "SYMMEM_TRAINING_OUTPUT_DIM",
    "SYMMEM_TRAINING_OUTPUT_TOLERANCE",
    "SYMMEM_TRAINING_PARAMETER_COUNT",
    "make_symmem_child_result_contract",
    "publish_symmem_child_result",
]
