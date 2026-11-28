"""Verification of the single-device model and its measured AdamW updates."""

from __future__ import annotations

import torch
from torch import nn


def snapshot_training_inputs(
    model: nn.Module, optimizer: torch.optim.Optimizer
) -> dict[str, torch.Tensor]:
    """Retain the measured trajectory's starting model and optimizer tensors."""
    original_model = getattr(model, "_orig_mod", model)
    inputs = {
        f"model.{name}": tensor.detach().to(device="cpu", copy=True)
        for name, tensor in original_model.state_dict().items()
    }
    for name, parameter in original_model.named_parameters():
        # AdamW creates its moments on the first update. An empty state has no
        # moment tensors to capture.
        for state_name, tensor in optimizer.state.get(parameter, {}).items():
            if not isinstance(tensor, torch.Tensor):
                raise RuntimeError(f"AdamW input state {state_name} for {name} is not a tensor")
            inputs[f"adamw.{name}.{state_name}"] = tensor.detach().to(device="cpu", copy=True)
    return inputs


def capture_training_state(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    expected_parameter_count: int,
) -> dict[str, torch.Tensor]:
    original_model = getattr(model, "_orig_mod", model)
    parameters = tuple(original_model.named_parameters())
    if sum(parameter.numel() for _, parameter in parameters) != expected_parameter_count:
        raise RuntimeError("Verification parameter capture does not cover the complete measured model")

    outputs: dict[str, torch.Tensor] = {}
    for name, parameter in parameters:
        outputs[f"model.{name}"] = parameter.detach().clone()
        for state_name in ("step", "exp_avg", "exp_avg_sq"):
            state = optimizer.state[parameter].get(state_name)
            if not isinstance(state, torch.Tensor):
                raise RuntimeError(f"Timed AdamW did not produce {state_name} for {name}")
            outputs[f"adamw.{name}.{state_name}"] = state.detach().clone()
    return outputs


def training_output_tolerances(model: nn.Module) -> dict[str, tuple[float, float]]:
    original_model = getattr(model, "_orig_mod", model)
    tolerances = {"predictions": (1e-2, 1e-2), "loss": (1e-2, 1e-2)}
    for name, _ in original_model.named_parameters():
        tolerances[f"model.{name}"] = (1e-2, 1e-2)
        tolerances[f"adamw.{name}.step"] = (0.0, 0.0)
        tolerances[f"adamw.{name}.exp_avg"] = (1e-2, 1e-6)
        tolerances[f"adamw.{name}.exp_avg_sq"] = (1e-2, 1e-9)
    return tolerances
