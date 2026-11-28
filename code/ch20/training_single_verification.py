"""Verification of the single-device model and its measured AdamW updates."""

from __future__ import annotations

import torch
from torch import nn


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
