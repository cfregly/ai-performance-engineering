"""Verification of the single-device model and its measured AdamW updates."""

from __future__ import annotations

import torch
from torch import nn


def _original_model(model: nn.Module) -> nn.Module:
    return getattr(model, "_orig_mod", model)


def snapshot_seeded_parameters(model: nn.Module) -> dict[str, torch.Tensor]:
    """Retain the common seeded parameters outside accelerator memory."""
    return {
        name: parameter.detach().to(device="cpu", copy=True)
        for name, parameter in _original_model(model).named_parameters()
    }


def restore_seeded_parameters(
    model: nn.Module,
    seeded_parameters: dict[str, torch.Tensor],
) -> None:
    """Restore the common seeded parameters without replacing their storage."""
    parameters = dict(_original_model(model).named_parameters())
    if parameters.keys() != seeded_parameters.keys():
        raise RuntimeError("Seeded parameter snapshot does not cover the complete measured model")
    with torch.no_grad():
        for name, parameter in parameters.items():
            seeded = seeded_parameters[name]
            if seeded.shape != parameter.shape or seeded.dtype != parameter.dtype:
                raise RuntimeError(f"Seeded parameter metadata changed for {name}")
            parameter.copy_(seeded)


def restore_warmed_training_start(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    seeded_parameters: dict[str, torch.Tensor],
) -> None:
    """Restore parameters and zero allocated AdamW state before measurement."""
    restore_seeded_parameters(model, seeded_parameters)
    parameters = tuple(_original_model(model).named_parameters())
    states = tuple(optimizer.state.get(parameter, {}) for _, parameter in parameters)
    populated = tuple(bool(state) for state in states)
    if any(populated) and not all(populated):
        raise RuntimeError("AdamW warmup state is incomplete across measured parameters")
    if not any(populated):
        return

    required = {"step", "exp_avg", "exp_avg_sq"}
    for (name, _), state in zip(parameters, states):
        missing = required.difference(state)
        if missing:
            raise RuntimeError(f"AdamW warmup state for {name} is missing {sorted(missing)}")
        for state_name, tensor in state.items():
            if not isinstance(tensor, torch.Tensor):
                raise RuntimeError(f"AdamW input state {state_name} for {name} is not a tensor")
            tensor.zero_()


def snapshot_training_inputs(
    model: nn.Module, optimizer: torch.optim.Optimizer
) -> dict[str, torch.Tensor]:
    """Retain the measured trajectory's starting model and optimizer tensors."""
    original_model = _original_model(model)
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
    original_model = _original_model(model)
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
    original_model = _original_model(model)
    tolerances = {"predictions": (1e-2, 1e-2), "loss": (1e-2, 1e-2)}
    for name, _ in original_model.named_parameters():
        tolerances[f"model.{name}"] = (1e-2, 1e-2)
        tolerances[f"adamw.{name}.step"] = (0.0, 0.0)
        tolerances[f"adamw.{name}.exp_avg"] = (1e-2, 1e-6)
        tolerances[f"adamw.{name}.exp_avg_sq"] = (1e-2, 1e-9)
    return tolerances
