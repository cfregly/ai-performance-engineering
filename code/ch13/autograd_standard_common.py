"""Verification state for the Chapter 13 autograd-standard pair."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class AutogradStandardStateBuffers:
    """Preallocated buffers that prove one measured SGD update."""

    initial_parameters: dict[str, torch.Tensor]
    updated_parameters: dict[str, torch.Tensor]
    gradients: dict[str, torch.Tensor]
    expected_parameters: dict[str, torch.Tensor]
    loss: torch.Tensor


def allocate_autograd_standard_state(
    model: nn.Module,
) -> AutogradStandardStateBuffers:
    """Allocate verification buffers without adding work to timed iterations."""
    named_parameters = list(model.named_parameters())
    if not named_parameters:
        raise RuntimeError("Autograd-standard model has no trainable parameters")

    return AutogradStandardStateBuffers(
        initial_parameters={
            name: torch.empty_like(parameter)
            for name, parameter in named_parameters
        },
        updated_parameters={
            name: torch.empty_like(parameter)
            for name, parameter in named_parameters
        },
        gradients={
            name: torch.empty_like(parameter)
            for name, parameter in named_parameters
        },
        expected_parameters={
            name: torch.empty_like(parameter)
            for name, parameter in named_parameters
        },
        loss=torch.empty((), dtype=torch.float32, device=named_parameters[0][1].device),
    )


def snapshot_autograd_standard_boundary(
    model: nn.Module,
    buffers: AutogradStandardStateBuffers,
) -> None:
    """Retain the exact parameter values consumed by the next training step."""
    parameters = dict(model.named_parameters())
    if parameters.keys() != buffers.initial_parameters.keys():
        raise RuntimeError("Autograd-standard parameter layout changed after setup")

    with torch.no_grad():
        for name, parameter in parameters.items():
            buffers.initial_parameters[name].copy_(parameter)


def _validated_sgd_learning_rate(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
) -> float:
    if not isinstance(optimizer, torch.optim.SGD):
        raise RuntimeError("Autograd-standard verification requires SGD")
    if len(optimizer.param_groups) != 1:
        raise RuntimeError("Autograd-standard verification requires one SGD parameter group")

    group = optimizer.param_groups[0]
    model_parameters = list(model.parameters())
    optimizer_parameters = list(group["params"])
    if len(model_parameters) != len(optimizer_parameters) or any(
        model_parameter is not optimizer_parameter
        for model_parameter, optimizer_parameter in zip(
            model_parameters,
            optimizer_parameters,
        )
    ):
        raise RuntimeError("SGD parameter order does not match the measured model")

    required_values = {
        "momentum": 0.0,
        "dampening": 0.0,
        "weight_decay": 0.0,
        "nesterov": False,
        "maximize": False,
    }
    for name, expected in required_values.items():
        if group.get(name, expected) != expected:
            raise RuntimeError(
                f"Autograd-standard SGD verification does not support {name}={group.get(name)!r}"
            )

    learning_rate = float(group["lr"])
    if not math.isfinite(learning_rate) or learning_rate <= 0.0:
        raise RuntimeError("Autograd-standard SGD learning rate must be finite and positive")
    return learning_rate


def capture_autograd_standard_update(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    buffers: AutogradStandardStateBuffers,
    *,
    predictions: torch.Tensor,
    loss: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Capture and validate the full result of the measured SGD update."""
    if not torch.isfinite(predictions).all().item():
        raise RuntimeError("Measured autograd-standard step left stale or non-finite logits")
    if not torch.isfinite(loss).all().item():
        raise RuntimeError("Measured autograd-standard step left a stale or non-finite loss")

    learning_rate = _validated_sgd_learning_rate(model, optimizer)
    parameters = dict(model.named_parameters())
    if parameters.keys() != buffers.initial_parameters.keys():
        raise RuntimeError("Autograd-standard parameter layout changed after setup")

    expected_update_observed = False
    measured_update_observed = False
    with torch.no_grad():
        buffers.loss.copy_(loss)
        for name, parameter in parameters.items():
            gradient = parameter.grad
            if gradient is None:
                raise RuntimeError(
                    f"Measured autograd-standard step did not produce a gradient for {name}"
                )
            if not torch.isfinite(gradient).all().item():
                raise RuntimeError(
                    f"Measured autograd-standard step produced a non-finite gradient for {name}"
                )

            initial = buffers.initial_parameters[name]
            updated = buffers.updated_parameters[name]
            captured_gradient = buffers.gradients[name]
            expected = buffers.expected_parameters[name]
            updated.copy_(parameter)
            captured_gradient.copy_(gradient)
            expected.copy_(initial)
            expected.add_(captured_gradient, alpha=-learning_rate)

            if not torch.equal(updated, expected):
                raise RuntimeError(
                    f"Measured autograd-standard SGD update does not match its gradient for {name}"
                )
            expected_update_observed = expected_update_observed or not torch.equal(
                expected,
                initial,
            )
            measured_update_observed = measured_update_observed or not torch.equal(
                updated,
                initial,
            )

    if not expected_update_observed:
        raise RuntimeError("Measured gradients produced no representable SGD parameter update")
    if not measured_update_observed:
        raise RuntimeError("Measured autograd-standard step did not update model parameters")

    outputs: dict[str, torch.Tensor] = {"loss": buffers.loss}
    outputs.update(
        {
            f"updated_parameter.{name}": tensor
            for name, tensor in buffers.updated_parameters.items()
        }
    )
    outputs.update(
        {
            f"gradient.{name}": tensor
            for name, tensor in buffers.gradients.items()
        }
    )
    return outputs


def autograd_standard_parameter_inputs(
    buffers: AutogradStandardStateBuffers,
) -> dict[str, torch.Tensor]:
    """Expose the model state at the measured iteration boundary."""
    return {
        f"initial_parameter.{name}": tensor
        for name, tensor in buffers.initial_parameters.items()
    }
