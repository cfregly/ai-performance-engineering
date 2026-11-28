"""Verification for the host and device reductions over the same input."""

import math

import torch


def require_finite_reduction_output(output: torch.Tensor | None) -> None:
    """Reject a missing or unwritten scalar after the measured invocation."""
    if output is None or output.ndim != 0 or not torch.isfinite(output).item():
        raise RuntimeError("Timed reduction did not write a finite scalar")


def verify_reduction_sum(data: torch.Tensor, output: torch.Tensor) -> tuple[float, float]:
    """Check the measured sum against an independent FP64 reduction."""
    reference = data.sum(dtype=torch.float64).item()
    absolute_sum = data.abs().sum(dtype=torch.float64).item()
    allowance = torch.finfo(data.dtype).eps * absolute_sum
    actual = output.item()
    if not all(map(math.isfinite, (reference, allowance, actual))) or abs(actual - reference) > allowance:
        raise RuntimeError(
            f"Measured sum {actual} differs from the FP64 reference {reference} "
            f"by more than {allowance}."
        )
    # Each arm must satisfy the reference separately. Their errors can have opposite signs.
    return (0.0, 2.0 * allowance)
