"""Verification helpers for the Chapter 12 CUDA-graphs family."""

from __future__ import annotations

import math

import torch


def require_complete_measured_invocation(
    output: torch.Tensor,
    expected_iterations: int,
) -> None:
    """Require one timed graph invocation to write its full valid result."""
    if not bool(torch.isfinite(output).all()):
        raise RuntimeError("Timed CUDA-graph workload left unwritten output values")
    require_measured_iteration_count(output, expected_iterations)


def require_measured_iteration_count(output: torch.Tensor, expected: int) -> None:
    """Require the counter written by each measured iteration launch."""
    if output.numel() == 0:
        raise RuntimeError("Timed CUDA-graph workload produced an empty output")
    actual = float(output.reshape(-1)[0].item())
    if not math.isfinite(actual) or actual != float(expected):
        raise RuntimeError(
            f"Timed CUDA-graph workload completed {actual:g} of {expected} iterations"
        )
