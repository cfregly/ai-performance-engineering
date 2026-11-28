"""Verification contract for the NVFP4 dual-GEMM wrappers."""

from __future__ import annotations

from collections.abc import Sequence

import torch


INPUT_NAMES = (
    "packed_a",
    "packed_b1",
    "packed_b2",
    "scale_a_logical",
    "scale_b1_logical",
    "scale_b2_logical",
    "scale_a_physical",
    "scale_b1_physical",
    "scale_b2_physical",
)

# Each uint8 stores two finite E2M1 values. Every four-bit E2M1 encoding is
# finite, so the complete byte range is a valid packed-FP4 jitter domain.
PACKED_FP4_JITTER_BOUNDS = {"packed_a": (0, 256)}


def verification_inputs(data: Sequence[torch.Tensor]) -> dict[str, torch.Tensor]:
    """Return complete byte views of every matrix and scale input.

    The reference kernel reads the logical scale tensors while the optimized
    kernel reads their physically reordered counterparts. Retaining both forms
    proves that each arm received the same values and the same physical layout.
    The output buffer at index 9 is intentionally excluded because it is the
    destination of the optimized kernel, not a semantic input to either GEMM.
    """
    if len(data) != 10:
        raise ValueError(f"Expected the 10-field dual-GEMM payload, got {len(data)} fields")

    inputs = data[:9]
    if not all(isinstance(tensor, torch.Tensor) for tensor in inputs):
        raise TypeError("The first nine dual-GEMM payload fields must be tensors")

    return {
        name: tensor.view(torch.uint8)
        for name, tensor in zip(INPUT_NAMES, inputs, strict=True)
    }


__all__ = [
    "INPUT_NAMES",
    "PACKED_FP4_JITTER_BOUNDS",
    "verification_inputs",
]
