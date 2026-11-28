"""Validate the buffers written by a completed KV transfer invocation."""

import torch


def validate_kv_destination(destination: torch.Tensor | None) -> None:
    if destination is None:
        raise RuntimeError("setup() must initialize the KV destination")
    if not torch.isfinite(destination).all():
        raise RuntimeError("Timed KV transfer left unwritten destination values or produced non-finite values")


def validate_kv_copy(workspace: torch.Tensor | None, destination: torch.Tensor | None) -> None:
    if workspace is None or destination is None:
        raise RuntimeError("setup() must initialize the GEMM workspace and KV destination")
    if not torch.isfinite(workspace).all():
        raise RuntimeError("Timed KV transfer left unwritten GEMM workspace values or produced non-finite values")
    if workspace.dtype != destination.dtype or not torch.equal(
        workspace.view(torch.uint8), destination.view(torch.uint8)
    ):
        validate_kv_destination(destination)
        raise RuntimeError("Timed KV destination differs from the measured GEMM workspace")
