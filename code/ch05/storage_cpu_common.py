"""Checks shared by the pageable and pinned storage reads."""

import torch


def verify_storage_delivery(data: torch.Tensor, total: torch.Tensor, reference: torch.Tensor) -> None:
    if not torch.equal(data.cpu(), reference):
        raise RuntimeError("Timed storage read did not deliver every on-disk value")
    if not torch.equal(total, torch.sum(data, dim=0, keepdim=True)):
        raise RuntimeError("Timed storage reduction does not match the delivered tensor")
