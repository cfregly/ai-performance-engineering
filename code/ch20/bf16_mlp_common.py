"""Shared eager MLP for the Chapter 20 precision comparison."""

from __future__ import annotations

import torch
import torch.nn as nn


MLP_SETUP_PREWARM_ITERATIONS = 5
# Three full-shape CPU seeds had a maximum absolute error of 0.000784.
# This provisional absolute bound keeps zeroed outputs outside the tolerance.
# The B200 comparison must confirm it with the same full tensors.
MLP_OUTPUT_TOLERANCE = (0.0, 0.002)


class EagerMLP(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        factory_kwargs = {"device": "cpu", "dtype": torch.float32}
        self.fc1 = nn.Linear(hidden_dim, hidden_dim * 4, **factory_kwargs)
        self.fc2 = nn.Linear(hidden_dim * 4, hidden_dim * 4, **factory_kwargs)
        self.fc3 = nn.Linear(hidden_dim * 4, hidden_dim, **factory_kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = torch.relu_(x)
        x = self.fc2(x)
        x = torch.relu_(x)
        x = self.fc3(x)
        norm = x.norm(dim=-1, keepdim=True)
        norm.clamp_(min=1e-8)
        x.div_(norm)
        return x
