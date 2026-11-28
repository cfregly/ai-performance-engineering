"""Shared score generation and result checks for static routing."""

import torch


def make_static_model_input(
    batch_size: int, hidden_dim: int, *, device: torch.device, dtype: torch.dtype, seed: int,
) -> torch.Tensor:
    """Generate the model's timed input without resetting the harness RNG."""
    generator = torch.Generator(device=device).manual_seed(seed)
    return torch.randn(batch_size, hidden_dim, device=device, dtype=dtype, generator=generator)


def make_static_route_scores(
    requests: int, routes: int, *, device: torch.device, dtype: torch.dtype, seed: int,
) -> torch.Tensor:
    """Give each request a unique winning entry and vary the winner across rows."""
    scores = torch.zeros((requests, routes), device=device, dtype=dtype)
    winners = (torch.arange(requests, device=device) + seed % routes).remainder(routes)
    scores.scatter_(1, winners[:, None], 1.0)
    return scores


def verify_static_route_ids(scores: torch.Tensor, route_ids: torch.Tensor) -> None:
    """Check that the timed router wrote a valid maximum for every request."""
    if (route_ids < 0).any() or (route_ids >= scores.shape[1]).any():
        raise RuntimeError("Timed routing left an unwritten or invalid route ID")
    selected_scores = scores.gather(1, route_ids[:, None]).squeeze(1)
    if not torch.equal(selected_scores, scores.amax(dim=1)):
        raise RuntimeError("Timed routing selected a route below the maximum score")
