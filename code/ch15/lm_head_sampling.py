"""PyTorch reference for vocabulary-tiled categorical LM-head sampling.

Ruiz et al., FlashSampling, https://arxiv.org/abs/2603.15854v4 describes
projecting vocabulary tiles, adding token-indexed Gumbels, and reducing maxima.
Each projection tile lives on the input device. IndexedGumbel generates noise
on the CPU, and the CUDA path copies the requested noise tile to the GPU.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from numbers import Real

import numpy as np
import torch

NoiseSource = Callable[[int, int, int], torch.Tensor]


def _positive_int(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _uint64(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < 2**64:
        raise ValueError(f"{name} must be an unsigned 64-bit integer")


@dataclass(frozen=True)
class IndexedGumbel:
    """Reproducible noise indexed by draw, row, and global vocabulary position.

    A repeated call describes the same draw. Advance ``draw_id`` for each new
    token draw and keep logical row identities stable when comparing layouts.
    Each call starts NumPy Philox with counter [start // 4, row, draw, 0].
    NumPy increments before generating its first four lanes. The position
    within the block selects the lane. Global RNG state is untouched.
    """

    seed: int
    draw_id: int = 0

    def __post_init__(self) -> None:
        _uint64(self.seed, "seed")
        _uint64(self.draw_id, "draw_id")

    def __call__(self, rows: int, start: int, stop: int) -> torch.Tensor:
        _positive_int(rows, "rows")
        if (
            isinstance(start, bool)
            or isinstance(stop, bool)
            or not isinstance(start, int)
            or not isinstance(stop, int)
            or start < 0
            or stop <= start
        ):
            raise ValueError("noise range must satisfy 0 <= start < stop")
        # Reject a final counter that would carry into the row coordinate.
        _uint64((stop - 1) // 4 + 1, "vocabulary block")
        block, skip = divmod(start, 4)
        width = stop - start
        values = np.empty((rows, width), dtype=np.float64)
        for row in range(rows):
            rng = np.random.Philox(
                counter=np.array([block, row, self.draw_id, 0], dtype=np.uint64),
                key=np.array([self.seed, 0], dtype=np.uint64),
            )
            raw = rng.random_raw(width + skip)[skip:]
            # All 52-bit bin midpoints are representable strictly inside (0, 1).
            uniform = ((raw >> 12).astype(np.float64) + 0.5) * 2.0**-52
            values[row] = -np.log(-np.log(uniform))
        return torch.from_numpy(values)


@dataclass(frozen=True)
class SamplingResult:
    """The winning IDs and their unshifted FP64 scores rounded for reporting."""

    token_ids: torch.Tensor
    perturbed_scores: torch.Tensor
    largest_projection_elements: int
    tiles: int


def _validate_inputs(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    temperature: float,
    allowed: torch.Tensor | None,
    bias: torch.Tensor | None,
) -> tuple[int, int]:
    device = hidden.device
    if device.type not in ("cpu", "cuda") or weight.device != device:
        raise ValueError("hidden and weight must be on the same CPU or CUDA device")
    if hidden.ndim != 2 or weight.ndim != 2:
        raise ValueError("hidden and weight must have shapes [batch, hidden] and [vocab, hidden]")
    rows, features = hidden.shape
    vocab, weight_features = weight.shape
    if min(rows, features, vocab) < 1 or features != weight_features:
        raise ValueError(
            "batch, hidden, and vocab must be nonempty with matching hidden dimensions"
        )
    if hidden.dtype not in (torch.float32, torch.float64) or hidden.dtype != weight.dtype:
        raise TypeError("hidden and weight must share float32 or float64 dtype")
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, Real)
        or not math.isfinite(temperature)
        or temperature <= 0
    ):
        raise ValueError("temperature must be a positive finite scalar")
    if not torch.isfinite(hidden).all() or not torch.isfinite(weight).all():
        raise ValueError("hidden and weight must contain finite values")
    if allowed is not None:
        if allowed.device != device or allowed.dtype != torch.bool:
            raise TypeError("allowed must be a bool tensor on the projection device")
        if allowed.shape != (rows, vocab):
            raise ValueError("allowed must have shape [batch, vocab]")
        if not allowed.any(dim=1).all():
            raise ValueError("each row must allow at least one token")
    if bias is not None:
        if bias.device != device or bias.dtype != hidden.dtype:
            raise TypeError("bias must share the projection device and dtype")
        if bias.shape != (vocab,):
            raise ValueError("bias must have shape [vocab]")
        if not torch.isfinite(bias).all():
            raise ValueError("bias must contain finite values")
    return rows, vocab


def _tile_winner(
    logits: torch.Tensor,
    start: int,
    noise: NoiseSource,
    temperature: float,
    allowed: torch.Tensor | None,
    bias: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows, width = logits.shape
    stop = start + width
    gumbels = noise(rows, start, stop)
    if not isinstance(gumbels, torch.Tensor):
        raise TypeError("noise must return a tensor")
    if (
        gumbels.device.type != "cpu" and gumbels.device != logits.device
    ) or not gumbels.is_floating_point():
        raise TypeError("noise must return a floating tensor on the CPU or projection device")
    if gumbels.shape != (rows, width):
        raise ValueError("noise must return shape [batch, tile width]")
    if not torch.isfinite(gumbels).all():
        raise ValueError("noise must contain finite values")
    logits = logits.to(torch.float64)
    if bias is not None:
        logits = logits + bias[start:stop].to(torch.float64)
    gumbels = gumbels.to(device=logits.device, dtype=torch.float64)
    scaled_logits = logits / temperature
    scores = scaled_logits + gumbels
    if not torch.isfinite(scores).all():
        raise ValueError("projection or transformed scores overflowed")

    # FastTwoSum recovers the low part of the FP64 sum. Compare it when
    # rounded scores tie, so a large common logit cannot swallow the noise.
    logits_are_larger = scaled_logits.abs() >= gumbels.abs()
    larger = torch.where(logits_are_larger, scaled_logits, gumbels)
    smaller = torch.where(logits_are_larger, gumbels, scaled_logits)
    residual = smaller - (scores - larger)
    if allowed is not None:
        mask = allowed[:, start:stop]
        scores = scores.masked_fill(~mask, -torch.inf)
        residual = residual.masked_fill(~mask, -torch.inf)
    maxima = scores == scores.amax(dim=1, keepdim=True)
    ids = residual.masked_fill(~maxima, -torch.inf).argmax(dim=1, keepdim=True)
    return (
        ids.squeeze(1) + start,
        scores.gather(1, ids).squeeze(1),
        residual.gather(1, ids).squeeze(1),
    )


@torch.inference_mode()
def materialized_lm_head_sample(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    *,
    noise: NoiseSource,
    temperature: float = 1.0,
    allowed: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
) -> SamplingResult:
    """Project the full vocabulary and select the largest perturbed logit.

    With independent standard Gumbels this samples softmax((H @ W.T + bias) /
    temperature) over allowed tokens. A supplied deterministic noise fixture
    instead defines a deterministic argmax experiment.
    """
    _validate_inputs(hidden, weight, temperature, allowed, bias)
    with torch.autocast(device_type=hidden.device.type, enabled=False):
        logits = hidden @ weight.T
    ids, scores, _ = _tile_winner(logits, 0, noise, temperature, allowed, bias)
    return SamplingResult(ids, scores, logits.numel(), 1)


@torch.inference_mode()
def tiled_lm_head_sample(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    *,
    tile_size: int,
    noise: NoiseSource,
    temperature: float = 1.0,
    allowed: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
) -> SamplingResult:
    """Project and discard each vocabulary tile, keeping one maximum per row.

    Ties select the smallest global token ID. Identical logical noise is
    required for a pathwise comparison. Very close scores can still depend on
    rounding during projection, bias addition, and temperature scaling.
    This reference uses eager PyTorch operations and checks intermediate scores
    for finiteness. On CUDA these checks synchronize with the host.
    """
    _positive_int(tile_size, "tile_size")
    rows, vocab = _validate_inputs(hidden, weight, temperature, allowed, bias)
    best = torch.full((rows,), -torch.inf, dtype=torch.float64, device=hidden.device)
    best_residual = torch.full_like(best, -torch.inf)
    ids = torch.zeros(rows, dtype=torch.long, device=hidden.device)
    largest_projection = 0
    tiles = 0
    for start in range(0, vocab, tile_size):
        stop = min(start + tile_size, vocab)
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            logits = hidden @ weight[start:stop].T
        tile_ids, tile_best, tile_residual = _tile_winner(
            logits, start, noise, temperature, allowed, bias
        )
        replace = (tile_best > best) | ((tile_best == best) & (tile_residual > best_residual))
        best = torch.where(replace, tile_best, best)
        best_residual = torch.where(replace, tile_residual, best_residual)
        ids = torch.where(replace, tile_ids, ids)
        largest_projection = max(largest_projection, logits.numel())
        tiles += 1
    return SamplingResult(ids, best, largest_projection, tiles)
