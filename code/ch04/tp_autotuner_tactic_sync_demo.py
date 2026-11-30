"""Multi-GPU TP=2 AutoTuner tactic synchronization demo (Chapter 4).

Reproduces and solves the multi-GPU NVLink barrier stall discovered on
2x B200 (`TP=2`) MoE decode:

When each TP rank runs its own independent `FlashInfer` `AutoTuner` pass,
small timing noise can cause Rank 0 and Rank 1 to pick different MoE GEMM
tactics (for example tactic 498 on Rank 0 vs tactic 499 on Rank 1). Because
every Transformer layer synchronizes both ranks at an AllReduce barrier,
asymmetric tactics force the faster rank to stall on the slower rank on every
layer, compounding to `+3.4` to `+3.7 ms` per step across 94 layers at `B=128`.

Fix: run a single balanced tuning pass on Rank 0 (`tune_max_tokens=128`,
distinct non-zero tokens) and broadcast the winning `(custom_op, profile) ->
tactic_id` map to all peer ranks via `torch.distributed.broadcast_object_list`
before CUDA Graph capture.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class AutoTunerCacheKey:
    custom_op: str
    nearest_profile: tuple[int, ...]


@dataclass(frozen=True)
class BarrierSkewSummary:
    num_layers: int
    mismatched_layers: int
    unsynced_step_ms: float
    synced_step_ms: float
    skew_penalty_ms: float


def synchronize_autotuner_tactics(
    profiling_cache: dict[Any, tuple[Any, Any]],
    *,
    rank: int,
    world_size: int,
    broadcast_object_list_fn: Callable[[list[Any], int], None] | None = None,
) -> int:
    """Broadcast Rank 0's winning AutoTuner tactics to all peer TP ranks.

    Matches the production FlashInfer `AutoTuner` cache layout where each value
    is `(winning_tactic_id, runner_handle)`. On peer ranks (`rank != 0`), only
    the tactic index is replaced while preserving the rank's local runner object.

    Returns the number of cache entries updated on this rank.
    """
    if world_size <= 1:
        return 0
    if not (0 <= rank < world_size):
        raise ValueError(f"rank ({rank}) must be in [0, {world_size})")

    if broadcast_object_list_fn is None:
        import torch.distributed as dist

        if not dist.is_initialized():
            return 0

        def _dist_broadcast(objs: list[Any], src: int) -> None:
            dist.broadcast_object_list(objs, src=src)

        broadcast_object_list_fn = _dist_broadcast

    local_tactics = {
        (k.custom_op, k.nearest_profile): v[0]
        for k, v in profiling_cache.items()
    }
    payload: list[Any] = [local_tactics if rank == 0 else None]
    broadcast_object_list_fn(payload, 0)
    rank0_tactics: dict[tuple[str, tuple[int, ...]], Any] | None = payload[0]

    if rank == 0 or not rank0_tactics:
        return 0

    updated = 0
    for key in list(profiling_cache.keys()):
        tag = (key.custom_op, key.nearest_profile)
        if tag in rank0_tactics:
            old_tactic, runner = profiling_cache[key]
            new_tactic = rank0_tactics[tag]
            if new_tactic != old_tactic:
                profiling_cache[key] = (new_tactic, runner)
                updated += 1
    return updated


def simulate_tp2_barrier_step_latency(
    rank0_tactics: list[int],
    rank1_tactics: list[int],
    tactic_latency_us: dict[int, float],
    *,
    barrier_overhead_us: float = 6.5,
) -> BarrierSkewSummary:
    """Quantify multi-layer NVLink barrier skew from mismatched TP=2 tactics.

    At every layer barrier, step time advances by `max(t_rank0, t_rank1) + barrier`.
    When both ranks broadcast Rank 0's best tactic, asymmetric waiting disappears
    and every layer completes in `t_rank0 + barrier`.
    """
    if len(rank0_tactics) != len(rank1_tactics) or not rank0_tactics:
        raise ValueError("rank0_tactics and rank1_tactics must be non-empty and equal length")

    unsynced_us = 0.0
    synced_us = 0.0
    mismatches = 0
    for t0_id, t1_id in zip(rank0_tactics, rank1_tactics, strict=True):
        lat0 = tactic_latency_us[t0_id]
        lat1 = tactic_latency_us[t1_id]
        if t0_id != t1_id:
            mismatches += 1
        unsynced_us += max(lat0, lat1) + barrier_overhead_us
        synced_us += lat0 + barrier_overhead_us

    return BarrierSkewSummary(
        num_layers=len(rank0_tactics),
        mismatched_layers=mismatches,
        unsynced_step_ms=unsynced_us / 1000.0,
        synced_step_ms=synced_us / 1000.0,
        skew_penalty_ms=(unsynced_us - synced_us) / 1000.0,
    )


def main() -> None:
    # Simulate a 94-layer TP=2 MoE model where independent per-rank autotuning
    # selects a noisier tactic (499) on Rank 1 while Rank 0 selects optimal (498).
    tactic_latency_us = {498: 112.0, 499: 149.0}
    num_layers = 94
    rank0_layers = [498] * num_layers
    rank1_layers = [499] * num_layers

    summary = simulate_tp2_barrier_step_latency(
        rank0_layers, rank1_layers, tactic_latency_us
    )
    print(
        f"TP=2 {summary.num_layers}-layer NVLink barrier skew simulation:\n"
        f"  mismatched layers : {summary.mismatched_layers}/{summary.num_layers}\n"
        f"  unsynced step     : {summary.unsynced_step_ms:.2f} ms\n"
        f"  synced (Rank 0)   : {summary.synced_step_ms:.2f} ms\n"
        f"  recovered skew    : -{summary.skew_penalty_ms:.2f} ms"
    )

    # Demonstrate in-memory Rank 0 -> Rank 1 tactic cache broadcast
    k_moe = AutoTunerCacheKey("trtllm_fp8_block_scale_moe", (128, 128, 4096))
    r0_cache: dict[Any, tuple[Any, Any]] = {k_moe: ((16, 498), "rank0_runner")}
    r1_cache: dict[Any, tuple[Any, Any]] = {k_moe: ((16, 499), "rank1_runner")}

    shared_box: list[Any] = [None]

    def _sim_bcast(objs: list[Any], src: int) -> None:
        if objs[0] is not None:
            shared_box[0] = objs[0]
        else:
            objs[0] = shared_box[0]

    synchronize_autotuner_tactics(r0_cache, rank=0, world_size=2, broadcast_object_list_fn=_sim_bcast)
    updated = synchronize_autotuner_tactics(
        r1_cache, rank=1, world_size=2, broadcast_object_list_fn=_sim_bcast
    )
    print(
        f"\nRank-0 broadcast updated {updated} peer entry -> "
        f"Rank 0: {r0_cache[k_moe]}, Rank 1: {r1_cache[k_moe]}"
    )


if __name__ == "__main__":
    main()
