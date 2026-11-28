"""Shared helpers for CUDA Graph Tree bucketing demos."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch

from core.benchmark.verification import resolve_verification_input_seed

# Default capture sizes mimic vLLM's descending cudagraph buckets.
DEFAULT_CAPTURE_BATCH_SIZES: List[int] = [1, 2, 4, 8, 16, 32]
DEFAULT_BATCH_BUCKETS: List[int] = [1, 2, 4, 8, 16, 32]
DEFAULT_SEQLEN_BUCKETS: List[int] = [64, 128, 256, 512, 1024]

_DRIFT_BATCH_SCHEDULE: List[int] = [
    1,
    1,
    2,
    1,
    4,
    1,
    2,
    1,
    8,
    1,
    2,
    1,
    4,
    1,
    2,
    1,
    16,
    1,
    2,
    1,
    4,
    1,
    2,
    1,
    8,
    1,
    2,
    1,
    4,
    1,
    2,
    1,
]

# A skewed decode traffic pattern:
# - Starts with a short "warm" burst (repeats included).
# - Then adds a deterministic "shape drift" segment where sequence length
#   increments by 1 to mimic token-by-token decode growth.
#
# The drift segment is the key motivator for bucketing: without seqlen bucketing,
# every new sequence length would require a fresh CUDA graph capture; with
# bucketing, most requests map to a small set of (batch_bucket, seqlen_bucket)
# keys that can be pre-captured and replayed.
DEFAULT_DECODE_TRAFFIC: List[Tuple[int, int]] = [
    (1, 72),
    (2, 96),
    (4, 192),
    (8, 192),
    (16, 256),
    (4, 220),
    (8, 260),
    (3, 64),
    (6, 144),
    (12, 320),
    (4, 192),
    (8, 192),
    (2, 140),
    (1, 88),
] + [
    (
        _DRIFT_BATCH_SCHEDULE[step % len(_DRIFT_BATCH_SCHEDULE)],
        64 + step,
    )
    for step in range(256)
]


@dataclass(frozen=True)
class BucketBands:
    batch_buckets: Sequence[int]
    seqlen_buckets: Sequence[int]

    def bucket(self, batch: int, seqlen: int) -> Tuple[int, int]:
        return self._round(batch, self.batch_buckets), self._round(seqlen, self.seqlen_buckets)

    @staticmethod
    def _round(value: int, bands: Sequence[int]) -> int:
        if not bands:
            return value
        for band in bands:
            if value <= band:
                return band
        return bands[-1]


@dataclass
class GraphStats:
    captures: int = 0
    prewarm_captures: int = 0
    replays: int = 0
    skipped: int = 0
    key_hits: Counter = field(default_factory=Counter)
    captures_per_key: Counter = field(default_factory=Counter)
    replays_per_key: Counter = field(default_factory=Counter)
    observed_requests: list[tuple[int, int, int]] = field(default_factory=list)

    def record_capture(self, key: Tuple[int, int], *, prewarm: bool) -> None:
        self.captures += 1
        if prewarm:
            self.prewarm_captures += 1
        self.key_hits[key] += 1
        self.captures_per_key[key] += 1

    def record_replay(self, key: Tuple[int, int]) -> None:
        self.replays += 1
        self.key_hits[key] += 1
        self.replays_per_key[key] += 1

    def record_skip(self) -> None:
        self.skipped += 1

    def summary(self) -> Dict[str, object]:
        hot = self.key_hits.most_common(6)
        return {
            "captures": self.captures,
            "prewarm_captures": self.prewarm_captures,
            "replays": self.replays,
            "skipped": self.skipped,
            "unique_keys": len(self.key_hits),
            "hot_keys": [(str(k), v) for k, v in hot],
        }


class GraphTreeSimulator:
    """
    Lightweight stand-in for CUDA Graph Trees.

    It buckets shapes, rounds batch sizes to graph capture bins, and counts
    capture vs replay events so we can see how many graphs a decode workload
    would stabilize on.
    """

    def __init__(
        self,
        *,
        bucket_bands: BucketBands,
        capture_batch_sizes: Sequence[int],
        name: str,
        pad_fn: Callable[[int], int | None] | None = None,
        capture_cost_iters: int = 0,
    ) -> None:
        self.bands = bucket_bands
        self.capture_batch_sizes = sorted(set(int(x) for x in capture_batch_sizes))
        self.name = name
        self.stats = GraphStats()
        self._seen: set[Tuple[int, int]] = set()
        self._pad_fn = pad_fn
        self._capture_cost_iters = max(int(capture_cost_iters), 0)
        self._capture_cost_sink = 0

    def _pad_batch(self, batch: int) -> int | None:
        return pad_batch_to_capture(batch, self.capture_batch_sizes, self._pad_fn)

    def _simulate_capture_cost(self) -> None:
        """CPU-side stand-in for expensive CUDA graph captures.

        Graph capture for new (batch, seqlen) shapes can be significantly more
        expensive than replay in real systems. The simulator models that by
        burning a small, deterministic amount of CPU work on every first-time
        capture. This keeps the example's performance behavior aligned with the
        intent of the chapter (bucketing reduces captures -> faster steady state).
        """
        iters = self._capture_cost_iters
        if iters <= 0:
            return
        acc = 0
        # Simple LCG-style integer mix; deterministic and cheap to compute.
        for i in range(iters):
            acc = (acc * 1664525 + 1013904223 + i) & 0xFFFFFFFF
        self._capture_cost_sink ^= acc

    def observe(self, batch: int, seqlen: int, *, prewarm: bool = False) -> bool:
        b_bucket, s_bucket = self.bands.bucket(batch, seqlen)
        padded_batch = self._pad_batch(b_bucket)
        if padded_batch is None:
            self.stats.record_skip()
            return False
        key = (padded_batch, s_bucket)
        if key in self._seen:
            self.stats.record_replay(key)
            return True
        self._simulate_capture_cost()
        self._seen.add(key)
        self.stats.record_capture(key, prewarm=prewarm)
        return True

    def prewarm(self, shapes: Iterable[Tuple[int, int]]) -> None:
        for batch, seqlen in shapes:
            self.observe(batch, seqlen, prewarm=True)

    def run(self, traffic: Iterable[Tuple[int, int]]) -> GraphStats:
        for batch, seqlen in traffic:
            admitted = self.observe(batch, seqlen, prewarm=False)
            self.stats.observed_requests.append((batch, seqlen, int(admitted)))
        return self.stats

    def format_summary(self) -> str:
        summary = self.stats.summary()
        lines = [
            f"[{self.name}] captures={summary['captures']} "
            f"(prewarm={summary['prewarm_captures']}), "
            f"replays={summary['replays']}, skipped={summary['skipped']}, "
            f"unique_keys={summary['unique_keys']}",
        ]
        hot_keys = summary["hot_keys"]
        if hot_keys:
            hot_str = ", ".join(f"{k}: {v}" for k, v in hot_keys)  # type: ignore[arg-type]
            lines.append(f"[{self.name}] hot keys -> {hot_str}")
        return "\n".join(lines)


def default_bucket_bands() -> BucketBands:
    return BucketBands(batch_buckets=DEFAULT_BATCH_BUCKETS, seqlen_buckets=DEFAULT_SEQLEN_BUCKETS)


def demo_traffic() -> List[Tuple[int, int]]:
    return list(DEFAULT_DECODE_TRAFFIC)


def benchmark_traffic() -> torch.Tensor:
    traffic = torch.tensor(DEFAULT_DECODE_TRAFFIC, dtype=torch.int64, device="cpu")
    # Keep the same drift pattern while varying the sequence lengths.
    traffic[:, 1].add_(resolve_verification_input_seed(0) % 17)
    return traffic


def capture_bins_from_vllm_config(vllm_config: object) -> List[int]:
    """
    Extract cudagraph capture batch sizes from a VllmConfig instance.
    Falls back to DEFAULT_CAPTURE_BATCH_SIZES if unavailable.
    """
    comp_cfg = getattr(vllm_config, "compilation_config", None)
    sizes = getattr(comp_cfg, "cudagraph_capture_sizes", None)
    if sizes:
        return list(sizes)
    return list(DEFAULT_CAPTURE_BATCH_SIZES)


def pad_fn_from_vllm_config(vllm_config: object) -> Callable[[int], int | None] | None:
    """
    Return VllmConfig.pad_for_cudagraph if present; otherwise None.
    """
    pad_fn = getattr(vllm_config, "pad_for_cudagraph", None)
    if callable(pad_fn):
        return pad_fn
    return None


def pad_batch_to_capture(
    batch: int,
    capture_sizes: Sequence[int],
    pad_fn: Callable[[int], int | None] | None = None,
) -> int | None:
    """
    Pad/round a batch size to the next capture size (or pad_for_cudagraph).
    Returns None if no capture size can hold the batch.
    """
    if pad_fn is not None:
            return pad_fn(batch)
    for size in sorted(set(int(x) for x in capture_sizes)):
        if batch <= size:
            return size
    return None


def load_vllm_config(model_name: Optional[str]) -> object | None:
    """
    Construct a VllmConfig via EngineArgs using the provided model name.
    Returns None if vLLM is unavailable or the config cannot be created.
    """
    if not model_name:
        return None
    try:
        from vllm.engine.arg_utils import EngineArgs  # type: ignore
    except Exception:
        return None

    try:
        engine_args = EngineArgs(
            model=model_name,
            tensor_parallel_size=1,
            enforce_eager=False,
        )
        return engine_args.create_engine_config()
    except Exception:
        return None
