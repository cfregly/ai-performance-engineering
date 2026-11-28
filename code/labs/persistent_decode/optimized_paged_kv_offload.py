"""Optimized paged KV-cache benchmark with pinned direct FP16 copies.

- Uses pinned staging buffers with direct H2D copies.
- Keeps dtype and attention work identical to the baseline pair.
"""

from __future__ import annotations

import torch

from core.benchmark.wrapper_utils import attach_benchmark_metadata
from labs.persistent_decode.paged_kv_offload_common import PagedKVConfig, PagedKVOffloadBenchmark


def get_benchmark() -> PagedKVOffloadBenchmark:
    cfg = PagedKVConfig(
        batch_size=4,
        num_heads=16,
        head_dim=128,
        max_seq_len=32768,
        page_tokens=2048,
        decode_tokens=64,
        repeat_pages=32,
        use_pinned_stage=True,
        use_async_stream=False,
        use_memmap=True,
        prefer_fp8=False,
        require_fused_fp8=False,
        fallback_dtype=torch.float16,
        prefetch_next_page=False,
        use_direct_h2d=True,
    )
    return attach_benchmark_metadata(
        PagedKVOffloadBenchmark(cfg, label="paged_kv_offload_optimized"),
        __file__,
    )

