"""Optimized: Transformer Engine FP4 (Blackwell NVFP4) for prefill/TTFT.

FP4 benefits show up most clearly in the prefill (TTFT) phase where GEMMs are
large (batch * prompt_tokens rows). Small-batch decode tends to be overhead-bound
for FP4, so this benchmark uses a prefill-only workload and compares against
`baseline_decode_fp4.py` to keep the workload equivalent.
"""

from __future__ import annotations

from labs.decode_optimization.decode_common import DecodeBenchmark, DecodeConfig, attach_benchmark_metadata


def get_benchmark() -> DecodeBenchmark:
    """FP4 decode path using Transformer Engine.

    Workload matches `baseline_decode_fp4.py` exactly; only precision changes.
    """
    cfg = DecodeConfig(
        batch_size=64,
        prompt_tokens=2048,
        decode_tokens=0,
        hidden_size=8192,
        use_fp4=True,
        use_te_mlp=True,
        use_pinned_host=False,
        use_copy_stream=False,
        use_compute_stream=False,
        use_torch_compile=False,  # TE FP4 not compatible with torch.compile
        use_cuda_graphs=False,
        label="optimized_decode_fp4",
        iterations=12,
        warmup=15,
    )
    bench = attach_benchmark_metadata(DecodeBenchmark(cfg), __file__)
    bench._output_tolerance_override = (0.20, 0.22)
    return bench


