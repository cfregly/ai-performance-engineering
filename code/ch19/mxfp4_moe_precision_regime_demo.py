"""Blackwell (`sm_100a`) precision regime selector, MoE M_eff roofline, and AutoTuner hygiene.

Illustrates three empirical Blackwell decode lessons from Chapter 19:
1. Why low-batch decode (`B = 1..4`) favors persistent `W4A16` megakernels,
   higher-batch dense (`B >= 5`, `cutedsl_low_latency` up to `B = 8` and
   autotuned `cute-dsl` for `B > 8`) favors native `tcgen05` `W4A4` NVFP4 or
   `W8A8` FP8, and high-batch MoE favors `MXFP4 (W4A8: MXFP8 acts x MXFP4
   weights)` because active routed experts remain HBM weight-bandwidth bound
   (`M_eff = max(1.0, B * top_k / E)`).
2. Why BF16 KV-cache attention bounds end-to-end dense NVFP4 speedups at high
   batch sizes (Amdahl's law when attention is ~43% of step latency).
3. Why FlashInfer field runs (`0.7.3`) require clearing `AutoTuner` cache per
   batch size and seeding real non-zero tokens before warming up MoE routing.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BlackwellRegimeRecommendation:
    regime: str
    recommended_precision: str
    recommended_backend: str
    effective_tokens_per_gemm: float
    arithmetic_intensity_flops_per_byte: float
    rationale: str


def effective_tokens_per_expert(
    batch_size: int, top_k: int, num_experts: int, *, shared_routing: bool = False
) -> float:
    """Compute expected tokens per active routed expert (`M_eff`).

    Under identical dummy prompts (`shared_routing=True`), every batch item hits
    the exact same `top_k` experts, inflating `M_eff` to `B` and hiding MoE
    weight-bandwidth bottlenecks. Under mixed real users (`shared_routing=False`),
    each active expert receives `max(1.0, B * top_k / E)` tokens because unrouted
    experts stream zero weight bytes.
    """
    if batch_size <= 0 or top_k <= 0 or num_experts <= 0:
        raise ValueError("batch_size, top_k, and num_experts must be positive")
    if top_k > num_experts:
        raise ValueError(f"top_k ({top_k}) cannot exceed num_experts ({num_experts})")
    if shared_routing:
        return float(batch_size)
    return max(1.0, (batch_size * top_k) / float(num_experts))


def gemm_arithmetic_intensity(m_eff: float, bytes_per_weight: float) -> float:
    """Approximate decode GEMM arithmetic intensity (`2 * M_eff / bytes_per_weight`).

    For large weight matrices `[N, K]` where `M_eff << min(N, K)`, activation
    traffic is negligible compared to streaming weights (`N * K * bytes_per_weight`),
    so FLOPs/byte simplifies cleanly to `2 * M_eff / bytes_per_weight`.
    """
    if m_eff <= 0 or bytes_per_weight <= 0:
        raise ValueError("m_eff and bytes_per_weight must be positive")
    return (2.0 * m_eff) / bytes_per_weight


def select_blackwell_decode_regime(
    batch_size: int,
    *,
    is_moe: bool = False,
    top_k: int = 8,
    num_experts: int = 128,
    shared_routing: bool = False,
    strict_zero_calibration: bool = True,
) -> BlackwellRegimeRecommendation:
    """Select the recommended Blackwell (`sm_100a`) precision and backend."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    m_eff = (
        effective_tokens_per_expert(
            batch_size, top_k, num_experts, shared_routing=shared_routing
        )
        if is_moe
        else float(batch_size)
    )

    if batch_size <= 4:
        return BlackwellRegimeRecommendation(
            regime="low_batch_latency",
            recommended_precision="W4A16_NVFP4_or_W8A8_FP8",
            recommended_backend="persistent_megakernel",
            effective_tokens_per_gemm=m_eff,
            arithmetic_intensity_flops_per_byte=gemm_arithmetic_intensity(m_eff, 0.5),
            rationale=(
                "Decode is HBM weight-bandwidth and launch-latency bound at B=1..4. "
                "Persistent grid-synchronized kernels remove per-layer launches."
            ),
        )

    if is_moe:
        precision = (
            "MXFP4_W4A8_MXFP8_acts_x_MXFP4_weights"
            if strict_zero_calibration
            else "NVFP4_W4A4_calibrated"
        )
        return BlackwellRegimeRecommendation(
            regime="high_batch_moe",
            recommended_precision=precision,
            recommended_backend="trtllm_fp4_block_scale_moe",
            effective_tokens_per_gemm=m_eff,
            arithmetic_intensity_flops_per_byte=gemm_arithmetic_intensity(m_eff, 0.5),
            rationale=(
                "Active MoE experts remain weight-bandwidth bound at high batch "
                f"(M_eff={m_eff:.1f}). MXFP4 W4A8 halves expert VRAM and preserves "
                "E8M0 dynamic range with zero activation calibration."
            ),
        )

    backend = "cutedsl_low_latency" if batch_size <= 8 else "cute-dsl"
    return BlackwellRegimeRecommendation(
        regime="high_batch_dense",
        recommended_precision="NVFP4_W4A4_calibrated_with_outlier_guard",
        recommended_backend=backend,
        effective_tokens_per_gemm=m_eff,
        arithmetic_intensity_flops_per_byte=gemm_arithmetic_intensity(m_eff, 0.5),
        rationale=(
            f"Native tcgen05 W4A4 avoids W4A16 dequant fallbacks at B={batch_size} "
            f"(using {backend} for M <= 8 vs autotuned cute-dsl for M > 8). "
            "Pair with per-layer static activation scales and surgical BF16 outlier guards."
        ),
    )


def amdahls_end_to_end_speedup(
    gemm_fraction: float, gemm_speedup: float
) -> float:
    """Compute end-to-end decode speedup when attention/overhead stays fixed."""
    if not (0.0 < gemm_fraction <= 1.0) or gemm_speedup <= 0.0:
        raise ValueError("gemm_fraction must be in (0, 1] and gemm_speedup > 0")
    return 1.0 / ((1.0 - gemm_fraction) + (gemm_fraction / gemm_speedup))


def reset_flashinfer_autotuner_for_batch(
    batch_size: int, sample_token_id: int = 9707
) -> dict[str, int | bool]:
    """Reference pattern for isolating FlashInfer `AutoTuner` per batch size.

    In live Blackwell benchmarks, call `AutoTuner.get().clear_cache()` before
    entering `flashinfer.autotune(True)` for each batch size and seed input
    tokens with a real non-zero token id so MoE router tactics are tuned on
    realistic expert load rather than degenerate zero-token routing.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if sample_token_id <= 0:
        raise ValueError("sample_token_id must be a real non-zero token id")

    cleared = False
    try:
        from flashinfer.autotuner import AutoTuner  # type: ignore[import-not-found]

        AutoTuner.get().clear_cache()
        cleared = True
    except Exception:
        # CPU or non-FlashInfer environment: return the contract state cleanly
        cleared = False

    return {
        "batch_size": batch_size,
        "sample_token_id": sample_token_id,
        "flashinfer_cache_cleared": cleared,
    }


def main() -> None:
    print("=== Blackwell Decode Precision Regime Table ===")
    scenarios = [
        ("Dense 8B, B=1", {"batch_size": 1, "is_moe": False}),
        ("Dense 8B, B=8", {"batch_size": 8, "is_moe": False}),
        ("Dense 8B, B=128", {"batch_size": 128, "is_moe": False}),
        (
            "MoE 30B-A3B (128E, top-8), B=8 distinct",
            {"batch_size": 8, "is_moe": True, "top_k": 8, "num_experts": 128},
        ),
        (
            "MoE 30B-A3B (128E, top-8), B=128 distinct",
            {"batch_size": 128, "is_moe": True, "top_k": 8, "num_experts": 128},
        ),
        (
            "MoE 35B-A3B (256E, top-8), B=128 distinct",
            {"batch_size": 128, "is_moe": True, "top_k": 8, "num_experts": 256},
        ),
    ]
    for label, kwargs in scenarios:
        rec = select_blackwell_decode_regime(**kwargs)
        print(
            f"- {label}\n"
            f"  precision={rec.recommended_precision} | backend={rec.recommended_backend} "
            f"| M_eff={rec.effective_tokens_per_gemm:.1f} | AI={rec.arithmetic_intensity_flops_per_byte:.1f} FLOP/B"
        )

    e2e_gain = amdahls_end_to_end_speedup(gemm_fraction=0.50, gemm_speedup=1.35)
    print(
        f"\nDense B=128 Amdahl check (50% GEMM fraction, 1.35x GEMM speedup -> "
        f"{e2e_gain:.3f}x end-to-end, +{(e2e_gain - 1.0) * 100:.1f}%)"
    )
    print("AutoTuner reset contract:", reset_flashinfer_autotuner_for_batch(batch_size=128))


if __name__ == "__main__":
    main()
