"""Outlier-safe NVFP4 calibration, MXFP4 (E8M0) comparison, and scale-direction check.

Demonstrates the five practical Blackwell (`sm_100a`) NVFP4 lessons using the
lab's exact packed E2M1 + E4M3FN reference implementation alongside a real
32-element E8M0 MXFP4 (`W4A8`) reference:

1. Naive static global scale (`a_gs = 32`, clipping ceiling `2688 / 32 = 84.0`)
   clips outlier channels (`amax ~ 250`) relative to unclipped moderate
   channels, distorting output direction (cosine collapse) and Top-1 parity.
2. Per-layer disjoint-prompt calibrated static activation scale
   (`a_gs = (6.0 * 448.0) / max(amax * 1.5, 1e-3)`) eliminates clipping with
   zero runtime overhead inside a CUDA Graph.
3. `MXFP4 (W4A8: MXFP8 E8M0 activations x MXFP4 E8M0 weights)` uses power-of-2
   E8M0 scales across 32-element blocks (`2^-127` to `2^+127`), preventing
   activation clipping with zero calibration.
4. Extreme SwiGLU `down_proj` spikes (`amax ~ 6,000` paired with small
   counterbalancing weights, as in Qwen3-8B L6/L35) amplify E2M1 weight
   quantization error even without activation clipping, so a surgical BF16
   guard on those few projections restores `~1.0` cosine and `100%` Top-1.
5. Single-GEMM `mag_ratio` verification catches `global_scale` multiply-vs-divide
   mismatches before they enter an end-to-end engine (for example, in the
   FlashInfer `0.7.3` field runtime `add_rmsnorm_fp4quant` multiplies by
   `global_scale` rather than dividing).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from labs.nvfp4_quantization.reference import dequantize, pack_e2m1, quantize_blocks, unpack_e2m1

NVFP4_MAX_REPRESENTABLE = 6.0 * 448.0  # E2M1 max (6.0) * E4M3FN max (448.0)


@dataclass(frozen=True)
class QuantComparisonRow:
    scenario: str
    mode: str
    a_global_scale: float | None
    clip_ceiling: float | None
    cosine_similarity: float
    relative_l2_error: float
    top1_match_rate: float


def calibrate_nvfp4_activation_scale(
    calibration_activations: torch.Tensor, headroom: float = 1.5
) -> float:
    """Compute a zero-overhead per-layer static NVFP4 activation global scale."""
    amax = float(calibration_activations.abs().amax().item())
    return NVFP4_MAX_REPRESENTABLE / max(amax * headroom, 1e-3)


def quantize_dequantize_nvfp4_satfinite(
    values: torch.Tensor, global_scale: float
) -> torch.Tensor:
    """Hardware-faithful saturating NVFP4 round-trip (`cvt.rn.satfinite` E4M3FN scales).

    Blackwell's saturating FP8 conversion clamps block scales above `448.0` to
    `448.0` instead of emitting `NaN`, creating a hard activation clipping
    ceiling at `(6.0 * 448.0) / global_scale`.
    """
    if values.ndim != 2 or values.shape[1] % 16 != 0:
        raise ValueError("values must be a 2D tensor with columns divisible by 16")
    if global_scale <= 0.0:
        raise ValueError("global_scale must be positive")
    fp32 = values.to(torch.float32)
    rows, cols = fp32.shape
    blocks = fp32.reshape(rows, cols // 16, 16)
    raw_scales = blocks.abs().amax(dim=-1) * (1.0 / 6.0) * global_scale
    scales_fp8 = raw_scales.clamp(max=448.0).to(torch.float8_e4m3fn)
    scale_vals = scales_fp8.to(torch.float32)
    inv = torch.where(scale_vals == 0.0, 0.0, global_scale / scale_vals)
    normalized = (blocks * inv.unsqueeze(-1)).clamp(min=-6.0, max=6.0)
    packed = pack_e2m1(normalized.reshape(rows, cols))
    unpacked = unpack_e2m1(packed).reshape(rows, cols // 16, 16)
    factors = scale_vals / global_scale
    return (unpacked * factors.unsqueeze(-1)).reshape(rows, cols)


def simulate_mxfp8_e8m0_quantize_dequantize(
    values: torch.Tensor, block_size: int = 32
) -> torch.Tensor:
    """Reference MXFP8 activation round-trip with power-of-2 E8M0 block scales."""
    if values.shape[-1] % block_size != 0:
        raise ValueError(f"last dimension must be divisible by {block_size}")
    fp32 = values.to(torch.float32)
    orig_shape = fp32.shape
    blocks = fp32.reshape(-1, block_size)
    block_amax = blocks.abs().amax(dim=-1, keepdim=True)
    safe_amax = torch.clamp(block_amax, min=2.0**-126)
    exponent = torch.ceil(torch.log2(safe_amax / 448.0)).clamp(min=-127.0, max=127.0)
    e8m0_scale = torch.pow(2.0, exponent)
    scaled = (blocks / e8m0_scale).clamp(min=-448.0, max=448.0)
    q = scaled.to(torch.float8_e4m3fn).to(torch.float32)
    return (q * e8m0_scale).reshape(orig_shape)


def simulate_mxfp4_e8m0_quantize_dequantize(
    values: torch.Tensor, block_size: int = 32
) -> torch.Tensor:
    """Reference MXFP4 weight round-trip (`E2M1` values + power-of-2 `E8M0` scales per 32 elements)."""
    if values.ndim != 2 or values.shape[-1] % block_size != 0:
        raise ValueError(f"values must be 2D with last dimension divisible by {block_size}")
    fp32 = values.to(torch.float32)
    rows, cols = fp32.shape
    blocks = fp32.reshape(rows, cols // block_size, block_size)
    block_amax = blocks.abs().amax(dim=-1, keepdim=True)
    safe_amax = torch.clamp(block_amax, min=2.0**-126)
    # Power-of-2 E8M0 scale so max(block) / scale <= 6.0 (E2M1 max)
    exponent = torch.ceil(torch.log2(safe_amax / 6.0)).clamp(min=-127.0, max=127.0)
    e8m0_scale = torch.pow(2.0, exponent)
    normalized = (blocks / e8m0_scale).clamp(min=-6.0, max=6.0)
    packed = pack_e2m1(normalized.reshape(rows, cols))
    unpacked = unpack_e2m1(packed).reshape(rows, cols // block_size, block_size)
    return (unpacked * e8m0_scale).reshape(rows, cols)


def verify_gemm_scale_direction(
    a_fp32: torch.Tensor,
    w_fp32: torch.Tensor,
    a_global_scale: float,
    w_global_scale: float,
    *,
    wrong_multiply_alpha: bool = False,
) -> float:
    """Single-GEMM `mag_ratio` check verifying `alpha = 1 / (a_gs * w_gs)`."""
    ref = a_fp32 @ w_fp32.T
    qa = quantize_blocks(
        a_fp32.unsqueeze(0),
        torch.tensor([a_global_scale], dtype=torch.float32, device=a_fp32.device),
    )
    qw = quantize_blocks(
        w_fp32.unsqueeze(0),
        torch.tensor([w_global_scale], dtype=torch.float32, device=w_fp32.device),
    )
    a_scaled = dequantize(
        qa,
        torch.tensor([1.0], dtype=torch.float32, device=a_fp32.device),
    ).squeeze(0)
    w_scaled = dequantize(
        qw,
        torch.tensor([1.0], dtype=torch.float32, device=w_fp32.device),
    ).squeeze(0)
    alpha = (
        a_global_scale * w_global_scale
        if wrong_multiply_alpha
        else 1.0 / (a_global_scale * w_global_scale)
    )
    out = (a_scaled @ w_scaled.T) * alpha
    return float((out.norm() / ref.norm().clamp_min(1e-12)).item())


def _score_row(
    scenario: str,
    mode: str,
    out: torch.Tensor,
    ref_out: torch.Tensor,
    a_gs: float | None,
    ceiling: float | None,
) -> QuantComparisonRow:
    cos = float(
        torch.nn.functional.cosine_similarity(
            out.reshape(-1), ref_out.reshape(-1), dim=0
        ).item()
    )
    rel_l2 = float(((out - ref_out).norm() / ref_out.norm().clamp_min(1e-12)).item())
    top1 = float((out.argmax(dim=-1) == ref_out.argmax(dim=-1)).to(torch.float32).mean().item())
    return QuantComparisonRow(
        scenario=scenario,
        mode=mode,
        a_global_scale=a_gs,
        clip_ceiling=ceiling,
        cosine_similarity=cos,
        relative_l2_error=rel_l2,
        top1_match_rate=top1,
    )


def run_outlier_comparison(seed: int = 42) -> list[QuantComparisonRow]:
    """Compare naive NVFP4, calibrated NVFP4, true MXFP4 (W4A8), and surgical BF16 guard."""
    gen = torch.Generator().manual_seed(seed)
    batch, hidden, out_dim = 16, 256, 128
    rows: list[QuantComparisonRow] = []

    # Scenario A: Mixed unclipped moderate channels (~50) + clipped outlier channels (~600)
    # Clipping only the outlier channels at 84.0 rotates output direction and drops cosine + Top-1
    calib_mod = torch.randn(batch, hidden, generator=gen) * 1.0
    eval_mod = torch.randn(batch, hidden, generator=gen) * 1.0
    for col in range(16, 64, 8):
        calib_mod[:, col] = torch.randn(batch, generator=gen) * 45.0
        eval_mod[:, col] = torch.randn(batch, generator=gen) * 45.0
    for col in (0, 128, 192):
        calib_mod[:, col] = torch.randn(batch, generator=gen).sign() * 580.0
        eval_mod[:, col] = torch.randn(batch, generator=gen).sign() * 600.0

    weight_mod = torch.randn(out_dim, hidden, generator=gen) / math.sqrt(hidden)
    ref_mod = eval_mod @ weight_mod.T
    w_gs_mod = calibrate_nvfp4_activation_scale(weight_mod, headroom=1.0)
    w_nvfp4_mod = quantize_dequantize_nvfp4_satfinite(weight_mod, w_gs_mod)
    w_mxfp4_mod = simulate_mxfp4_e8m0_quantize_dequantize(weight_mod, block_size=32)

    naive_gs = 32.0
    a_naive = quantize_dequantize_nvfp4_satfinite(eval_mod, naive_gs)
    rows.append(
        _score_row(
            "mixed_outlier_amax600",
            "naive_nvfp4_w4a4_ags32",
            a_naive @ w_nvfp4_mod.T,
            ref_mod,
            naive_gs,
            NVFP4_MAX_REPRESENTABLE / naive_gs,
        )
    )

    cal_gs = calibrate_nvfp4_activation_scale(calib_mod, headroom=1.5)
    a_cal = quantize_dequantize_nvfp4_satfinite(eval_mod, cal_gs)
    rows.append(
        _score_row(
            "mixed_outlier_amax600",
            "calibrated_nvfp4_w4a4",
            a_cal @ w_nvfp4_mod.T,
            ref_mod,
            cal_gs,
            NVFP4_MAX_REPRESENTABLE / cal_gs,
        )
    )

    # True MXFP4 (W4A8): MXFP8 E8M0 activations x MXFP4 (32-elem E8M0) weights
    a_mxfp8 = simulate_mxfp8_e8m0_quantize_dequantize(eval_mod, block_size=32)
    rows.append(
        _score_row(
            "mixed_outlier_amax600",
            "mxfp4_w4a8_e8m0_zero_calib",
            a_mxfp8 @ w_mxfp4_mod.T,
            ref_mod,
            None,
            None,
        )
    )

    # Scenario B: Extreme down_proj outlier (amax ~ 6,000 + small counterbalancing weight)
    # Mirrors Qwen3-8B L6/L35 where 6,000x activation amplifies E2M1 weight quantization error
    calib_ext = torch.randn(batch, hidden, generator=gen) * 0.5
    eval_ext = torch.randn(batch, hidden, generator=gen) * 0.5
    for col in (7, 71):
        calib_ext[:, col] = torch.randn(batch, generator=gen).sign() * 5500.0
        eval_ext[:, col] = torch.randn(batch, generator=gen).sign() * 6000.0
    weight_ext = torch.randn(out_dim, hidden, generator=gen) / math.sqrt(hidden)
    weight_ext[:, (7, 71)] *= 0.005
    ref_ext = eval_ext @ weight_ext.T
    w_gs_ext = calibrate_nvfp4_activation_scale(weight_ext, headroom=1.0)
    w_nvfp4_ext = quantize_dequantize_nvfp4_satfinite(weight_ext, w_gs_ext)

    ext_gs = calibrate_nvfp4_activation_scale(calib_ext, headroom=1.5)
    a_ext_cal = quantize_dequantize_nvfp4_satfinite(eval_ext, ext_gs)
    rows.append(
        _score_row(
            "extreme_down_proj_amax6000",
            "calibrated_nvfp4_w4a4",
            a_ext_cal @ w_nvfp4_ext.T,
            ref_ext,
            ext_gs,
            NVFP4_MAX_REPRESENTABLE / ext_gs,
        )
    )

    bf16_ext = (eval_ext.to(torch.bfloat16) @ weight_ext.to(torch.bfloat16).T).to(torch.float32)
    rows.append(
        _score_row(
            "extreme_down_proj_amax6000",
            "surgical_bf16_outlier_guard",
            bf16_ext,
            ref_ext,
            None,
            None,
        )
    )

    return rows


def main() -> None:
    rows = run_outlier_comparison(seed=42)
    print(
        f"{'Scenario':27s} {'Mode':28s} {'a_gs':>7s} {'Ceiling':>9s} "
        f"{'Cosine':>7s} {'RelL2':>7s} {'Top1':>7s}"
    )
    print("-" * 98)
    for r in rows:
        ags_str = f"{r.a_global_scale:.3f}" if r.a_global_scale is not None else "n/a"
        ceil_str = f"{r.clip_ceiling:.1f}" if r.clip_ceiling is not None else "E8M0/BF16"
        print(
            f"{r.scenario:27s} {r.mode:28s} {ags_str:>7s} {ceil_str:>9s} "
            f"{r.cosine_similarity:7.4f} {r.relative_l2_error:7.4f} {r.top1_match_rate:7.2%}"
        )

    gen = torch.Generator().manual_seed(7)
    a = torch.randn(16, 1024, generator=gen)
    w = torch.randn(32, 1024, generator=gen)
    good_ratio = verify_gemm_scale_direction(a, w, a_global_scale=4.0, w_global_scale=8.0)
    bad_ratio = verify_gemm_scale_direction(
        a, w, a_global_scale=4.0, w_global_scale=8.0, wrong_multiply_alpha=True
    )
    print(
        f"\n1-GEMM mag_ratio check (K=1024): correct alpha=1/(a_gs*w_gs) -> {good_ratio:.4f}, "
        f"wrong alpha=(a_gs*w_gs) -> {bad_ratio:.1f}"
    )


if __name__ == "__main__":
    main()
