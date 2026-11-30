"""End-to-end tests for the Blackwell tcgen05 NVFP4, MXFP4, NVLink 5, and DeltaNet examples."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import torch

from ch19.mxfp4_moe_precision_regime_demo import (
    amdahls_end_to_end_speedup,
    effective_tokens_per_expert,
    gemm_arithmetic_intensity,
    reset_flashinfer_autotuner_for_batch,
    select_blackwell_decode_regime,
)
from labs.decode_optimization.gated_deltanet_layout_demo import (
    deltanet_step_k_major,
    deltanet_step_v_major_paired_heads,
    fused_router_and_shared_gate,
    gemma_rmsnorm,
    pack_router_and_shared_gate_weight,
    standard_rmsnorm,
    standard_rmsnorm_gated,
)
from labs.nvfp4_quantization.nvfp4_outlier_calibration_demo import (
    NVFP4_MAX_REPRESENTABLE,
    calibrate_nvfp4_activation_scale,
    quantize_dequantize_nvfp4_satfinite,
    run_outlier_comparison,
    simulate_mxfp4_e8m0_quantize_dequantize,
    simulate_mxfp8_e8m0_quantize_dequantize,
    verify_gemm_scale_direction,
)

CODE_ROOT = Path(__file__).resolve().parent.parent


def test_nvfp4_outlier_calibration_recovers_cosine_and_top1() -> None:
    rows = {(r.scenario, r.mode): r for r in run_outlier_comparison(seed=42)}

    naive = rows[("mixed_outlier_amax600", "naive_nvfp4_w4a4_ags32")]
    calibrated = rows[("mixed_outlier_amax600", "calibrated_nvfp4_w4a4")]
    mxfp4 = rows[("mixed_outlier_amax600", "mxfp4_w4a8_e8m0_zero_calib")]
    ext_cal = rows[("extreme_down_proj_amax6000", "calibrated_nvfp4_w4a4")]
    ext_guard = rows[("extreme_down_proj_amax6000", "surgical_bf16_outlier_guard")]

    # Naive a_gs=32 clips at 84.0 while moderate channels stay unclipped, distorting direction
    assert naive.clip_ceiling == pytest.approx(NVFP4_MAX_REPRESENTABLE / 32.0)
    assert naive.cosine_similarity < 0.88
    assert naive.relative_l2_error > 0.65

    # Per-layer static calibration eliminates clipping without runtime overhead
    assert calibrated.clip_ceiling is not None and calibrated.clip_ceiling > 600.0
    assert calibrated.cosine_similarity > 0.98
    assert calibrated.cosine_similarity > naive.cosine_similarity + 0.10
    assert calibrated.relative_l2_error < 0.20

    # True MXFP4 (W4A8: MXFP8 E8M0 acts x 32-elem MXFP4 E8M0 weights) needs zero calibration
    assert mxfp4.a_global_scale is None
    assert mxfp4.cosine_similarity > 0.98
    assert mxfp4.relative_l2_error < 0.20

    # Extreme amax=6,000 down_proj spikes amplify E2M1 weight error -> surgical BF16 guard fixes it
    assert ext_cal.relative_l2_error > 0.50
    assert ext_guard.cosine_similarity > 0.999
    assert ext_guard.top1_match_rate == 1.0


def test_single_gemm_mag_ratio_catches_inverted_scale_direction() -> None:
    gen = torch.Generator().manual_seed(7)
    a = torch.randn(16, 1024, generator=gen)
    w = torch.randn(32, 1024, generator=gen)

    good = verify_gemm_scale_direction(a, w, a_global_scale=4.0, w_global_scale=8.0)
    bad = verify_gemm_scale_direction(
        a, w, a_global_scale=4.0, w_global_scale=8.0, wrong_multiply_alpha=True
    )

    assert 0.99 <= good <= 1.01
    # Multiplying instead of dividing scales magnitude by (4*8)^2 = 1024x
    assert bad > 500.0


def test_mxfp8_and_mxfp4_e8m0_and_input_guards() -> None:
    x = torch.tensor(
        [[1e-4] * 32, [6071.75] * 32],
        dtype=torch.float32,
    )
    q8 = simulate_mxfp8_e8m0_quantize_dequantize(x, block_size=32)
    assert float(((q8 - x).abs() / x.abs()).max().item()) < 0.1

    q4 = simulate_mxfp4_e8m0_quantize_dequantize(x, block_size=32)
    assert float(((q4 - x).abs() / x.abs()).max().item()) < 0.25

    with pytest.raises(ValueError, match="divisible by 16"):
        quantize_dequantize_nvfp4_satfinite(torch.randn(4, 10), global_scale=1.0)
    with pytest.raises(ValueError, match="positive"):
        quantize_dequantize_nvfp4_satfinite(torch.randn(4, 16), global_scale=0.0)


def test_blackwell_precision_regime_and_autotuner_contracts() -> None:
    low = select_blackwell_decode_regime(batch_size=1, is_moe=False)
    assert low.regime == "low_batch_latency"
    assert low.recommended_backend == "persistent_megakernel"

    low_moe = select_blackwell_decode_regime(
        batch_size=4, is_moe=True, top_k=8, num_experts=128, shared_routing=False
    )
    assert low_moe.regime == "low_batch_latency"
    assert low_moe.effective_tokens_per_gemm == pytest.approx(1.0)

    dense_b8 = select_blackwell_decode_regime(batch_size=8, is_moe=False)
    assert dense_b8.recommended_backend == "cutedsl_low_latency"

    dense_b128 = select_blackwell_decode_regime(batch_size=128, is_moe=False)
    assert dense_b128.recommended_backend == "cute-dsl"

    # Active-expert M_eff floors at 1.0 even when B * top_k < num_experts
    assert effective_tokens_per_expert(8, 8, 128, shared_routing=False) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="cannot exceed"):
        effective_tokens_per_expert(8, 256, 128)

    moe_distinct = select_blackwell_decode_regime(
        batch_size=128, is_moe=True, top_k=8, num_experts=128, shared_routing=False
    )
    assert moe_distinct.regime == "high_batch_moe"
    assert moe_distinct.effective_tokens_per_gemm == pytest.approx(8.0)
    assert "MXFP4" in moe_distinct.recommended_precision
    assert effective_tokens_per_expert(128, 8, 128, shared_routing=True) == 128.0
    assert gemm_arithmetic_intensity(8.0, 0.5) == pytest.approx(32.0)

    e2e = amdahls_end_to_end_speedup(gemm_fraction=0.50, gemm_speedup=1.35)
    assert 1.13 < e2e < 1.17

    with pytest.raises(ValueError, match="non-zero"):
        reset_flashinfer_autotuner_for_batch(batch_size=64, sample_token_id=0)
    contract = reset_flashinfer_autotuner_for_batch(batch_size=64, sample_token_id=9707)
    assert contract["batch_size"] == 64
    assert contract["sample_token_id"] == 9707


def test_gated_deltanet_v_major_layout_norms_and_fused_router() -> None:
    gen = torch.Generator().manual_seed(23)
    b, h_k, h_v, v_dim, k_dim = 2, 4, 8, 32, 128

    state_vk = torch.randn(b, h_v, v_dim, k_dim, generator=gen)
    state_kv = state_vk.transpose(-1, -2).contiguous()
    q_hk = torch.nn.functional.normalize(torch.randn(b, h_k, k_dim, generator=gen), dim=-1)
    k_hk = torch.nn.functional.normalize(torch.randn(b, h_k, k_dim, generator=gen), dim=-1)
    v_hv = torch.randn(b, h_v, v_dim, generator=gen)
    decay_hv = torch.exp(-torch.rand(b, h_v, generator=gen))
    beta_hv = torch.sigmoid(torch.randn(b, h_v, generator=gen))

    out_k, new_state_kv = deltanet_step_k_major(
        state_kv,
        q_hk.repeat_interleave(2, dim=1),
        k_hk.repeat_interleave(2, dim=1),
        v_hv,
        decay_hv,
        beta_hv,
    )
    out_v, new_state_vk = deltanet_step_v_major_paired_heads(
        state_vk, q_hk, k_hk, v_hv, decay_hv, beta_hv
    )

    assert new_state_vk.stride(-1) == 1
    assert torch.allclose(out_v, out_k, atol=1e-5, rtol=1e-5)
    assert torch.allclose(new_state_vk.transpose(-1, -2), new_state_kv, atol=1e-5, rtol=1e-5)

    # Zero-centered GemmaRMSNorm (1 + w) vs standard RMSNorm (w)
    x = torch.randn(b, 64, generator=gen)
    z = torch.randn(b, 64, generator=gen)
    small_w = torch.zeros(64)
    assert gemma_rmsnorm(x, small_w).norm().item() > 1.0
    assert standard_rmsnorm(x, small_w).norm().item() == pytest.approx(0.0)
    assert standard_rmsnorm_gated(x, z, torch.ones(64)).norm().item() > 0.5

    # Load-time packed [Router(E), SharedExpertGate(1)] matches separate GEMMs exactly
    hidden = torch.randn(b, 128, generator=gen)
    router_w = torch.randn(64, 128, generator=gen)
    shared_w = torch.randn(1, 128, generator=gen)
    packed_w = pack_router_and_shared_gate_weight(router_w, shared_w)
    r_fused, s_fused = fused_router_and_shared_gate(hidden, packed_w, num_experts=64)
    assert torch.allclose(r_fused, hidden @ router_w.T, atol=1e-5, rtol=1e-5)
    assert torch.allclose(s_fused, hidden @ shared_w.T, atol=1e-5, rtol=1e-5)


def test_nvlink5_p2p_cu_enforces_double_buffer_cv_warp_reduce_and_guide_links() -> None:
    cu_path = CODE_ROOT / "ch04" / "nvlink5_p2p_push_cv_demo.cu"
    cu_text = cu_path.read_text(encoding="utf-8")
    assert "__threadfence_system()" in cu_text
    assert "st.release.sys.global.u32" in cu_text
    assert "ld.acquire.sys.global.u32" in cu_text
    assert "__ldcv(" in cu_text
    assert "__ushort_as_bfloat16(" in cu_text
    assert "__shfl_down_sync(" in cu_text
    assert "epoch & 1u" in cu_text
    assert "memcpy(&peer, &raw_peer" in cu_text
    assert "ArgmaxPair" in cu_text

    guide = CODE_ROOT / "docs" / "blackwell_tcgen05_nvfp4_guide.md"
    guide_text = guide.read_text(encoding="utf-8")
    for target in re.findall(r"\]\(([^)#]+)\)", guide_text):
        if target.startswith(("http://", "https://")):
            continue
        assert (guide.parent / target).resolve().exists(), f"Broken guide link: {target}"


def test_calibrate_nvfp4_activation_scale_headroom() -> None:
    act = torch.tensor([[100.0, -200.0]], dtype=torch.float32)
    a_gs = calibrate_nvfp4_activation_scale(act, headroom=1.5)
    assert a_gs == pytest.approx(NVFP4_MAX_REPRESENTABLE / 300.0)
