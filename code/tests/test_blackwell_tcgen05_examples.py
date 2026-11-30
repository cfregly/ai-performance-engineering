"""End-to-end tests for the Blackwell tcgen05 NVFP4, MXFP4, NVLink 5, and DeltaNet examples."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import torch

from ch04.tp_autotuner_tactic_sync_demo import (
    AutoTunerCacheKey,
    simulate_tp2_barrier_step_latency,
    synchronize_autotuner_tactics,
)
from ch19.mxfp4_moe_precision_regime_demo import (
    amdahls_end_to_end_speedup,
    effective_tokens_per_expert,
    gemm_arithmetic_intensity,
    reset_flashinfer_autotuner_for_batch,
    select_blackwell_decode_regime,
)
from labs.decode_optimization.frontier_mhc4_kda_mla_demo import (
    estimate_dual_stream_moe_overlap,
    kda_step_k_major,
    kda_step_v_major_coalesced,
    mhc4_pre_and_post,
    mla_kv_cache_compression_ratio,
    nope_mla_decode_absorbed,
    nope_mla_decode_decompressed,
    sinkhorn_knopp_project,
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
    assert "int main()" in cu_text
    assert "cudaFuncGetAttributes(" in cu_text

    makefile_text = (CODE_ROOT / "ch04" / "Makefile").read_text(encoding="utf-8")
    assert "nvlink5_p2p_push_cv_demo" in makefile_text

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


def test_tp2_autotuner_tactic_broadcast_eliminates_barrier_skew() -> None:
    tactic_us = {498: 112.0, 499: 149.0}
    summary = simulate_tp2_barrier_step_latency([498] * 94, [499] * 94, tactic_us)
    assert summary.mismatched_layers == 94
    assert summary.skew_penalty_ms == pytest.approx((94 * 37.0) / 1000.0)
    assert summary.synced_step_ms < summary.unsynced_step_ms

    key = AutoTunerCacheKey("trtllm_fp8_block_scale_moe", (128, 128, 4096))
    r0_cache = {key: ((16, 498), "r0_runner")}
    r1_cache = {key: ((16, 499), "r1_runner")}
    wire: list[object] = [None]

    def _bcast(objs: list[object], src: int) -> None:
        assert src == 0
        if objs[0] is not None:
            wire[0] = objs[0]
        else:
            objs[0] = wire[0]

    assert synchronize_autotuner_tactics(r0_cache, rank=0, world_size=2, broadcast_object_list_fn=_bcast) == 0
    assert synchronize_autotuner_tactics(r1_cache, rank=1, world_size=2, broadcast_object_list_fn=_bcast) == 1
    assert r1_cache[key] == ((16, 498), "r1_runner")


def test_frontier_mhc4_kda_and_absorbed_nope_mla_parity() -> None:
    gen = torch.Generator().manual_seed(37)

    # 1. mHC-4 Sinkhorn-Knopp converges to doubly stochastic Birkhoff polytope
    logits = torch.randn(4, 4, 4, generator=gen) * 0.5
    comb = sinkhorn_knopp_project(logits, num_iters=20)
    assert float((comb.sum(dim=-1) - 1.0).abs().max().item()) < 1e-4
    assert float((comb.sum(dim=-2) - 1.0).abs().max().item()) < 1e-4
    assert float(comb.min().item()) > 0.0

    streams = torch.randn(4, 4, 64, generator=gen)
    fn_w = torch.randn(24, 256, generator=gen) * 0.05
    collapsed, comb_out, next_streams = mhc4_pre_and_post(
        streams,
        fn_w,
        torch.tensor([0.1, 0.1, 0.1]),
        torch.zeros(24),
        torch.randn(4, 64, generator=gen) * 0.1,
    )
    assert collapsed.shape == (4, 64)
    assert comb_out.shape == (4, 4, 4)
    assert float((comb_out.sum(dim=-1) - 1.0).abs().max().item()) < 1e-4
    assert float((comb_out.sum(dim=-2) - 1.0).abs().max().item()) < 1e-4
    assert next_streams.shape == (4, 4, 64)

    # 2. KDA (channel-wise decay) V-major matches K-major exactly
    b, h, k_dim, v_dim = 2, 4, 128, 64
    state_vk = torch.randn(b, h, v_dim, k_dim, generator=gen)
    state_kv = state_vk.transpose(-1, -2).contiguous()
    q = torch.nn.functional.normalize(torch.randn(b, h, k_dim, generator=gen), dim=-1)
    k = torch.nn.functional.normalize(torch.randn(b, h, k_dim, generator=gen), dim=-1)
    v = torch.randn(b, h, v_dim, generator=gen)
    g_exp_k = torch.exp(-0.5 * torch.sigmoid(torch.randn(b, h, k_dim, generator=gen)))
    beta = torch.sigmoid(torch.randn(b, h, generator=gen))
    gate = torch.randn(b, h, v_dim, generator=gen)
    w_norm = torch.ones(v_dim)

    core_k, next_kv = kda_step_k_major(state_kv, q, k, v, g_exp_k, beta)
    ref_out = (
        core_k
        * torch.rsqrt(core_k.square().mean(dim=-1, keepdim=True) + 1e-5)
        * w_norm
        * torch.sigmoid(gate)
    )
    v_out, next_vk = kda_step_v_major_coalesced(
        state_vk, q, k, v, g_exp_k, beta, gate, w_norm
    )
    assert next_vk.stride(-1) == 1
    assert torch.allclose(v_out, ref_out, atol=1e-5, rtol=1e-5)
    assert torch.allclose(next_vk.transpose(-1, -2), next_kv, atol=1e-5, rtol=1e-5)

    # 3. Absorbed NoPE MLA matches decompressed MLA algebraically and compresses KV cache 24x
    q_nope = torch.randn(b, 8, 32, generator=gen)
    kv_cache = torch.randn(b, 48, 128, generator=gen)
    w_uk = torch.randn(8, 32, 128, generator=gen) * 0.1
    w_uv_t = torch.randn(8, 128, 64, generator=gen) * 0.1
    ref_mla = nope_mla_decode_decompressed(q_nope, kv_cache, w_uk, w_uv_t)
    abs_mla = nope_mla_decode_absorbed(q_nope, kv_cache, w_uk, w_uv_t)
    assert torch.allclose(abs_mla, ref_mla, atol=1e-5, rtol=1e-5)
    assert mla_kv_cache_compression_ratio(32, 128, 256, 512) == pytest.approx(24.0)

    # 4. Dual-stream MoE overlap recovers shared-expert latency minus event overhead
    sched = estimate_dual_stream_moe_overlap(routed_us=92.0, shared_us=28.0, event_overhead_us=1.5)
    assert sched.sequential_us == pytest.approx(120.0)
    assert sched.overlapped_us == pytest.approx(93.5)
    assert sched.saved_us == pytest.approx(26.5)


def test_frontier_decode_benchmark_pairs_discoverable_and_contract_clean() -> None:
    from labs.decode_optimization import (
        baseline_mhc4,
        baseline_nope_mla,
        optimized_mhc4,
        optimized_nope_mla,
    )
    from labs.decode_optimization.frontier_decode_benchmarks import Mhc4SinkhornBenchmark

    base_mla = baseline_nope_mla.get_benchmark()
    opt_mla = optimized_nope_mla.get_benchmark()
    assert base_mla.absorbed is False
    assert opt_mla.absorbed is True
    assert base_mla.get_workload_metadata() == opt_mla.get_workload_metadata()
    assert base_mla.get_custom_metrics()["mla_kv_compression_ratio"] == pytest.approx(24.0)
    assert opt_mla.get_custom_metrics()["mla_kv_compression_ratio"] == pytest.approx(24.0)

    base_mhc = baseline_mhc4.get_benchmark()
    opt_mhc = optimized_mhc4.get_benchmark()
    assert base_mhc.fused is False
    assert opt_mhc.fused is True
    assert base_mhc.get_workload_metadata() == opt_mhc.get_workload_metadata()

    with pytest.raises(ValueError, match="hc_mult == 4"):
        Mhc4SinkhornBenchmark(fused=False, hc_mult=2)

    if not torch.cuda.is_available():
        for bench in (base_mla, opt_mla, base_mhc, opt_mhc):
            with pytest.raises(RuntimeError, match="SKIPPED:"):
                bench.setup()
