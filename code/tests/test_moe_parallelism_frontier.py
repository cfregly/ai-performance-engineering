"""Unit tests for generalized Frontier-1T MoE GB200 NVL72 roofline, DualPipeV, and Muon NS5 planner."""

from __future__ import annotations

from dataclasses import replace

import pytest

from labs.moe_parallelism.plan import (
    SPEC_PRESETS,
    PlanEvaluator,
    analyze_distributed_muon,
    analyze_per_stage_hbm_breakdown,
    analyze_rack_topology,
    analyze_step_time_sensitivity,
    build_frontier_1t_moe_model,
    build_frontier_gb200_cluster,
    compute_newton_schulz_5_flops,
    compute_routed_moe_roofline,
)
from labs.moe_parallelism.scenarios import build_frontier_moe_gb200_scenario, get_scenario_pairs


def test_routed_moe_fp32_beta1_wgrad_roofline_cliff() -> None:
    # GB200 ridge: 2500 / 8 = 312.5 FLOP/B. B200 ridge: 2250 / 8 = 281.25 FLOP/B.
    cp8 = compute_routed_moe_roofline(1024, 7168, 2048, peak_bf16_tflops=2500.0, hbm_bw_tbps=8.0)
    cp4 = compute_routed_moe_roofline(2048, 7168, 2048, peak_bf16_tflops=2500.0, hbm_bw_tbps=8.0)

    assert cp8.ridge_point_flops_per_byte == pytest.approx(312.5)
    assert cp8.dw_fp32_beta1_flops_per_byte == pytest.approx(220.61, abs=0.2)
    assert cp8.dw_compute_bound is False
    assert cp8.fwd_dx_compute_bound is True

    assert cp4.dw_fp32_beta1_flops_per_byte == pytest.approx(387.51, abs=0.2)
    assert cp4.dw_compute_bound is True
    assert cp4.dw_effective_peak_fraction == pytest.approx(1.0)

    b200_cp8 = compute_routed_moe_roofline(1024, 7168, 2048, peak_bf16_tflops=2250.0, hbm_bw_tbps=8.0)
    assert b200_cp8.ridge_point_flops_per_byte == pytest.approx(281.25)
    assert b200_cp8.dw_compute_bound is False


def test_rack_divisibility_dualpipev_and_folded_cp_validation() -> None:
    pair = build_frontier_moe_gb200_scenario(racks=16, interconnect_tier="xdr800")
    ev = PlanEvaluator(pair.cluster, pair.model)
    base = ev.analyze(pair.baseline)
    opt = ev.analyze(pair.optimized)

    assert base.world_size_matches and base.world_size == 1152
    assert opt.world_size_matches and opt.world_size == 1152

    # Baseline PP16xEP24 = 384 GPUs/replica spans fractional racks (5.33), while opt PP6xEP24 = 144 is exact 2 racks.
    assert base.rack_topology is not None
    assert base.rack_topology.fractional_rack_replica is True
    assert base.rack_topology.cross_rack_pp_edges_per_replica == 5

    assert opt.rack_topology is not None
    assert opt.rack_topology.fractional_rack_replica is False
    assert opt.rack_topology.racks_per_replica == pytest.approx(2.0)
    assert opt.rack_topology.cross_rack_pp_edges_per_replica == 1
    assert opt.rack_topology.static_expert_imbalance_ratio == pytest.approx(1.0)

    # DualPipeV cuts pipeline bubble sharply vs 1F1B
    assert opt.bubble_fraction < base.bubble_fraction
    assert opt.bubble_fraction < 0.05

    # Static expert imbalance check when ep does not divide E
    bad_ep = replace(pair.optimized, ep=20, cp=4, dp=1)
    rt = analyze_rack_topology(pair.cluster, bad_ep, pair.model)
    assert rt.expert_gcd == 4
    assert rt.static_expert_imbalance_ratio > 1.04

    # Folded CP must divide EP
    with pytest.raises(ValueError, match="must divide EP"):
        replace(pair.optimized, ep=24, cp=5)


def test_distributed_muon_ns5_hbm_savings_and_ib_tiers() -> None:
    # Exact 5-step Newton-Schulz FLOPs for 2048 x 7168 matrix
    expected_one = 5.0 * (4.0 * (2048**2) * 7168 + 2.0 * (2048**3))
    assert compute_newton_schulz_5_flops(2048, 7168) == pytest.approx(expected_one)
    assert compute_newton_schulz_5_flops(7168, 2048) == pytest.approx(expected_one)

    pair_32 = build_frontier_moe_gb200_scenario(racks=32, interconnect_tier="xdr800", kv_heads=1)
    muon = analyze_distributed_muon(pair_32.model, pair_32.cluster, pair_32.optimized)
    assert muon.optimizer_bytes_per_param == 8
    assert muon.adamw_bytes_per_param == 12
    assert muon.optimizer_hbm_savings_pct == pytest.approx(100.0 / 3.0)
    assert 5.0 < muon.ns5_time_ms_per_gpu < 25.0
    assert muon.dp_rs_ndr400_ms == pytest.approx(2.0 * muon.dp_rs_xdr800_ms)
    assert "QK-Clip" in muon.qk_clip_note

    hbm_muon = analyze_per_stage_hbm_breakdown(
        pair_32.model, pair_32.cluster, pair_32.optimized, stage_layers=pair_32.optimized.stage_layers
    )
    hbm_adamw = analyze_per_stage_hbm_breakdown(
        pair_32.model,
        pair_32.cluster,
        replace(pair_32.optimized, optimizer="adamw"),
        stage_layers=pair_32.optimized.stage_layers,
    )
    assert hbm_muon.zero1_optimizer_gb < hbm_adamw.zero1_optimizer_gb
    assert hbm_muon.total_selective_recompute_gb < hbm_muon.total_no_gemm_recompute_gb
    assert hbm_muon.total_selective_recompute_gb < pair_32.cluster.hbm_gb


def test_configurable_racks_and_mfu_sensitivity_monotonic() -> None:
    assert "frontier_1t_moe_gb200_16rack" in SPEC_PRESETS
    assert "frontier_1t_moe_gb200_32rack" in SPEC_PRESETS
    assert build_frontier_gb200_cluster(racks=16).gpus_total == 1152
    assert build_frontier_1t_moe_model(kv_heads=8, attention_type="GQA").kv_heads == 8

    scenarios_16 = get_scenario_pairs(racks=16)
    scenarios_32 = get_scenario_pairs(racks=32)
    assert scenarios_16["frontier_moe_gb200"].cluster.gpus_total == 1152
    assert scenarios_32["frontier_moe_gb200"].cluster.gpus_total == 2304

    pair = scenarios_16["frontier_moe_gb200"]
    sens = analyze_step_time_sensitivity(pair.model, pair.cluster, pair.optimized)
    assert len(sens) == 4
    # Higher GEMM efficiency strictly lowers step time and raises MFU
    assert [r["step_time_s"] for r in sens] == sorted([r["step_time_s"] for r in sens], reverse=True)
    assert [r["mfu"] for r in sens] == sorted([r["mfu"] for r in sens])


def test_empirical_moe_cuda_benchmarks_and_muon_ns5_cpu_contracts() -> None:
    import torch

    from labs.moe_cuda import (
        baseline_moe_ep_overlap_multigpu,
        baseline_moe_wgrad_cliff,
        optimized_moe_ep_overlap_multigpu,
        optimized_moe_wgrad_cliff,
    )
    from labs.moe_cuda.muon_ns5_microbench import benchmark_muon_ns5

    base_wg = baseline_moe_wgrad_cliff.get_benchmark()
    opt_wg = optimized_moe_wgrad_cliff.get_benchmark()
    assert base_wg.num_micro_passes == 2 and base_wg.m_pass == 1024
    assert opt_wg.num_micro_passes == 1 and opt_wg.m_pass == 2048
    assert base_wg.get_workload_metadata() == opt_wg.get_workload_metadata()
    assert base_wg.get_custom_metrics()["dw_fp32_beta1_flops_per_byte"] == pytest.approx(220.61, abs=0.2)
    assert opt_wg.get_custom_metrics()["dw_fp32_beta1_flops_per_byte"] == pytest.approx(387.51, abs=0.2)

    base_ep = baseline_moe_ep_overlap_multigpu.get_benchmark()
    opt_ep = optimized_moe_ep_overlap_multigpu.get_benchmark()
    assert base_ep.overlap is False and opt_ep.overlap is True
    assert base_ep.multi_gpu_required is True and opt_ep.multi_gpu_required is True
    assert base_ep.get_workload_metadata() == opt_ep.get_workload_metadata()

    if not torch.cuda.is_available():
        for bench in (base_wg, opt_wg, base_ep, opt_ep):
            with pytest.raises(RuntimeError, match="SKIPPED:"):
                bench.setup()

    # CPU orthogonality verification for whole-matrix 5-step Newton-Schulz (NS5)
    ns_res = benchmark_muon_ns5(rows=64, cols=128, num_matrices=2, warmup=1, iters=2, device="cpu")
    assert 0.55 <= ns_res.mean_gram_diag <= 1.25
    assert ns_res.gram_offdiag_rms < 0.08
    assert ns_res.flops_per_matrix == pytest.approx(compute_newton_schulz_5_flops(64, 128))
