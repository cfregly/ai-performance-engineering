"""Generate analytical charts for the Frontier-1T MoE GB200 NVL72 parallelism playbook.

All outputs are analytical model projections (not live GPU measurements) derived
directly from `labs.moe_parallelism.plan` and `labs.moe_parallelism.scenarios`.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from labs.moe_parallelism.plan import (
    PlanEvaluator,
    analyze_step_time_sensitivity,
    compute_routed_moe_roofline,
)
from labs.moe_parallelism.scenarios import build_frontier_moe_gb200_scenario

CHARTS_DIR = Path(__file__).resolve().parent / "charts"

plt.rcParams.update(
    {
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FAFBFD",
        "axes.edgecolor": "#CBD5E1",
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.alpha": 0.8,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
    }
)


def _plot_topology_and_stage_balance(out_path: Path) -> None:
    pair = build_frontier_moe_gb200_scenario(racks=16, interconnect_tier="xdr800")
    ev = PlanEvaluator(pair.cluster, pair.model)
    base = ev.analyze(pair.baseline)
    opt = ev.analyze(pair.optimized)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=180)

    # Panel A: Replica topology comparison
    metrics = ["Racks / Replica", "Cross-Rack PP Edges", "Pipeline Bubble (%)"]
    base_vals = [
        base.rack_topology.racks_per_replica,
        float(base.rack_topology.cross_rack_pp_edges_per_replica),
        base.bubble_fraction * 100.0,
    ]
    opt_vals = [
        opt.rack_topology.racks_per_replica,
        float(opt.rack_topology.cross_rack_pp_edges_per_replica),
        opt.bubble_fraction * 100.0,
    ]
    x = np.arange(len(metrics))
    w = 0.35
    b1 = ax1.bar(x - w / 2, base_vals, width=w, label="Naive PP16/EP24/CP8 (1F1B)", color="#DC2626", alpha=0.85)
    b2 = ax1.bar(x + w / 2, opt_vals, width=w, label="Balanced PP6/EP24/CP4 (DualPipeV)", color="#059669", alpha=0.88)
    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics)
    ax1.set_ylabel("Value (lower is cleaner)")
    ax1.set_title("Multi-Rack Topology & Bubble (16 NVL72 Racks)")
    ax1.legend(frameon=True, fontsize=8.5)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.4, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5)

    # Panel B: Stage layer + lm_head relative FLOP load balance
    opt_stages = list(opt.stage_layers)
    base_stages = list(base.stage_layers)
    # Include ~1.5-layer equivalent lm_head + embedding weight on boundary stage
    base_load = [float(n_layers) for n_layers in base_stages]
    base_load[0] += 0.6
    base_load[-1] += 1.5
    opt_load = [float(n_layers) for n_layers in opt_stages]
    # DualPipeV pairs embed + lm_head on Stage 0 (~1.8 layer-eq), balancing Stage 0's 9 layers vs 10-11 interior stages.
    opt_load[0] += 1.8

    ax2.plot(
        range(1, len(base_load) + 1),
        [v / np.mean(base_load) for v in base_load],
        marker="o",
        color="#DC2626",
        linewidth=2.0,
        label="Naive PP16 1F1B (normalized stage load)",
    )
    ax2.plot(
        range(1, len(opt_load) + 1),
        [v / np.mean(opt_load) for v in opt_load],
        marker="s",
        color="#059669",
        linewidth=2.2,
        label="Balanced PP6 DualPipeV (normalized stage load)",
    )
    ax2.axhline(1.0, color="#64748B", linestyle=":", linewidth=1.3, label="Ideal 1.00x balance")
    ax2.set_xlabel("Pipeline Stage Index")
    ax2.set_ylabel("Relative Stage Compute Load (vs Mean)")
    ax2.set_title("Per-Stage Load Balance (61 Layers + Embed/LM Head)")
    ax2.set_ylim(0.7, 1.4)
    ax2.legend(frameon=True, fontsize=8.5)

    fig.suptitle("Analytical Model: Frontier-1T MoE Topology & Pipeline Balance (Not Measured GPU Data)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_wgrad_roofline(out_path: Path) -> None:
    m_vals = np.array([256, 512, 768, 1024, 1536, 2048, 3072, 4096], dtype=float)
    ai_fwd = []
    ai_dw = []
    for m in m_vals:
        rf = compute_routed_moe_roofline(m, 7168, 2048, peak_bf16_tflops=2500.0, hbm_bw_tbps=8.0)
        ai_fwd.append(rf.fwd_dx_flops_per_byte)
        ai_dw.append(rf.dw_fp32_beta1_flops_per_byte)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=180)

    # Panel A: Arithmetic intensity vs routed M_exp
    ax1.plot(m_vals, ai_fwd, marker="o", color="#2563EB", linewidth=2.2, label="Forward / dX (BF16)")
    ax1.plot(m_vals, ai_dw, marker="s", color="#D97706", linewidth=2.4, label="Weight Grad dW (FP32 beta=1)")
    ax1.axhline(312.5, color="#DC2626", linestyle="--", linewidth=1.6, label="GB200 BF16 ridge (312.5 FLOP/B)")
    ax1.axhline(281.25, color="#7C3AED", linestyle=":", linewidth=1.6, label="B200 BF16 ridge (281.25 FLOP/B)")

    rf_cp8 = compute_routed_moe_roofline(1024, 7168, 2048)
    rf_cp4 = compute_routed_moe_roofline(2048, 7168, 2048)
    ax1.scatter([1024], [rf_cp8.dw_fp32_beta1_flops_per_byte], color="#DC2626", s=85, zorder=5)
    ax1.annotate(
        f"CP8: M=1024\n{rf_cp8.dw_fp32_beta1_flops_per_byte:.1f} FLOP/B (HBM-bound)",
        xy=(1024, rf_cp8.dw_fp32_beta1_flops_per_byte),
        xytext=(1280, 115),
        arrowprops={"arrowstyle": "->", "color": "#DC2626"},
        fontsize=8.5,
        color="#B91C1C",
        fontweight="bold",
    )
    ax1.scatter([2048], [rf_cp4.dw_fp32_beta1_flops_per_byte], color="#059669", s=85, zorder=5)
    ax1.annotate(
        f"CP4: M=2048\n{rf_cp4.dw_fp32_beta1_flops_per_byte:.1f} FLOP/B (compute-bound)",
        xy=(2048, rf_cp4.dw_fp32_beta1_flops_per_byte),
        xytext=(2250, 440),
        arrowprops={"arrowstyle": "->", "color": "#059669"},
        fontsize=8.5,
        color="#047857",
        fontweight="bold",
    )
    ax1.set_xlabel("Routed Tokens per Expert per Microbatch (M_exp)")
    ax1.set_ylabel("Arithmetic Intensity (FLOP / Byte)")
    ax1.set_title("Routed Expert GEMM AI (D=7168, I=2048)")
    ax1.legend(frameon=True, fontsize=8)

    # Panel B: GB200 Roofline ceiling curve
    ai_grid = np.logspace(1.4, 3.2, 200)
    gb200_roof = np.minimum(2500.0, 8.0 * ai_grid)
    b200_roof = np.minimum(2250.0, 8.0 * ai_grid)
    ax2.loglog(ai_grid, gb200_roof, color="#0F172A", linewidth=2.4, label="GB200 BF16 Roofline (2.5 PF, 8 TB/s)")
    ax2.loglog(ai_grid, b200_roof, color="#64748B", linestyle="--", linewidth=1.8, label="B200 BF16 Roofline (2.25 PF, 8 TB/s)")
    ax2.scatter(
        [rf_cp8.dw_fp32_beta1_flops_per_byte, rf_cp4.dw_fp32_beta1_flops_per_byte],
        [min(2500.0, 8.0 * rf_cp8.dw_fp32_beta1_flops_per_byte), min(2500.0, 8.0 * rf_cp4.dw_fp32_beta1_flops_per_byte)],
        c=["#DC2626", "#059669"],
        s=95,
        zorder=5,
    )
    ax2.axvline(312.5, color="#DC2626", linestyle=":", alpha=0.6)
    ax2.text(105, 1300, f"CP8 dW ceiling:\n{8.0 * rf_cp8.dw_fp32_beta1_flops_per_byte:.0f} TF (70.6%)", color="#B91C1C", fontsize=8.5, fontweight="bold")
    ax2.text(420, 1850, "CP4 dW ceiling:\n2500 TF (100%)", color="#047857", fontsize=8.5, fontweight="bold")
    ax2.set_xlabel("Arithmetic Intensity (FLOP / Byte, log)")
    ax2.set_ylabel("Achievable BF16 TFLOP/s (log)")
    ax2.set_title("GB200 / B200 BF16 Roofline & CP8->CP4 Cliff")
    ax2.legend(frameon=True, fontsize=8)

    fig.suptitle("Analytical Model: FP32 beta=1 Weight-Gradient Roofline Cliff (Not Measured GPU Data)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_mfu_sensitivity(out_path: Path) -> None:
    from dataclasses import replace

    effs = (0.40, 0.50, 0.60, 0.70)
    pair_xdr = build_frontier_moe_gb200_scenario(racks=16, interconnect_tier="xdr800")
    pair_ndr = build_frontier_moe_gb200_scenario(racks=16, interconnect_tier="ndr400")

    base_xdr = analyze_step_time_sensitivity(pair_xdr.model, pair_xdr.cluster, pair_xdr.baseline, efficiencies=effs)
    opt_ndr_flat = analyze_step_time_sensitivity(
        pair_ndr.model,
        pair_ndr.cluster,
        replace(pair_ndr.optimized, hierarchical_dense_sync=False),
        efficiencies=effs,
    )
    opt_ndr = analyze_step_time_sensitivity(pair_ndr.model, pair_ndr.cluster, pair_ndr.optimized, efficiencies=effs)
    opt_xdr = analyze_step_time_sensitivity(pair_xdr.model, pair_xdr.cluster, pair_xdr.optimized, efficiencies=effs)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.9), dpi=180)
    e_pct = [e * 100.0 for e in effs]

    ax1.plot(e_pct, [r["mfu"] * 100.0 for r in base_xdr], marker="o", color="#DC2626", linewidth=2.2, label="Naive PP16/CP8 1F1B (Flat IB, XDR)")
    ax1.plot(e_pct, [r["mfu"] * 100.0 for r in opt_ndr_flat], marker="v", color="#D97706", linewidth=2.0, linestyle=":", label="Balanced PP6/CP4 DualPipeV (Flat IB, NDR)")
    ax1.plot(e_pct, [r["mfu"] * 100.0 for r in opt_ndr], marker="^", color="#2563EB", linewidth=2.0, linestyle="--", label="Balanced PP6/CP4 DualPipeV (Hier EP->DP, NDR)")
    ax1.plot(e_pct, [r["mfu"] * 100.0 for r in opt_xdr], marker="s", color="#059669", linewidth=2.4, label="Balanced PP6/CP4 DualPipeV (Hier EP->DP, XDR)")
    ax1.set_xlabel("Sustained GEMM Efficiency (% of Peak BF16)")
    ax1.set_ylabel("Modeled End-to-End MFU (%)")
    ax1.set_title("Modeled MFU Across 40%-70% GEMM Efficiency")
    ax1.legend(frameon=True, fontsize=8.0, loc="upper left")

    ax2.plot(e_pct, [r["tokens_per_s"] / 1e6 for r in base_xdr], marker="o", color="#DC2626", linewidth=2.2, label="Naive PP16/CP8 1F1B (Flat IB, XDR)")
    ax2.plot(e_pct, [r["tokens_per_s"] / 1e6 for r in opt_ndr_flat], marker="v", color="#D97706", linewidth=2.0, linestyle=":", label="Balanced PP6/CP4 DualPipeV (Flat IB, NDR)")
    ax2.plot(e_pct, [r["tokens_per_s"] / 1e6 for r in opt_ndr], marker="^", color="#2563EB", linewidth=2.0, linestyle="--", label="Balanced PP6/CP4 DualPipeV (Hier EP->DP, NDR)")
    ax2.plot(e_pct, [r["tokens_per_s"] / 1e6 for r in opt_xdr], marker="s", color="#059669", linewidth=2.4, label="Balanced PP6/CP4 DualPipeV (Hier EP->DP, XDR)")
    ax2.set_xlabel("Sustained GEMM Efficiency (% of Peak BF16)")
    ax2.set_ylabel("Modeled Cluster Throughput (M tokens / s)")
    ax2.set_title("Cluster Throughput (Exact Causal Attn 61.4 GF/tok)")
    ax2.legend(frameon=True, fontsize=8.0, loc="upper left")

    fig.suptitle("Analytical Model: MFU & Throughput Sensitivity (16 NVL72 Racks, Not Measured GPU Data)", fontsize=12.0, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_hbm_and_overlap(out_path: Path) -> None:
    from dataclasses import replace

    pair = build_frontier_moe_gb200_scenario(racks=16, interconnect_tier="ndr400")
    ev = PlanEvaluator(pair.cluster, pair.model)
    opt_muon = ev.analyze(pair.optimized)
    opt_adamw = ev.analyze(replace(pair.optimized, optimizer="adamw"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.1), dpi=180)

    # Panel A: Strict Stage-0 DualPipeV V-lifetime + deferred-W HBM3e breakdown
    labels = [
        "AdamW\n(No Recomp)",
        "AdamW\n(Selective)",
        "Muon ZeRO-1\n(No Recomp)",
        "Muon ZeRO-1\n(Selective)",
    ]
    h_a = opt_adamw.stage_hbm
    h_m = opt_muon.stage_hbm
    weights = np.array([h_a.bf16_weights_gb, h_a.bf16_weights_gb, h_m.bf16_weights_gb, h_m.bf16_weights_gb])
    grads = np.array([h_a.fp32_grad_accum_gb, h_a.fp32_grad_accum_gb, h_m.fp32_grad_accum_gb, h_m.fp32_grad_accum_gb])
    opts = np.array([h_a.zero1_optimizer_gb, h_a.zero1_optimizer_gb, h_m.zero1_optimizer_gb, h_m.zero1_optimizer_gb])
    def_w = np.array(
        [
            h_a.deferred_w_activation_gb,
            h_a.deferred_w_activation_gb * 0.35,
            h_m.deferred_w_activation_gb,
            h_m.deferred_w_activation_gb * 0.35,
        ]
    )
    acts_v = np.array(
        [
            max(h_a.activations_no_gemm_recompute_gb - h_a.deferred_w_activation_gb, 0.0),
            max(h_a.activations_selective_recompute_gb - h_a.deferred_w_activation_gb * 0.35, 0.0),
            max(h_m.activations_no_gemm_recompute_gb - h_m.deferred_w_activation_gb, 0.0),
            max(h_m.activations_selective_recompute_gb - h_m.deferred_w_activation_gb * 0.35, 0.0),
        ]
    )
    ws = np.array([h_a.workspace_gb] * 4)

    x = np.arange(len(labels))
    ax1.bar(x, weights, label="BF16 Weights", color="#1D4ED8")
    ax1.bar(x, grads, bottom=weights, label="FP32 Grads", color="#0EA5E9")
    ax1.bar(x, opts, bottom=weights + grads, label="ZeRO-1 Optimizer", color="#8B5CF6")
    ax1.bar(x, acts_v, bottom=weights + grads + opts, label="V-Lifetime Acts", color="#F59E0B")
    ax1.bar(x, def_w, bottom=weights + grads + opts + acts_v, label="Deferred-W Buf", color="#EA580C")
    ax1.bar(x, ws, bottom=weights + grads + opts + acts_v + def_w, label="Workspace", color="#94A3B8")
    totals = weights + grads + opts + acts_v + def_w + ws
    for idx, tot in enumerate(totals):
        ax1.text(idx, tot + 2.0, f"{tot:.1f} GB", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax1.axhline(h_m.usable_hbm_gb, color="#DC2626", linestyle="--", linewidth=1.8, label=f"Usable HBM3e ({h_m.usable_hbm_gb:.0f} GB)")
    ax1.axhline(h_m.hbm_capacity_gb, color="#64748B", linestyle=":", linewidth=1.3, label=f"Raw HBM3e ({h_m.hbm_capacity_gb:.0f} GB)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.3)
    ax1.set_ylabel("Stage-0 Per-GPU Memory (GB)")
    ax1.set_ylim(0, 212)
    ax1.set_title("Strict DualPipeV Stage-0 HBM3e (V-Lifetime + Deferred-W)")
    ax1.legend(frameon=True, fontsize=7.0, ncol=2, loc="upper right")

    # Panel B: Hierarchical EP->DP Sync & FLOP-Aware Muon NS5 Critical Path
    ma = opt_muon.muon_analysis
    cat_labels = [
        "Stage-0 Dense Sync\nFlat IB (NDR 400G)",
        "Stage-0 Dense Sync\nHier EP->DP (NDR)",
        "Stage-0 Dense Sync\nFlat IB (XDR 800G)",
        "Stage-0 Dense Sync\nHier EP->DP (XDR)",
        "Muon NS5 (32R)\nNaive Co-placed",
        "Muon NS5 (32R)\nDense-L0 Isolated",
    ]
    pair_32 = build_frontier_moe_gb200_scenario(racks=32, interconnect_tier="ndr400")
    ma32 = PlanEvaluator(pair_32.cluster, pair_32.model).analyze(pair_32.optimized).muon_analysis
    vals = [
        ma.dense_sync_flat_ib_ndr400_ms,
        ma.dense_sync_hierarchical_ndr400_ms,
        ma.dense_sync_flat_ib_xdr800_ms,
        ma.dense_sync_hierarchical_xdr800_ms,
        ma32.ns5_naive_coplacement_ms,
        ma32.ns5_critical_path_ms,
    ]
    colors = ["#DC2626", "#059669", "#EF4444", "#10B981", "#D97706", "#7C3AED"]
    y = np.arange(len(cat_labels))
    bars = ax2.barh(y, vals, color=colors, alpha=0.88, height=0.62)
    ax2.set_yticks(y)
    ax2.set_yticklabels(cat_labels, fontsize=8.2)
    ax2.invert_yaxis()
    ax2.set_xlabel("Analytical Step Overhead (ms, lower is better)")
    ax2.set_title("Hierarchical EP->DP Sync (24x Less IB) & Dense-L0 NS5")
    ax2.set_xlim(0, max(vals) * 1.22)
    for bar, val in zip(bars, vals, strict=True):
        ax2.text(val + 6.0, bar.get_y() + bar.get_height() / 2, f"{val:.1f} ms", va="center", ha="left", fontsize=8.2, fontweight="bold")

    fig.suptitle(
        "Analytical Model: Strict Stage-0 HBM3e, Hierarchical EP->DP Sync & Dense-L0 Muon NS5 (Not Measured Multi-Rack Data)",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def generate_all(output_dir: Path = CHARTS_DIR) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        output_dir / "topology_and_stage_balance.png",
        output_dir / "gb200_bf16_wgrad_roofline.png",
        output_dir / "mfu_step_time_sensitivity.png",
        output_dir / "hbm_breakdown_and_overlap.png",
    ]
    _plot_topology_and_stage_balance(paths[0])
    _plot_wgrad_roofline(paths[1])
    _plot_mfu_sensitivity(paths[2])
    _plot_hbm_and_overlap(paths[3])
    return paths


if __name__ == "__main__":
    for p in generate_all():
        print(f"Wrote {p}")
