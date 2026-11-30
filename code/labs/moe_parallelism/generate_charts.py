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
    # DualPipeV pairs chunk 0 + final chunk on stage 0, balancing boundary work
    opt_load[0] += 1.05
    opt_load[-1] += 1.05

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
    effs = (0.40, 0.50, 0.60, 0.70)
    pair_xdr = build_frontier_moe_gb200_scenario(racks=16, interconnect_tier="xdr800")
    pair_ndr = build_frontier_moe_gb200_scenario(racks=16, interconnect_tier="ndr400")

    base_xdr = analyze_step_time_sensitivity(pair_xdr.model, pair_xdr.cluster, pair_xdr.baseline, efficiencies=effs)
    opt_xdr = analyze_step_time_sensitivity(pair_xdr.model, pair_xdr.cluster, pair_xdr.optimized, efficiencies=effs)
    opt_ndr = analyze_step_time_sensitivity(pair_ndr.model, pair_ndr.cluster, pair_ndr.optimized, efficiencies=effs)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=180)
    e_pct = [e * 100.0 for e in effs]

    ax1.plot(e_pct, [r["mfu"] * 100.0 for r in base_xdr], marker="o", color="#DC2626", linewidth=2.2, label="Naive PP16/CP8 1F1B (XDR 800G)")
    ax1.plot(e_pct, [r["mfu"] * 100.0 for r in opt_ndr], marker="^", color="#D97706", linewidth=2.0, linestyle="--", label="Balanced PP6/CP4 DualPipeV (NDR 400G)")
    ax1.plot(e_pct, [r["mfu"] * 100.0 for r in opt_xdr], marker="s", color="#059669", linewidth=2.4, label="Balanced PP6/CP4 DualPipeV (XDR 800G)")
    ax1.set_xlabel("Sustained GEMM Efficiency (% of Peak BF16)")
    ax1.set_ylabel("Modeled End-to-End MFU (%)")
    ax1.set_title("Modeled MFU Across 40%-70% GEMM Efficiency")
    ax1.legend(frameon=True, fontsize=8.5)

    ax2.plot(e_pct, [r["step_time_s"] for r in base_xdr], marker="o", color="#DC2626", linewidth=2.2, label="Naive PP16/CP8 1F1B (XDR 800G)")
    ax2.plot(e_pct, [r["step_time_s"] for r in opt_ndr], marker="^", color="#D97706", linewidth=2.0, linestyle="--", label="Balanced PP6/CP4 DualPipeV (NDR 400G)")
    ax2.plot(e_pct, [r["step_time_s"] for r in opt_xdr], marker="s", color="#059669", linewidth=2.4, label="Balanced PP6/CP4 DualPipeV (XDR 800G)")
    ax2.set_xlabel("Sustained GEMM Efficiency (% of Peak BF16)")
    ax2.set_ylabel("Modeled Global Step Time (seconds)")
    ax2.set_title("Modeled Step Time (16 NVL72 Racks = 1,152 GPUs)")
    ax2.legend(frameon=True, fontsize=8.5)

    fig.suptitle("Analytical Model: MFU & Step-Time Sensitivity (Not Measured GPU Data)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_hbm_and_overlap(out_path: Path) -> None:
    pair = build_frontier_moe_gb200_scenario(racks=16, interconnect_tier="xdr800")
    ev = PlanEvaluator(pair.cluster, pair.model)
    opt_muon = ev.analyze(pair.optimized)
    from dataclasses import replace

    opt_adamw = ev.analyze(replace(pair.optimized, optimizer="adamw"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=180)

    # Panel A: Per-stage HBM3e stacked breakdown
    labels = [
        "AdamW\n(No Recompute)",
        "AdamW\n(Selective Recomp)",
        "Muon ZeRO-1\n(No Recompute)",
        "Muon ZeRO-1\n(Selective Recomp)",
    ]
    h_a = opt_adamw.stage_hbm
    h_m = opt_muon.stage_hbm
    weights = np.array([h_a.bf16_weights_gb, h_a.bf16_weights_gb, h_m.bf16_weights_gb, h_m.bf16_weights_gb])
    grads = np.array([h_a.fp32_grad_accum_gb, h_a.fp32_grad_accum_gb, h_m.fp32_grad_accum_gb, h_m.fp32_grad_accum_gb])
    opts = np.array([h_a.zero1_optimizer_gb, h_a.zero1_optimizer_gb, h_m.zero1_optimizer_gb, h_m.zero1_optimizer_gb])
    acts = np.array(
        [
            h_a.activations_no_gemm_recompute_gb,
            h_a.activations_selective_recompute_gb,
            h_m.activations_no_gemm_recompute_gb,
            h_m.activations_selective_recompute_gb,
        ]
    )
    ws = np.array([h_a.workspace_gb] * 4)

    x = np.arange(len(labels))
    ax1.bar(x, weights, label="BF16 Weights", color="#1D4ED8")
    ax1.bar(x, grads, bottom=weights, label="FP32 Grad Accum", color="#0EA5E9")
    ax1.bar(x, opts, bottom=weights + grads, label="ZeRO-1 Optimizer", color="#8B5CF6")
    ax1.bar(x, acts, bottom=weights + grads + opts, label="Activations", color="#F59E0B")
    ax1.bar(x, ws, bottom=weights + grads + opts + acts, label="Workspace", color="#94A3B8")
    ax1.axhline(192.0, color="#DC2626", linestyle="--", linewidth=1.8, label="GB200 HBM3e (192 GB)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylabel("Per-GPU Memory (GB)")
    ax1.set_title("Per-Stage HBM3e Breakdown (PP6/EP24/CP4)")
    ax1.legend(frameon=True, fontsize=7.5, loc="upper right")

    # Panel B: DualPipeV + Bucketed Backward RS Overlap Schematic
    ax2.set_title("DualPipeV F+B & Bucketed Backward RS Timeline")
    # Row 0: Compute stream (F/B microbatches)
    compute_blocks = [(0.0, 2.0, "F(mb k)", "#2563EB"), (2.0, 2.2, "B(mb k-1)", "#059669"), (4.2, 2.0, "F(mb k+1)", "#2563EB"), (6.2, 2.2, "B(mb k)", "#059669"), (8.4, 0.6, "Muon NS5", "#7C3AED")]
    for start, dur, txt, col in compute_blocks:
        ax2.barh(2, dur, left=start, height=0.55, color=col, edgecolor="#FFFFFF")
        ax2.text(start + dur / 2, 2, txt, ha="center", va="center", color="white", fontsize=8, fontweight="bold")
    # Row 1: NVLink EP All-to-All stream
    ep_blocks = [(0.4, 1.4, "NVLink EP A2A", "#0D9488"), (2.3, 1.5, "NVLink EP A2A", "#0D9488"), (4.5, 1.4, "NVLink EP A2A", "#0D9488"), (6.5, 1.5, "NVLink EP A2A", "#0D9488")]
    for start, dur, txt, col in ep_blocks:
        ax2.barh(1, dur, left=start, height=0.55, color=col, edgecolor="#FFFFFF")
        ax2.text(start + dur / 2, 1, txt, ha="center", va="center", color="white", fontsize=7.5, fontweight="bold")
    # Row 2: IB Bucketed FP32 Reduce-Scatter stream
    ib_blocks = [(2.6, 1.7, "IB Bucket RS 0", "#D97706"), (4.5, 1.7, "IB Bucket RS 1", "#D97706"), (6.4, 1.8, "IB Bucket RS 2", "#D97706")]
    for start, dur, txt, col in ib_blocks:
        ax2.barh(0, dur, left=start, height=0.55, color=col, edgecolor="#FFFFFF")
        ax2.text(start + dur / 2, 0, txt, ha="center", va="center", color="white", fontsize=7.5, fontweight="bold")

    ax2.set_yticks([0, 1, 2])
    ax2.set_yticklabels(["IB DP Stream\n(XDR 800G)", "NVLink EP Stream\n(1.8 TB/s)", "Compute Stream\n(BF16 MMA)"])
    ax2.set_xlabel("Relative Step Progress (Schematic Overlap)")
    ax2.set_xlim(0, 9.4)
    ax2.set_ylim(-0.6, 2.7)

    fig.suptitle("Analytical Model: Per-Stage HBM3e & DualPipeV Overlap (Not Measured GPU Data)", fontsize=12.5, fontweight="bold")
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
