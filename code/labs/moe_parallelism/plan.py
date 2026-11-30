"""Scenario builder for the MoE parallelism lab."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

BYTES_PER_GB = 1024 ** 3


def _even_split(total: int, parts: int) -> List[int]:
    base = total // parts
    remainder = total % parts
    return [base + (1 if idx < remainder else 0) for idx in range(parts)]


def _bytes_to_gb(value: float) -> float:
    return value / BYTES_PER_GB


def _bytes_to_ms(value_bytes: float, bandwidth_GBps: float) -> float:
    # Network rates are decimal GB/s, unlike the binary memory-size helper.
    if value_bytes == 0:
        return 0.0
    if bandwidth_GBps <= 0:
        return math.inf
    seconds = value_bytes / (bandwidth_GBps * 1e9)
    return seconds * 1e3


@dataclass(frozen=True)
class ClusterSpec:
    """Hardware cluster description."""

    name: str
    nodes: int
    gpus_per_node: int
    nics_per_node: int
    nic_bandwidth_gbps: float
    nvlink_bandwidth_tbps: float
    hbm_gb: float
    interconnect: str = "InfiniBand"
    gpus_per_rack: int = 72
    peak_bf16_tflops: float = 2500.0
    hbm_bw_tbps: float = 8.0
    ib_usable_gbps_per_gpu: float = 80.0

    @property
    def gpus_total(self) -> int:
        return self.nodes * self.gpus_per_node

    @property
    def nic_bandwidth_GBps(self) -> float:
        return (self.nic_bandwidth_gbps / 8.0) * self.nics_per_node

    @property
    def nvlink_bandwidth_GBps(self) -> float:
        return self.nvlink_bandwidth_tbps * 1000

    @property
    def bf16_ridge_point_flops_per_byte(self) -> float:
        if self.hbm_bw_tbps <= 0:
            return math.inf
        return self.peak_bf16_tflops / self.hbm_bw_tbps


@dataclass(frozen=True)
class ModelSpec:
    """Model metadata used for sizing calculations."""

    name: str
    params_billion: float
    hidden_size: int
    sequence_length: int
    layers: int
    moe_layers: int
    experts_total: int
    router_topk: int = 2
    ffn_expansion: int = 4
    dtype_bytes: int = 2
    moe_intermediate_size: Optional[int] = None
    dense_intermediate_size: Optional[int] = None
    shared_experts: int = 0
    num_heads: int = 64
    kv_heads: int = 8
    head_dim_qk: int = 128
    head_dim_v: int = 128
    vocab_size: int = 131072
    attention_type: str = "GQA"

    @property
    def effective_moe_intermediate(self) -> int:
        if self.moe_intermediate_size is not None:
            return self.moe_intermediate_size
        return max(self.hidden_size * self.ffn_expansion // 4, 1)

    @property
    def effective_dense_intermediate(self) -> int:
        if self.dense_intermediate_size is not None:
            return self.dense_intermediate_size
        return max(self.hidden_size * self.ffn_expansion, 1)


def build_frontier_gb200_cluster(
    racks: int = 16,
    *,
    interconnect_tier: str = "xdr800",
    gpus_per_rack: int = 72,
) -> ClusterSpec:
    """Build a configurable multi-rack GB200 NVL72 cluster specification."""
    if racks <= 0:
        raise ValueError("racks must be positive")
    if gpus_per_rack <= 0 or gpus_per_rack % 8 != 0:
        raise ValueError("gpus_per_rack must be a positive multiple of 8")
    tier = interconnect_tier.strip().lower()
    if tier == "ndr400":
        nic_gbps = 400.0
        usable_gbps = 40.0
        tier_label = "NDR 400G IB (40 GB/s usable/GPU)"
    elif tier == "xdr800":
        nic_gbps = 800.0
        usable_gbps = 80.0
        tier_label = "XDR 800G IB (80 GB/s usable/GPU)"
    else:
        raise ValueError("interconnect_tier must be 'ndr400' or 'xdr800'")

    gpus_total = racks * gpus_per_rack
    nodes = gpus_total // 8
    return ClusterSpec(
        name=f"GB200 NVL{gpus_per_rack} ({racks} racks = {gpus_total:,} GPUs, {tier_label})",
        nodes=nodes,
        gpus_per_node=8,
        nics_per_node=8,
        nic_bandwidth_gbps=nic_gbps,
        nvlink_bandwidth_tbps=1.8,
        hbm_gb=192.0,
        interconnect="InfiniBand",
        gpus_per_rack=gpus_per_rack,
        peak_bf16_tflops=2500.0,
        hbm_bw_tbps=8.0,
        ib_usable_gbps_per_gpu=usable_gbps,
    )


def build_frontier_1t_moe_model(*, kv_heads: int = 1, attention_type: str = "MQA") -> ModelSpec:
    """Build a generalized public 1T-class sparse MoE model specification."""
    if kv_heads <= 0:
        raise ValueError("kv_heads must be positive")
    return ModelSpec(
        name=f"Frontier-1T Sparse MoE (61L = 1D+60MoE, 384E top-8 + 1 shared, {attention_type})",
        params_billion=1000.0,
        hidden_size=7168,
        sequence_length=16384,
        layers=61,
        moe_layers=60,
        experts_total=384,
        router_topk=8,
        ffn_expansion=4,
        dtype_bytes=2,
        moe_intermediate_size=2048,
        dense_intermediate_size=18432,
        shared_experts=1,
        num_heads=64,
        kv_heads=kv_heads,
        head_dim_qk=192,
        head_dim_v=128,
        vocab_size=131072,
        attention_type=attention_type,
    )


DEFAULT_SPEC_PRESET = "gpt_oss_120b_gb200_ib"


def _build_spec_presets() -> Dict[str, Tuple[ClusterSpec, ModelSpec]]:
    gpt_cluster_ib = ClusterSpec(
        name="GB200 NVL72 (8 racks, dual 800G CX8)",
        nodes=72,
        gpus_per_node=8,
        nics_per_node=2,
        nic_bandwidth_gbps=800.0,
        nvlink_bandwidth_tbps=1.8,
        hbm_gb=192.0,
        interconnect="InfiniBand",
    )
    gpt_cluster_eth = ClusterSpec(
        name="GB200 NVL72 (8 racks, dual 400G Ethernet)",
        nodes=72,
        gpus_per_node=8,
        nics_per_node=2,
        nic_bandwidth_gbps=400.0,
        nvlink_bandwidth_tbps=1.8,
        hbm_gb=192.0,
        interconnect="Ethernet",
    )
    gpt_model = ModelSpec(
        name="GPT-OSS-120B MoE",
        params_billion=120.0,
        hidden_size=10240,
        sequence_length=4096,
        layers=96,
        moe_layers=32,
        experts_total=256,
        router_topk=2,
        ffn_expansion=4,
        dtype_bytes=2,
    )
    deepseek_model = ModelSpec(
        name="DeepSeek-R1-678B MoE",
        params_billion=678.0,
        hidden_size=14336,
        sequence_length=4096,
        layers=128,
        moe_layers=48,
        experts_total=256,
        router_topk=2,
        ffn_expansion=4,
        dtype_bytes=2,
    )
    dgx_cluster = ClusterSpec(
        name="DGX A100 (16 nodes, dual HDR100)",
        nodes=16,
        gpus_per_node=8,
        nics_per_node=2,
        nic_bandwidth_gbps=100.0,
        nvlink_bandwidth_tbps=0.6,
        hbm_gb=80.0,
        gpus_per_rack=8,
        peak_bf16_tflops=312.0,
        hbm_bw_tbps=2.0,
        ib_usable_gbps_per_gpu=25.0,
    )
    dgx_model = ModelSpec(
        name="175B MoE Transformer",
        params_billion=175.0,
        hidden_size=12288,
        sequence_length=2048,
        layers=96,
        moe_layers=24,
        experts_total=128,
        router_topk=2,
        ffn_expansion=4,
        dtype_bytes=2,
    )
    frontier_cluster_16r = build_frontier_gb200_cluster(racks=16, interconnect_tier="xdr800")
    frontier_cluster_32r = build_frontier_gb200_cluster(racks=32, interconnect_tier="xdr800")
    frontier_model = build_frontier_1t_moe_model(kv_heads=1, attention_type="MQA")
    return {
        "gpt_oss_120b_gb200_ib": (gpt_cluster_ib, gpt_model),
        "gpt_oss_120b_gb200_ethernet": (gpt_cluster_eth, gpt_model),
        "deepseek_r1_678b_gb200_ib": (gpt_cluster_ib, deepseek_model),
        "dgx_a100_175b": (dgx_cluster, dgx_model),
        "frontier_1t_moe_gb200_16rack": (frontier_cluster_16r, frontier_model),
        "frontier_1t_moe_gb200_32rack": (frontier_cluster_32r, frontier_model),
    }


SPEC_PRESETS: Dict[str, Tuple[ClusterSpec, ModelSpec]] = _build_spec_presets()
AVAILABLE_SPEC_PRESETS: Tuple[str, ...] = tuple(sorted(SPEC_PRESETS.keys()))
_ACTIVE_SPEC_PRESET = DEFAULT_SPEC_PRESET
DEFAULT_CLUSTER: ClusterSpec
DEFAULT_MODEL: ModelSpec


def set_active_spec_preset(name: str) -> None:
    """Update the global default cluster/model preset."""
    global _ACTIVE_SPEC_PRESET, DEFAULT_CLUSTER, DEFAULT_MODEL
    if name not in SPEC_PRESETS:
        raise ValueError(
            f"Unknown spec preset '{name}'. Available: {', '.join(AVAILABLE_SPEC_PRESETS)}"
        )
    _ACTIVE_SPEC_PRESET = name
    cluster, model = SPEC_PRESETS[name]
    DEFAULT_CLUSTER = cluster
    DEFAULT_MODEL = model


def get_active_spec_preset() -> str:
    return _ACTIVE_SPEC_PRESET


def get_default_cluster_spec() -> ClusterSpec:
    return DEFAULT_CLUSTER


def get_default_model_spec() -> ModelSpec:
    return DEFAULT_MODEL


def resolve_specs() -> Tuple[ClusterSpec, ModelSpec]:
    return DEFAULT_CLUSTER, DEFAULT_MODEL


# Initialize defaults
set_active_spec_preset(DEFAULT_SPEC_PRESET)


@dataclass
class ParallelismPlan:
    """Parallelism and scheduling choices for the lab."""

    name: str
    dp: int
    pp: int
    tp: int
    ep: int
    microbatch_sequences: int
    microbatches: int
    experts_per_gpu: int
    capacity_factor: float
    dense_checkpoint_fraction: float = 1.0
    moe_checkpoint_fraction: float = 1.0
    stage_layers: Optional[List[int]] = None
    cross_node_ep: bool = False
    cp: int = 1
    schedule: str = "1F1B"
    optimizer: str = "adamw"
    dp_overlap: bool = False
    hierarchical_dense_sync: bool = True
    gemm_efficiency: float = 0.55
    notes: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.dense_checkpoint_fraction <= 0 or self.dense_checkpoint_fraction > 1:
            raise ValueError("dense_checkpoint_fraction must be in (0, 1]")
        if self.moe_checkpoint_fraction <= 0 or self.moe_checkpoint_fraction > 1:
            raise ValueError("moe_checkpoint_fraction must be in (0, 1]")
        if self.microbatches <= 0:
            raise ValueError("microbatches must be positive")
        if self.microbatch_sequences <= 0:
            raise ValueError("microbatch_sequences must be positive")
        if self.experts_per_gpu <= 0:
            raise ValueError("experts_per_gpu must be positive")
        if self.capacity_factor <= 0:
            raise ValueError("capacity_factor must be positive")
        if self.cp <= 0:
            raise ValueError("cp must be positive")
        if self.cp > 1 and self.ep % self.cp != 0:
            raise ValueError(f"Folded CP ({self.cp}) must divide EP ({self.ep})")
        if self.schedule not in {"1F1B", "DualPipeV"}:
            raise ValueError("schedule must be '1F1B' or 'DualPipeV'")
        if self.optimizer not in {"adamw", "muon"}:
            raise ValueError("optimizer must be 'adamw' or 'muon'")
        if self.gemm_efficiency <= 0 or self.gemm_efficiency > 1.0:
            raise ValueError("gemm_efficiency must be in (0, 1]")


@dataclass(frozen=True)
class RooflineAnalysis:
    """BF16 forward/dX and FP32 beta=1 weight-gradient (dW) roofline diagnostics."""

    routed_m_exp: float
    hidden_dim: int
    intermediate_dim: int
    ridge_point_flops_per_byte: float
    fwd_dx_flops_per_byte: float
    dw_fp32_beta1_flops_per_byte: float
    fwd_dx_compute_bound: bool
    dw_compute_bound: bool
    dw_effective_peak_fraction: float


@dataclass(frozen=True)
class RackTopologyAnalysis:
    """Multi-rack NVL72 domain, divisibility, skew variance, and cross-rack PP diagnostics."""

    gpus_per_rack: int
    gpus_per_replica: int
    racks_per_replica: float
    fractional_rack_replica: bool
    ep_within_rack: bool
    expert_gcd: int
    static_expert_imbalance_ratio: float
    cross_rack_pp_edges_per_replica: int
    experts_per_gpu: float = 0.0
    dynamic_skew_variance_reduction_vs_full_rack_ep: float = 1.0
    pp_outbound_mb_per_mb: float = 0.0
    pp_ib_duty_cycle_pct: float = 0.0


@dataclass(frozen=True)
class MqaBackwardAnalysis:
    """MQA/GQA dK/dV backward split-head occupancy and L2-residency diagnostics."""

    q_per_kv_heads: int
    kv_bf16_mb: float
    kv_nvlink_ag_us: float
    kv_tiles: int
    sm_count: int
    l2_capacity_mb: float
    g1_ctas: int
    g1_waves: float
    recommended_split_g: int
    recommended_ctas: int
    recommended_waves: float
    recommended_fp32_partial_mb: float
    full_split_ctas: int
    full_split_fp32_partial_mb: float
    l2_resident_ok: bool
    l2_reduce_us: float
    summary_note: str


@dataclass(frozen=True)
class MuonOptimizerAnalysis:
    """Whole-matrix ZeRO-1 Distributed Muon vs AdamW analytical breakdown."""

    optimizer: str
    ns5_flops_per_routed_matrix: float
    ns5_total_model_flops: float
    ns5_flops_per_gpu: float
    ns5_time_ms_per_gpu: float
    optimizer_bytes_per_param: int
    adamw_bytes_per_param: int
    optimizer_hbm_savings_pct: float
    dp_rs_ndr400_ms: float
    dp_rs_xdr800_ms: float
    dp_rs_overlapped: bool
    qk_clip_note: str
    ns5_achieved_tflops_assumed: float = 975.5
    ns5_bottleneck_matrix: str = ""
    ns5_max_single_matrix_flops: float = 0.0
    ns5_max_single_matrix_ms: float = 0.0
    ns5_critical_path_ms: float = 0.0
    ns5_naive_coplacement_ms: float = 0.0
    stage0_non_routed_params_b: float = 0.0
    dense_sync_flat_ib_ndr400_ms: float = 0.0
    dense_sync_flat_ib_xdr800_ms: float = 0.0
    dense_sync_ep_nvlink_ms: float = 0.0
    dense_sync_hierarchical_ndr400_ms: float = 0.0
    dense_sync_hierarchical_xdr800_ms: float = 0.0
    dense_sync_ib_reduction_factor: float = 1.0


@dataclass(frozen=True)
class StageHbmBreakdown:
    """Per-stage HBM3e breakdown for BF16 weights, FP32 grads, ZeRO-1 optimizer, and activations."""

    bf16_weights_gb: float
    fp32_grad_accum_gb: float
    zero1_optimizer_gb: float
    activations_no_gemm_recompute_gb: float
    activations_selective_recompute_gb: float
    workspace_gb: float
    total_no_gemm_recompute_gb: float
    total_selective_recompute_gb: float
    hbm_capacity_gb: float
    usable_hbm_gb: float = 186.0
    deferred_w_activation_gb: float = 0.0
    peak_headroom_no_recompute_gb: float = 0.0
    nvlink_xdisp_redispatch_savings_pct: float = 0.0
    nvlink_xdisp_redispatch_ms: float = 0.0
    grace_c2c_offload_chunk0_gb: float = 0.0
    grace_c2c_offload_chunk0_ms: float = 0.0
    skew_relief_valves: Tuple[str, ...] = ()


def compute_routed_moe_roofline(
    routed_m_exp: float,
    hidden_dim: int,
    intermediate_dim: int,
    *,
    peak_bf16_tflops: float = 2500.0,
    hbm_bw_tbps: float = 8.0,
) -> RooflineAnalysis:
    """Compute BF16 forward/dX and FP32 beta=1 weight-gradient arithmetic intensity."""
    if routed_m_exp <= 0 or hidden_dim <= 0 or intermediate_dim <= 0:
        raise ValueError("routed_m_exp, hidden_dim, and intermediate_dim must be positive")
    ridge = peak_bf16_tflops / hbm_bw_tbps if hbm_bw_tbps > 0 else math.inf
    m = float(routed_m_exp)
    k = float(hidden_dim)
    n = float(intermediate_dim)

    flops = 2.0 * m * k * n
    fwd_dx_bytes = 2.0 * (m * k + m * n + k * n)
    # FP32 beta=1 dW reads BF16 inputs (2*M*(K+N)) and reads+writes FP32 accum (8*K*N)
    dw_bytes = 2.0 * m * (k + n) + 8.0 * k * n

    ai_fwd = flops / fwd_dx_bytes
    ai_dw = flops / dw_bytes
    dw_eff = min(1.0, ai_dw / ridge) if math.isfinite(ridge) and ridge > 0 else 1.0

    return RooflineAnalysis(
        routed_m_exp=m,
        hidden_dim=hidden_dim,
        intermediate_dim=intermediate_dim,
        ridge_point_flops_per_byte=ridge,
        fwd_dx_flops_per_byte=ai_fwd,
        dw_fp32_beta1_flops_per_byte=ai_dw,
        fwd_dx_compute_bound=ai_fwd >= ridge,
        dw_compute_bound=ai_dw >= ridge,
        dw_effective_peak_fraction=dw_eff,
    )


def compute_newton_schulz_5_flops(m: int, n: int) -> float:
    """Exact 5-step Newton-Schulz FLOPs for a 2D matrix with smaller dim m <= n."""
    small = float(min(m, n))
    large = float(max(m, n))
    # 5 iterations of (X @ X^T -> 2*m^2*n, B @ X -> 2*m^2*n, B @ B -> 2*m^3)
    return 5.0 * (4.0 * small * small * large + 2.0 * small * small * small)


def compute_causal_useful_flops_per_token(model: ModelSpec) -> Tuple[float, float, float]:
    """Return (active_params, causal_attn_flops_per_tok, total_useful_flops_per_tok).

    Causal useful attention FLOPs (forward + backward, excluding FlashAttention recompute):
    3 * L * S * H * (d_qk + d_v) per token.
    """
    d = float(model.hidden_size)
    i_moe = float(model.effective_moe_intermediate)
    i_dense = float(model.effective_dense_intermediate)
    active_moe_params = 3.0 * d * i_moe * (model.router_topk + model.shared_experts) * model.moe_layers
    dense_layers = max(model.layers - model.moe_layers, 0)
    dense_ffn_params = 3.0 * d * i_dense * dense_layers
    attn_params = model.layers * d * (
        model.num_heads * (model.head_dim_qk + model.head_dim_v)
        + model.kv_heads * (model.head_dim_qk + model.head_dim_v)
    )
    lm_head_params = d * model.vocab_size
    active_params = active_moe_params + dense_ffn_params + attn_params + lm_head_params
    causal_attn_flops = (
        3.0
        * model.layers
        * model.sequence_length
        * model.num_heads
        * (model.head_dim_qk + model.head_dim_v)
    )
    total_flops = 6.0 * active_params + causal_attn_flops
    return active_params, causal_attn_flops, total_flops


def analyze_mqa_backward_split_head(
    model: ModelSpec,
    *,
    sm_count: int = 148,
    l2_capacity_mb: float = 126.0,
    nvlink_usable_gbps: float = 720.0,
) -> MqaBackwardAnalysis:
    """Evaluate MQA/GQA dK/dV backward split-head occupancy and Blackwell L2 residency."""
    q_per_kv = max(model.num_heads // max(model.kv_heads, 1), 1)
    kv_bf16_bytes = float(model.sequence_length * model.kv_heads * (model.head_dim_qk + model.head_dim_v) * 2)
    kv_bf16_mb = kv_bf16_bytes / 1e6
    kv_nvlink_ag_us = (kv_bf16_bytes / (nvlink_usable_gbps * 1e9)) * 1e6 if nvlink_usable_gbps > 0 else 0.0

    kv_tiles = max(math.ceil(model.sequence_length / 128), 1) * max(model.kv_heads, 1)
    fp32_single_bytes = float(model.sequence_length * model.kv_heads * (model.head_dim_qk + model.head_dim_v) * 4)
    fp32_single_mb = fp32_single_bytes / 1e6

    divisors = [g for g in range(1, q_per_kv + 1) if q_per_kv % g == 0]
    chosen_g = 1
    for g in divisors:
        waves = (kv_tiles * g) / max(sm_count, 1)
        if waves >= 2.0 and g * fp32_single_mb <= l2_capacity_mb:
            chosen_g = g
            break
    else:
        fitting = [g for g in divisors if g * fp32_single_mb <= l2_capacity_mb]
        chosen_g = fitting[-1] if fitting else 1

    g1_ctas = kv_tiles
    g1_waves = g1_ctas / max(sm_count, 1)
    rec_ctas = kv_tiles * chosen_g
    rec_waves = rec_ctas / max(sm_count, 1)
    rec_partial_mb = chosen_g * fp32_single_mb
    full_ctas = kv_tiles * q_per_kv
    full_partial_mb = q_per_kv * fp32_single_mb
    l2_ok = rec_partial_mb <= l2_capacity_mb
    # Final L2 reduction reads G partials and writes 1 FP32 dK/dV copy at ~7 TB/s L2 bandwidth.
    l2_reduce_us = (((chosen_g + 1) * fp32_single_bytes) / 7e12) * 1e6 if chosen_g > 1 else 0.0

    q_per_cta = q_per_kv // chosen_g
    if q_per_kv >= 16:
        note = (
            f"Q:KV={q_per_kv}:1 ({kv_bf16_mb:.2f} MB BF16 KV, {kv_nvlink_ag_us:.1f} us NVLink AG): "
            f"G=1 leaves SMs idle ({g1_waves:.2f} waves) and G={q_per_kv} spills L2 ({full_partial_mb:.1f} MB). "
            f"Use G={chosen_g} ({q_per_cta} Q-heads/CTA, {rec_ctas} CTAs = {rec_waves:.2f} waves, "
            f"{rec_partial_mb:.1f} MB FP32 partials inside {l2_capacity_mb:.0f} MB L2, ~{l2_reduce_us:.1f} us reduction)"
        )
    else:
        note = (
            f"Q:KV={q_per_kv}:1 ({kv_bf16_mb:.2f} MB BF16 KV): "
            f"G={chosen_g} yields {rec_ctas} CTAs ({rec_waves:.2f} waves) and {rec_partial_mb:.1f} MB FP32 partials"
        )

    return MqaBackwardAnalysis(
        q_per_kv_heads=q_per_kv,
        kv_bf16_mb=kv_bf16_mb,
        kv_nvlink_ag_us=kv_nvlink_ag_us,
        kv_tiles=kv_tiles,
        sm_count=sm_count,
        l2_capacity_mb=l2_capacity_mb,
        g1_ctas=g1_ctas,
        g1_waves=g1_waves,
        recommended_split_g=chosen_g,
        recommended_ctas=rec_ctas,
        recommended_waves=rec_waves,
        recommended_fp32_partial_mb=rec_partial_mb,
        full_split_ctas=full_ctas,
        full_split_fp32_partial_mb=full_partial_mb,
        l2_resident_ok=l2_ok,
        l2_reduce_us=l2_reduce_us,
        summary_note=note,
    )


def analyze_rack_topology(
    cluster: ClusterSpec,
    plan: ParallelismPlan,
    model: ModelSpec,
) -> RackTopologyAnalysis:
    """Check NVL72 rack alignment, static/dynamic expert balance, and cross-rack PP IB duty cycle."""
    gpus_per_rack = max(cluster.gpus_per_rack, 1)
    gpus_per_replica = max(plan.pp * plan.tp * plan.ep, 1)
    racks_per_replica = gpus_per_replica / gpus_per_rack
    fractional = abs(racks_per_replica - round(racks_per_replica)) > 1e-6
    ep_within_rack = (plan.tp * plan.ep) <= gpus_per_rack
    expert_gcd = math.gcd(model.experts_total, max(plan.ep, 1))
    ideal_e = model.experts_total / max(plan.ep, 1)
    max_e = math.ceil(ideal_e)
    imbalance = max_e / ideal_e if ideal_e > 0 else 1.0

    # Each stage spans tp * ep GPUs. Count PP stage boundaries that cross a rack boundary.
    gpus_per_stage = max(plan.tp * plan.ep, 1)
    cross_edges = 0
    for stage_idx in range(max(plan.pp - 1, 0)):
        rack_a = (stage_idx * gpus_per_stage) // gpus_per_rack
        rack_b = ((stage_idx + 1) * gpus_per_stage) // gpus_per_rack
        if rack_a != rack_b:
            cross_edges += 1

    # Dynamic routing straggler std scales as 1 / sqrt(experts_per_gpu).
    full_rack_ep = min(gpus_per_rack, max(model.experts_total, 1))
    skew_var_reduction = (
        math.sqrt(full_rack_ep / max(plan.ep, 1)) if plan.ep < full_rack_ep else 1.0
    )

    # Cross-rack PP outbound per GPU per microbatch (2x for DualPipeV simultaneous fwd + bwd).
    dir_factor = 2.0 if plan.schedule == "DualPipeV" else 1.0
    pp_outbound_bytes = (
        dir_factor
        * (model.sequence_length / max(plan.cp, 1))
        * max(plan.microbatch_sequences, 1)
        * (model.hidden_size / max(plan.tp, 1))
        * model.dtype_bytes
    )
    pp_outbound_mb = pp_outbound_bytes / 1e6
    pp_transfer_ms = _bytes_to_ms(pp_outbound_bytes, cluster.ib_usable_gbps_per_gpu)

    # Per-stage microbatch compute time from exact causal useful FLOPs.
    _, _, flops_per_tok = compute_causal_useful_flops_per_token(model)
    stage_tokens_per_mb = max(plan.ep, 1) * (model.sequence_length / max(plan.cp, 1)) * max(plan.microbatch_sequences, 1)
    stage_flops_per_mb = flops_per_tok * stage_tokens_per_mb / max(plan.pp, 1)
    stage_achieved_flops = gpus_per_stage * cluster.peak_bf16_tflops * 1e12 * plan.gemm_efficiency
    mb_compute_ms = (stage_flops_per_mb / max(stage_achieved_flops, 1.0)) * 1e3
    pp_duty_pct = (pp_transfer_ms / mb_compute_ms) * 100.0 if (cross_edges > 0 and mb_compute_ms > 0) else 0.0

    return RackTopologyAnalysis(
        gpus_per_rack=gpus_per_rack,
        gpus_per_replica=gpus_per_replica,
        racks_per_replica=racks_per_replica,
        fractional_rack_replica=fractional,
        ep_within_rack=ep_within_rack,
        expert_gcd=expert_gcd,
        static_expert_imbalance_ratio=imbalance,
        cross_rack_pp_edges_per_replica=cross_edges,
        experts_per_gpu=ideal_e,
        dynamic_skew_variance_reduction_vs_full_rack_ep=skew_var_reduction,
        pp_outbound_mb_per_mb=pp_outbound_mb,
        pp_ib_duty_cycle_pct=pp_duty_pct,
    )


def analyze_distributed_muon(
    model: ModelSpec,
    cluster: ClusterSpec,
    plan: ParallelismPlan,
    *,
    ns5_achieved_tflops: Optional[float] = None,
    stage_layers: Optional[Sequence[int]] = None,
) -> MuonOptimizerAnalysis:
    """Model whole-matrix ZeRO-1 Distributed Muon NS5 critical path, HBM savings, and hierarchical EP->DP sync."""
    d = model.hidden_size
    i_moe = model.effective_moe_intermediate
    i_dense = model.effective_dense_intermediate
    ns5_routed_one = compute_newton_schulz_5_flops(i_moe, d)
    # 3 SwiGLU 2D matrices per routed expert across moe_layers
    routed_total_flops = 3.0 * model.experts_total * model.moe_layers * ns5_routed_one
    # Dense 2D matrices: attention Q/K/V/O + dense FFN + shared experts
    q_dim = model.num_heads * model.head_dim_qk
    kv_dim = model.kv_heads * model.head_dim_qk
    v_dim = model.kv_heads * model.head_dim_v
    o_dim = model.num_heads * model.head_dim_v
    q_ns5 = compute_newton_schulz_5_flops(q_dim, d)
    k_ns5 = compute_newton_schulz_5_flops(kv_dim, d)
    v_ns5 = compute_newton_schulz_5_flops(v_dim, d)
    o_ns5 = compute_newton_schulz_5_flops(o_dim, d)
    attn_ns5 = q_ns5 + k_ns5 + v_ns5 + o_ns5

    dense_layers = max(model.layers - model.moe_layers, 0)
    dense_ffn_one = compute_newton_schulz_5_flops(i_dense, d) if dense_layers > 0 else 0.0
    shared_ns5 = 3.0 * model.shared_experts * model.moe_layers * compute_newton_schulz_5_flops(i_moe, d)
    dense_ffn_ns5 = 3.0 * dense_layers * dense_ffn_one
    dense_total_flops = model.layers * attn_ns5 + shared_ns5 + dense_ffn_ns5

    total_ns5_flops = routed_total_flops + dense_total_flops
    # Routed matrices are owned by PP * EP * DP GPUs and dense matrices by PP * (EP * DP) GPUs.
    world = max(plan.dp * plan.pp * plan.tp * plan.ep, 1)
    ns5_flops_per_gpu = total_ns5_flops / world
    # Default anchor: 975.5 BF16 TFLOP/s measured on B200 via labs/moe_cuda/muon_ns5_microbench.py.
    if ns5_achieved_tflops is not None:
        eff_tflops = ns5_achieved_tflops
    elif cluster.peak_bf16_tflops >= 2000.0:
        eff_tflops = 975.5
    else:
        eff_tflops = cluster.peak_bf16_tflops * (975.5 / 2250.0)
    ns5_time_ms = (ns5_flops_per_gpu / (eff_tflops * 1e12)) * 1e3 if eff_tflops > 0 else 0.0

    # Identify heaviest single whole matrix for FLOP-aware ZeRO-1 critical-path scheduling.
    candidates: List[Tuple[str, float]] = [
        (f"attn_q ({q_dim}x{d})", q_ns5),
        (f"attn_o ({o_dim}x{d})", o_ns5),
        (f"attn_k ({kv_dim}x{d})", k_ns5),
        (f"attn_v ({v_dim}x{d})", v_ns5),
    ]
    if dense_layers > 0:
        candidates.append((f"dense_ffn ({d}x{i_dense})", dense_ffn_one))
    if model.moe_layers > 0:
        candidates.append((f"routed_moe ({i_moe}x{d})", ns5_routed_one))
    candidates.sort(key=lambda item: item[1], reverse=True)
    bottleneck_name, max_single_flops = candidates[0]
    max_single_ms = (max_single_flops / (eff_tflops * 1e12)) * 1e3 if eff_tflops > 0 else 0.0
    ns5_critical_path_ms = max(ns5_time_ms, max_single_ms)
    # Naive co-placement on Stage 0 stacks a Dense-L0 matrix with an attention O matrix (~12.4 ms).
    coplaced_extra_ms = (o_ns5 / (eff_tflops * 1e12)) * 1e3 if (eff_tflops > 0 and dense_layers > 0) else 0.0
    ns5_naive_coplacement_ms = max(ns5_critical_path_ms, max_single_ms + coplaced_extra_ms)

    opt_bpp = 8 if plan.optimizer == "muon" else 12
    adamw_bpp = 12
    savings_pct = (1.0 - opt_bpp / adamw_bpp) * 100.0

    # Routed + stage-sharded FP32 Reduce-Scatter payload across DP (4 B/param on stage shard).
    stage_params = (model.params_billion * 1e9) / max(plan.pp * plan.tp * plan.ep, 1)
    rs_bytes = stage_params * 4.0 * ((plan.dp - 1) / max(plan.dp, 1)) if plan.dp > 1 else 0.0
    dp_rs_ndr400_ms = _bytes_to_ms(rs_bytes, 40.0)
    dp_rs_xdr800_ms = _bytes_to_ms(rs_bytes, 80.0)

    # Hierarchical EP -> DP -> EP vs flat IB sync for Stage 0 replicated non-routed params.
    s_layers = list(stage_layers) if stage_layers is not None else (
        list(plan.stage_layers) if plan.stage_layers is not None else _even_split(model.layers, max(plan.pp, 1))
    )
    s0_layers = s_layers[0] if s_layers else model.layers
    s0_dense = min(dense_layers, s0_layers)
    s0_moe = max(s0_layers - s0_dense, 0)
    embed_lm_factor = 2.0 if plan.schedule == "DualPipeV" else 1.0
    s0_attn_params = s0_layers * d * (
        model.num_heads * (model.head_dim_qk + model.head_dim_v)
        + model.kv_heads * (model.head_dim_qk + model.head_dim_v)
    )
    s0_shared_params = s0_moe * 3.0 * d * i_moe * model.shared_experts
    s0_dense_ffn_params = s0_dense * 3.0 * d * i_dense
    s0_embed_lm_params = embed_lm_factor * d * model.vocab_size
    s0_non_routed_params = (s0_embed_lm_params + s0_dense_ffn_params + s0_attn_params + s0_shared_params) / max(plan.tp, 1)

    dp_ring = (plan.dp - 1) / max(plan.dp, 1) if plan.dp > 1 else 0.0
    ep_ring = (plan.ep - 1) / max(plan.ep, 1) if plan.ep > 1 else 0.0
    # 6 B/param = 4 B FP32 RS + 2 B BF16 AG.
    flat_dp_bytes = s0_non_routed_params * 6.0 * dp_ring
    dense_flat_ndr_ms = _bytes_to_ms(flat_dp_bytes, 40.0)
    dense_flat_xdr_ms = _bytes_to_ms(flat_dp_bytes, 80.0)
    # Intra-rack EP NVLink RS + AG @ 720 GB/s usable, followed by 1/EP DP IB shard.
    ep_nvlink_bytes = s0_non_routed_params * 6.0 * ep_ring
    dense_ep_nvlink_ms = _bytes_to_ms(ep_nvlink_bytes, 720.0)
    ep_factor = float(max(plan.ep, 1))
    dense_hier_ndr_ms = dense_ep_nvlink_ms + dense_flat_ndr_ms / ep_factor
    dense_hier_xdr_ms = dense_ep_nvlink_ms + dense_flat_xdr_ms / ep_factor

    qk_note = (
        "MQA (kv_heads=1) shares one K/V head across all Q heads: apply per-head W_q QK-Clip under Muon to prevent attention logit spikes"
        if model.kv_heads == 1
        else f"{model.attention_type} (kv_heads={model.kv_heads}): monitor max attention logits and apply per-head QK-Clip if Muon update norms grow"
    )

    return MuonOptimizerAnalysis(
        optimizer=plan.optimizer,
        ns5_flops_per_routed_matrix=ns5_routed_one,
        ns5_total_model_flops=total_ns5_flops,
        ns5_flops_per_gpu=ns5_flops_per_gpu,
        ns5_time_ms_per_gpu=ns5_time_ms,
        optimizer_bytes_per_param=opt_bpp,
        adamw_bytes_per_param=adamw_bpp,
        optimizer_hbm_savings_pct=savings_pct,
        dp_rs_ndr400_ms=dp_rs_ndr400_ms,
        dp_rs_xdr800_ms=dp_rs_xdr800_ms,
        dp_rs_overlapped=plan.dp_overlap,
        qk_clip_note=qk_note,
        ns5_achieved_tflops_assumed=eff_tflops,
        ns5_bottleneck_matrix=bottleneck_name,
        ns5_max_single_matrix_flops=max_single_flops,
        ns5_max_single_matrix_ms=max_single_ms,
        ns5_critical_path_ms=ns5_critical_path_ms,
        ns5_naive_coplacement_ms=ns5_naive_coplacement_ms,
        stage0_non_routed_params_b=s0_non_routed_params / 1e9,
        dense_sync_flat_ib_ndr400_ms=dense_flat_ndr_ms,
        dense_sync_flat_ib_xdr800_ms=dense_flat_xdr_ms,
        dense_sync_ep_nvlink_ms=dense_ep_nvlink_ms,
        dense_sync_hierarchical_ndr400_ms=dense_hier_ndr_ms,
        dense_sync_hierarchical_xdr800_ms=dense_hier_xdr_ms,
        dense_sync_ib_reduction_factor=ep_factor,
    )


def analyze_per_stage_hbm_breakdown(
    model: ModelSpec,
    cluster: ClusterSpec,
    plan: ParallelismPlan,
    *,
    stage_layers: Sequence[int],
) -> StageHbmBreakdown:
    """Compute strict per-GPU HBM3e breakdown with DualPipeV V-lifetimes, deferred-W, and skew relief valves."""
    tp = max(plan.tp, 1)
    tp_ep = max(plan.tp * plan.ep, 1)
    d = float(model.hidden_size)
    i_moe = float(model.effective_moe_intermediate)
    i_dense = float(model.effective_dense_intermediate)
    dense_layers = max(model.layers - model.moe_layers, 0)

    # Compute exact worst-stage (Stage 0 under DualPipeV) weights/grads/optimizer state.
    s0_layers = stage_layers[0] if stage_layers else max(model.layers // max(plan.pp, 1), 1)
    s0_dense = min(dense_layers, s0_layers)
    s0_moe = max(s0_layers - s0_dense, 0)
    total_routed = 3.0 * d * i_moe * model.experts_total * model.moe_layers
    routed_per_moe_layer = total_routed / max(model.moe_layers, 1) if model.moe_layers > 0 else 0.0

    if plan.schedule == "DualPipeV":
        stage_routed_per_gpu = (s0_moe * routed_per_moe_layer) / tp_ep
        embed_lm_factor = 2.0
        s_attn = s0_layers * d * (
            model.num_heads * (model.head_dim_qk + model.head_dim_v)
            + model.kv_heads * (model.head_dim_qk + model.head_dim_v)
        )
        s_shared = s0_moe * 3.0 * d * i_moe * model.shared_experts
        s_dense_ffn = s0_dense * 3.0 * d * i_dense
        s_non_routed = (embed_lm_factor * d * model.vocab_size + s_dense_ffn + s_attn + s_shared) / tp
        params_per_gpu = stage_routed_per_gpu + s_non_routed
    else:
        max_stage_frac = max(stage_layers) / max(model.layers, 1)
        total_params = model.params_billion * 1e9
        routed_frac = min(0.96, max(0.0, total_routed / max(total_params, 1.0)))
        dense_frac = 1.0 - routed_frac
        params_per_gpu = (
            total_params * routed_frac * max_stage_frac / tp_ep
            + total_params * dense_frac * max_stage_frac / tp
        )

    bf16_weights_gb = _bytes_to_gb(params_per_gpu * 2.0)
    fp32_grad_gb = _bytes_to_gb(params_per_gpu * 4.0)
    opt_bpp = 8.0 if plan.optimizer == "muon" else 12.0
    # Under hierarchical ZeRO-1 (EP * DP ownership for non-routed, DP ownership for routed):
    zero1_opt_gb = _bytes_to_gb(params_per_gpu * opt_bpp / max(plan.dp, 1))

    # First-principles per-layer zero-GEMM-recompute activations per microbatch on 1 GPU.
    tokens_per_gpu_mb = (model.sequence_length / max(plan.cp, 1)) * max(plan.microbatch_sequences, 1)
    hidden_per_gpu = d / tp
    attn_norm_bytes = tokens_per_gpu_mb * (hidden_per_gpu * 2.0 * 6.0 + (model.num_heads * model.head_dim_v / tp) * 2.0)
    dense_layer_bytes = attn_norm_bytes + tokens_per_gpu_mb * (i_dense / tp) * 2.0 * 2.0
    x_disp_bytes = tokens_per_gpu_mb * model.router_topk * hidden_per_gpu * 2.0
    swiglu_act_bytes = tokens_per_gpu_mb * model.router_topk * (i_moe / tp) * 2.0 * 2.0
    shared_act_bytes = tokens_per_gpu_mb * model.shared_experts * (i_moe / tp) * 2.0 * 2.0
    moe_layer_bytes = attn_norm_bytes + shared_act_bytes + x_disp_bytes + swiglu_act_bytes

    if plan.schedule == "DualPipeV":
        # Strict V-shaped lifetimes on Stage 0:
        # Chunk 0 (first half of Stage 0 layers) lives 2*PP microbatches,
        # Chunk 2*PP-1 (second half + lm_head) lives 2 microbatches,
        # plus +1 deferred-W activation buffer across Stage 0 layers.
        chunk0_layers = math.ceil(s0_layers / 2)
        chunk_last_layers = max(s0_layers - chunk0_layers, 0)
        chunk0_dense = min(s0_dense, chunk0_layers)
        chunk0_moe = max(chunk0_layers - chunk0_dense, 0)
        chunk0_bytes_per_mb = chunk0_dense * dense_layer_bytes + chunk0_moe * moe_layer_bytes
        chunk_last_bytes_per_mb = chunk_last_layers * moe_layer_bytes + tokens_per_gpu_mb * hidden_per_gpu * 2.0
        deferred_w_bytes = chunk0_bytes_per_mb + chunk_last_bytes_per_mb
        act_no_recompute_bytes = (
            (2.0 * plan.pp) * chunk0_bytes_per_mb
            + 2.0 * chunk_last_bytes_per_mb
            + deferred_w_bytes
        )
        chunk0_gb = _bytes_to_gb(chunk0_bytes_per_mb)
        deferred_w_gb = _bytes_to_gb(deferred_w_bytes)
    else:
        max_layers_stage = max(stage_layers)
        in_flight = min(plan.pp, plan.microbatches)
        act_no_recompute_bytes = max_layers_stage * in_flight * moe_layer_bytes
        chunk0_gb = _bytes_to_gb(max_layers_stage * moe_layer_bytes)
        deferred_w_gb = 0.0

    # Selective recompute drops SwiGLU intermediates & attention softmax (~0.35x).
    act_selective_bytes = act_no_recompute_bytes * 0.35
    act_no_recompute_gb = _bytes_to_gb(act_no_recompute_bytes)
    act_selective_gb = _bytes_to_gb(act_selective_bytes)
    workspace_gb = 8.0

    usable_hbm_gb = max(cluster.hbm_gb - 6.0, 0.0) if cluster.hbm_gb >= 128.0 else cluster.hbm_gb * 0.95
    total_no = bf16_weights_gb + fp32_grad_gb + zero1_opt_gb + act_no_recompute_gb + workspace_gb
    total_sel = bf16_weights_gb + fp32_grad_gb + zero1_opt_gb + act_selective_gb + workspace_gb
    headroom_no = usable_hbm_gb - total_no

    # Zero-GEMM-recompute skew relief valves (>1.5x dynamic routing skew):
    # Valve 1: drop X_disp stash and re-dispatch over NVLink in backward (~44% MoE act savings).
    xdisp_savings_pct = (x_disp_bytes / max(moe_layer_bytes, 1.0)) * 100.0
    xdisp_redispatch_ms = _bytes_to_ms(x_disp_bytes, 720.0)
    # Valve 2: async Grace NVLink-C2C offload (~120 GB/GPU LPDDR5X @ 700 GB/s) for Chunk 0 MBs.
    grace_c2c_ms = _bytes_to_ms(chunk0_gb * BYTES_PER_GB, 700.0)
    valves = (
        f"NVLink X_disp re-dispatch in backward: saves ~{xdisp_savings_pct:.0f}% of MoE activations for ~{xdisp_redispatch_ms:.2f} ms/layer hidden in DualPipeV",
        f"Async Grace NVLink-C2C offload (~120 GB/GPU LPDDR5X @ 700 GB/s): ~{grace_c2c_ms:.1f} ms for Chunk 0's {chunk0_gb:.1f} GB/MB",
    )

    return StageHbmBreakdown(
        bf16_weights_gb=bf16_weights_gb,
        fp32_grad_accum_gb=fp32_grad_gb,
        zero1_optimizer_gb=zero1_opt_gb,
        activations_no_gemm_recompute_gb=act_no_recompute_gb,
        activations_selective_recompute_gb=act_selective_gb,
        workspace_gb=workspace_gb,
        total_no_gemm_recompute_gb=total_no,
        total_selective_recompute_gb=total_sel,
        hbm_capacity_gb=cluster.hbm_gb,
        usable_hbm_gb=usable_hbm_gb,
        deferred_w_activation_gb=deferred_w_gb,
        peak_headroom_no_recompute_gb=headroom_no,
        nvlink_xdisp_redispatch_savings_pct=xdisp_savings_pct,
        nvlink_xdisp_redispatch_ms=xdisp_redispatch_ms,
        grace_c2c_offload_chunk0_gb=chunk0_gb,
        grace_c2c_offload_chunk0_ms=grace_c2c_ms,
        skew_relief_valves=valves,
    )


def analyze_step_time_sensitivity(
    model: ModelSpec,
    cluster: ClusterSpec,
    plan: ParallelismPlan,
    *,
    efficiencies: Sequence[float] = (0.40, 0.50, 0.60, 0.70),
) -> List[Dict[str, float]]:
    """Estimate modeled step time and MFU across realistic BF16 GEMM efficiencies."""
    # Exact causal useful FLOPs per token: 6 * active_params + 3 * L * S * H * (d_qk + d_v).
    d = model.hidden_size
    i_moe = model.effective_moe_intermediate
    _, _, flops_per_token = compute_causal_useful_flops_per_token(model)

    # Effective tokens per global step: microbatches * S * mb_seq * DP.
    tokens_per_step = (
        model.sequence_length * plan.microbatch_sequences * plan.microbatches * plan.dp
    )
    total_flops = flops_per_token * tokens_per_step
    world = max(plan.dp * plan.pp * plan.tp * plan.ep, 1)
    peak_cluster_flops = world * cluster.peak_bf16_tflops * 1e12

    routed_m_exp = (
        plan.ep * (model.sequence_length / max(plan.cp, 1)) * model.router_topk / max(model.experts_total, 1)
    ) * max(plan.microbatch_sequences, 1)
    roof = compute_routed_moe_roofline(
        routed_m_exp,
        d,
        i_moe,
        peak_bf16_tflops=cluster.peak_bf16_tflops,
        hbm_bw_tbps=cluster.hbm_bw_tbps,
    )
    # One third of GEMM time is dW. Penalize dW by roofline fraction when below ridge.
    dw_penalty = (2.0 / 3.0) + (1.0 / 3.0) / max(roof.dw_effective_peak_fraction, 0.1)

    if plan.pp <= 1:
        bubble = 0.0
    elif plan.schedule == "DualPipeV":
        half_pp = max(plan.pp / 2.0 - 1.0, 0.0)
        bubble = half_pp / (plan.microbatches + half_pp) if (plan.microbatches + half_pp) > 0 else 0.0
    else:
        bubble = (plan.pp - 1.0) / (plan.microbatches + plan.pp - 1.0)

    muon = analyze_distributed_muon(model, cluster, plan)
    is_xdr = cluster.ib_usable_gbps_per_gpu >= 60.0
    routed_dp_ms = muon.dp_rs_xdr800_ms if is_xdr else muon.dp_rs_ndr400_ms
    dense_dp_ms = (
        (muon.dense_sync_hierarchical_xdr800_ms if is_xdr else muon.dense_sync_hierarchical_ndr400_ms)
        if plan.hierarchical_dense_sync
        else (muon.dense_sync_flat_ib_xdr800_ms if is_xdr else muon.dense_sync_flat_ib_ndr400_ms)
    )
    exposed_dp_ms = (0.0 if plan.dp_overlap else routed_dp_ms) + (
        dense_dp_ms * 0.15 if (plan.dp_overlap and plan.hierarchical_dense_sync) else dense_dp_ms
    )
    exposed_ep_frac = 0.08 if plan.schedule == "DualPipeV" else 0.22
    opt_ms = muon.ns5_critical_path_ms if plan.optimizer == "muon" else 3.0

    rows: List[Dict[str, float]] = []
    for eff in efficiencies:
        compute_s = (total_flops / max(peak_cluster_flops * eff, 1.0)) * dw_penalty
        step_s = compute_s * (1.0 + bubble + exposed_ep_frac) + (exposed_dp_ms + opt_ms) / 1e3
        mfu = total_flops / (peak_cluster_flops * step_s) if step_s > 0 else 0.0
        rows.append(
            {
                "gemm_efficiency": float(eff),
                "step_time_s": round(step_s, 3),
                "mfu": round(mfu, 4),
                "tokens_per_s": round(tokens_per_step / step_s, 1) if step_s > 0 else 0.0,
            }
        )
    return rows


@dataclass
class PlanReport:
    """Detailed analysis of a parallelism plan."""

    plan_name: str
    world_size: int
    world_size_matches: bool
    dp: int
    pp: int
    tp: int
    ep: int
    nodes_per_replica: float
    nodes_per_stage: float
    gpus_per_stage: float
    tp_ep_product: int
    stage_layers: List[int]
    dense_layers_per_stage: List[int]
    moe_layers_per_stage: List[int]
    bubble_fraction: float
    compute_ms: float
    dp_time_ms: float
    pipeline_time_ms: float
    ep_time_ms: float
    estimated_step_ms: float
    throughput_tokens_per_s: float
    params_gb: float
    optimizer_gb: float
    grad_gb: float
    activation_gb: float
    total_memory_gb: float
    memory_margin_gb: float
    ep_cross_node: bool
    tokens_per_gpu: float
    tokens_per_expert: float
    capacity_limit_tokens: float
    load_balance_ok: bool
    hotspots: List[str]
    affinity: List[str]
    notes: List[str]
    cp: int = 1
    schedule: str = "1F1B"
    optimizer: str = "adamw"
    roofline: Optional[RooflineAnalysis] = None
    rack_topology: Optional[RackTopologyAnalysis] = None
    muon_analysis: Optional[MuonOptimizerAnalysis] = None
    mqa_backward: Optional[MqaBackwardAnalysis] = None
    stage_hbm: Optional[StageHbmBreakdown] = None
    sensitivity: List[Dict[str, float]] = field(default_factory=list)

    @property
    def memory_per_device_gb(self) -> float:
        return self.total_memory_gb

    def as_dict(self) -> Dict[str, float]:
        return {
            "world_size": float(self.world_size),
            "bubble_fraction": self.bubble_fraction,
            "step_time_ms": self.estimated_step_ms,
            "throughput_tokens_s": self.throughput_tokens_per_s,
            "memory_margin_gb": self.memory_margin_gb,
            "tokens_per_expert": self.tokens_per_expert,
        }


class PlanEvaluator:
    """Compute derived metrics for a parallelism plan."""

    ACTIVATION_MULTIPLIER = 2.0
    MOE_ACTIVATION_MULTIPLIER = 1.5
    OPTIMIZER_MULTIPLIER = 2.5  # AdamW moments/shards
    COMPUTE_COEFF = 2.5e-4
    SAFETY_BUFFER_GB = 4.0

    def __init__(self, cluster: ClusterSpec, model: ModelSpec):
        self.cluster = cluster
        self.model = model

    def analyze(self, plan: ParallelismPlan) -> PlanReport:
        cluster = self.cluster
        model = self.model
        world_size = plan.dp * plan.pp * plan.tp * plan.ep
        world_size_matches = world_size == cluster.gpus_total

        stage_layers = plan.stage_layers or _even_split(model.layers, plan.pp)
        if len(stage_layers) != plan.pp:
            raise ValueError("stage_layers must have length equal to pipeline stages")
        if sum(stage_layers) != model.layers:
            raise ValueError("stage_layers must sum to total layers")

        total_dense_layers = max(model.layers - model.moe_layers, 0)
        even_moe = _even_split(model.moe_layers, plan.pp)
        if total_dense_layers <= stage_layers[0] and any(even_moe[i] > stage_layers[i] for i in range(plan.pp)):
            # Place leading dense layer(s) on Stage 0 and assign remaining stage layers to MoE.
            dense_layers_per_stage = [total_dense_layers] + [0] * max(plan.pp - 1, 0)
            moe_layers_per_stage = [max(stage_layers[i] - dense_layers_per_stage[i], 0) for i in range(plan.pp)]
        else:
            moe_layers_per_stage = even_moe
            dense_layers_per_stage = [
                max(stage_layers[i] - moe_layers_per_stage[i], 0)
                for i in range(plan.pp)
            ]

        nodes_per_replica = cluster.nodes / plan.dp
        nodes_per_stage = nodes_per_replica / plan.pp if plan.pp else 0
        gpus_per_stage = nodes_per_stage * cluster.gpus_per_node
        tp_ep_product = plan.tp * plan.ep

        per_gpu_sequences = plan.microbatch_sequences / max(plan.ep, 1)
        hidden_per_gpu = model.hidden_size / max(plan.tp, 1)
        dense_block_bytes = (
            hidden_per_gpu
            * model.sequence_length
            * per_gpu_sequences
            * model.dtype_bytes
            * self.ACTIVATION_MULTIPLIER
        )
        tokens_total = model.sequence_length * plan.microbatch_sequences
        moe_tokens_per_gpu = tokens_total * model.router_topk / max(plan.ep, 1)
        moe_block_bytes = (
            hidden_per_gpu
            * moe_tokens_per_gpu
            * model.dtype_bytes
            * self.MOE_ACTIVATION_MULTIPLIER
        )

        activation_per_stage = []
        for dense_layers, moe_layers in zip(dense_layers_per_stage, moe_layers_per_stage):
            dense_bytes = dense_layers * dense_block_bytes * plan.dense_checkpoint_fraction
            moe_bytes = moe_layers * moe_block_bytes * plan.moe_checkpoint_fraction
            activation_per_stage.append(_bytes_to_gb(dense_bytes + moe_bytes))
        activation_gb = max(activation_per_stage) + self.SAFETY_BUFFER_GB

        params_total_bytes = model.params_billion * 1e9 * model.dtype_bytes
        stage_layer_fractions = [layers / model.layers for layers in stage_layers]
        max_stage_fraction = max(stage_layer_fractions)
        params_stage_bytes = params_total_bytes * max_stage_fraction
        params_per_gpu_bytes = params_stage_bytes / max(tp_ep_product, 1)
        params_gb = _bytes_to_gb(params_per_gpu_bytes)
        optimizer_gb = params_gb * self.OPTIMIZER_MULTIPLIER
        grad_gb = params_gb

        total_memory_gb = params_gb + optimizer_gb + grad_gb + activation_gb
        memory_margin_gb = cluster.hbm_gb - total_memory_gb

        bubble_fraction = 0.0
        if plan.pp > 1:
            if plan.schedule == "DualPipeV":
                half_pp = max(plan.pp / 2.0 - 1.0, 0.0)
                bubble_fraction = half_pp / (plan.microbatches + half_pp) if (plan.microbatches + half_pp) > 0 else 0.0
            else:
                bubble_fraction = (plan.pp - 1) / (plan.microbatches + plan.pp - 1)

        compute_ms = (
            model.layers
            * model.sequence_length
            * plan.microbatch_sequences
            * plan.microbatches
            / max(tp_ep_product, 1)
        ) * self.COMPUTE_COEFF

        dp_bytes = params_total_bytes / plan.dp if plan.dp > 1 else 0.0
        dp_time_ms = _bytes_to_ms(dp_bytes, cluster.nic_bandwidth_GBps)
        if plan.dp_overlap and dp_time_ms > 0:
            # Bucketed backward FP32 Reduce-Scatter hides all but the tail bucket (~15%)
            dp_time_ms *= 0.15

        pipeline_bytes = (
            model.hidden_size
            * model.sequence_length
            * plan.microbatch_sequences
            * model.dtype_bytes
            * plan.microbatches
            * max(plan.pp - 1, 0)
        )
        pipeline_time_ms = _bytes_to_ms(pipeline_bytes, cluster.nic_bandwidth_GBps)

        ep_bytes = (
            moe_tokens_per_gpu
            * hidden_per_gpu
            * model.dtype_bytes
            * plan.microbatches
            * max(plan.ep - 1, 0)
        )
        ep_bandwidth = (
            cluster.nic_bandwidth_GBps if plan.cross_node_ep else cluster.nvlink_bandwidth_GBps
        )
        ep_time_ms = _bytes_to_ms(ep_bytes, ep_bandwidth)
        exposed_ep_time_ms = ep_time_ms * 0.25 if (plan.schedule == "DualPipeV" and ep_time_ms > 0) else ep_time_ms

        estimated_step_ms = compute_ms + dp_time_ms + pipeline_time_ms + exposed_ep_time_ms
        global_batch_tokens = (
            model.sequence_length * plan.microbatch_sequences * plan.microbatches * plan.dp
        )
        throughput_tokens_per_s = 0.0
        if estimated_step_ms > 0:
            throughput_tokens_per_s = global_batch_tokens / (estimated_step_ms / 1e3)

        tokens_per_gpu = tokens_total / max(plan.ep, 1)
        tokens_per_expert = (
            tokens_per_gpu * model.router_topk / max(plan.experts_per_gpu, 1)
        )
        capacity_limit_tokens = (
            tokens_per_gpu
            / max(plan.experts_per_gpu, 1)
            * (plan.capacity_factor + model.router_topk - 1.0)
        )
        load_balance_ok = tokens_per_expert <= capacity_limit_tokens + 1e-6

        hotspots: List[str] = []
        affinity: List[str] = []

        if not world_size_matches:
            hotspots.append(
                f"World size {world_size} does not match available GPUs {cluster.gpus_total}"
            )
        if nodes_per_stage < 1:
            hotspots.append("Pipeline stage has <1 node; configuration invalid")
        if abs(gpus_per_stage - tp_ep_product) > 1e-3:
            hotspots.append(
                f"Stage GPU count {gpus_per_stage:.1f} does not match TP×EP grid {tp_ep_product}"
            )
        if bubble_fraction > 0.2:
            hotspots.append(
                f"Pipeline bubble {bubble_fraction:.2f} wastes >20% of a pass"
            )
        if memory_margin_gb < 0:
            hotspots.append(
                f"Memory overcommitted by {abs(memory_margin_gb):.1f} GB (activation tuning needed)"
            )
        network_label = f"{cluster.interconnect} ({cluster.nics_per_node} x {cluster.nic_bandwidth_gbps:g} Gb/s per node)"
        if plan.cross_node_ep and plan.ep > 1:
            hotspots.append(f"Expert groups span nodes, requiring all-to-all traffic over {network_label}")
        if not load_balance_ok:
            hotspots.append(
                f"Expert load ratio {tokens_per_expert / max(capacity_limit_tokens, 1e-6):.2f} exceeds capacity"
            )
        if dp_time_ms > compute_ms * 0.6:
            hotspots.append("DP gradient all-reduce dominates step time")
        if pipeline_time_ms > compute_ms * 0.4:
            hotspots.append(f"Estimated pipeline transfer time is high on {network_label}")

        affinity.append(
            f"Nodes per replica: {nodes_per_replica:.1f}, nodes per stage: {nodes_per_stage:.1f}"
        )
        affinity.append(
            f"Per-stage TP×EP grid: {plan.tp}×{plan.ep} -> {tp_ep_product} GPUs (available {gpus_per_stage:.1f})"
        )
        affinity.append(
            "EP communication: "
            + ("none (EP=1)" if plan.ep == 1 else (
                f"cross-node over {network_label}" if plan.cross_node_ep
                else f"within-node NVLink ({cluster.nvlink_bandwidth_tbps:g} TB/s configured)"
            ))
        )

        routed_m_exp = (
            max(plan.ep, 1)
            * (model.sequence_length / max(plan.cp, 1))
            * model.router_topk
            / max(model.experts_total, 1)
        ) * max(plan.microbatch_sequences, 1)
        roofline = compute_routed_moe_roofline(
            routed_m_exp,
            model.hidden_size,
            model.effective_moe_intermediate,
            peak_bf16_tflops=cluster.peak_bf16_tflops,
            hbm_bw_tbps=cluster.hbm_bw_tbps,
        )
        rack_topology = analyze_rack_topology(cluster, plan, model)
        muon_analysis = analyze_distributed_muon(model, cluster, plan, stage_layers=stage_layers)
        mqa_backward = analyze_mqa_backward_split_head(model)
        stage_hbm = analyze_per_stage_hbm_breakdown(model, cluster, plan, stage_layers=stage_layers)
        sensitivity = analyze_step_time_sensitivity(model, cluster, plan)

        if plan.cp > 1 and not roofline.dw_compute_bound:
            hotspots.append(
                f"Folded CP={plan.cp} cuts routed M_exp to {roofline.routed_m_exp:.0f}, dropping FP32 beta=1 dW to "
                f"{roofline.dw_fp32_beta1_flops_per_byte:.1f} FLOP/B (HBM-bound below {roofline.ridge_point_flops_per_byte:.1f} FLOP/B ridge)"
            )
        if rack_topology.fractional_rack_replica and cluster.gpus_per_rack >= 72:
            hotspots.append(
                f"Replica spans {rack_topology.racks_per_replica:.2f} racks (fractional NVL{cluster.gpus_per_rack} domain, "
                f"{rack_topology.cross_rack_pp_edges_per_replica} cross-rack PP edges)"
            )
        if rack_topology.static_expert_imbalance_ratio > 1.0 + 1e-6:
            hotspots.append(
                f"Static expert imbalance {rack_topology.static_expert_imbalance_ratio:.2f}x "
                f"(gcd({model.experts_total}, {plan.ep}) = {rack_topology.expert_gcd})"
            )
        if not plan.hierarchical_dense_sync and plan.ep > 1 and plan.dp > 1 and muon_analysis.stage0_non_routed_params_b >= 1.0:
            hotspots.append(
                f"Flat IB dense sync on Stage 0 ({muon_analysis.stage0_non_routed_params_b:.2f}B non-routed params) burns "
                f"{muon_analysis.dense_sync_flat_ib_ndr400_ms:.0f} ms NDR400 / {muon_analysis.dense_sync_flat_ib_xdr800_ms:.0f} ms XDR800 "
                f"vs hierarchical EP->DP ({muon_analysis.dense_sync_hierarchical_ndr400_ms:.1f} / {muon_analysis.dense_sync_hierarchical_xdr800_ms:.1f} ms)"
            )
        if plan.optimizer == "muon" and muon_analysis.ns5_max_single_matrix_ms > muon_analysis.ns5_time_ms_per_gpu:
            notes_extra = (
                f"FLOP-aware ZeRO-1 Muon ownership required: {muon_analysis.ns5_bottleneck_matrix} takes "
                f"{muon_analysis.ns5_max_single_matrix_ms:.1f} ms alone vs {muon_analysis.ns5_time_ms_per_gpu:.1f} ms avg "
                f"(dedicate 3 Stage-0 ranks exclusively to Dense-L0 to avoid {muon_analysis.ns5_naive_coplacement_ms:.1f} ms spike)"
            )
        else:
            notes_extra = None

        notes = list(plan.notes)
        if notes_extra is not None:
            notes.append(notes_extra)
        if mqa_backward.q_per_kv_heads >= 16 and (plan.cp > 1 or plan.schedule == "DualPipeV"):
            notes.append(mqa_backward.summary_note)
        if memory_margin_gb < 8:
            notes.append("Tight HBM headroom, consider more checkpointing or smaller micro-batch")
        if bubble_fraction < 0.1 and plan.microbatches >= plan.pp * 2:
            notes.append("Pipeline filled with >=2x stages worth of micro-batches")

        return PlanReport(
            plan_name=plan.name,
            world_size=world_size,
            world_size_matches=world_size_matches,
            dp=plan.dp,
            pp=plan.pp,
            tp=plan.tp,
            ep=plan.ep,
            nodes_per_replica=nodes_per_replica,
            nodes_per_stage=nodes_per_stage,
            gpus_per_stage=gpus_per_stage,
            tp_ep_product=tp_ep_product,
            stage_layers=stage_layers,
            dense_layers_per_stage=dense_layers_per_stage,
            moe_layers_per_stage=moe_layers_per_stage,
            bubble_fraction=bubble_fraction,
            compute_ms=compute_ms,
            dp_time_ms=dp_time_ms,
            pipeline_time_ms=pipeline_time_ms,
            ep_time_ms=ep_time_ms,
            estimated_step_ms=estimated_step_ms,
            throughput_tokens_per_s=throughput_tokens_per_s,
            params_gb=params_gb,
            optimizer_gb=optimizer_gb,
            grad_gb=grad_gb,
            activation_gb=activation_gb,
            total_memory_gb=total_memory_gb,
            memory_margin_gb=memory_margin_gb,
            ep_cross_node=plan.cross_node_ep and plan.ep > 1,
            tokens_per_gpu=tokens_per_gpu,
            tokens_per_expert=tokens_per_expert,
            capacity_limit_tokens=capacity_limit_tokens,
            load_balance_ok=load_balance_ok,
            hotspots=hotspots,
            affinity=affinity,
            notes=notes,
            cp=plan.cp,
            schedule=plan.schedule,
            optimizer=plan.optimizer,
            roofline=roofline,
            rack_topology=rack_topology,
            muon_analysis=muon_analysis,
            mqa_backward=mqa_backward,
            stage_hbm=stage_hbm,
            sensitivity=sensitivity,
        )


def format_report(report: PlanReport) -> str:
    """Return a human-readable string for the analysis."""

    lines = [
        f"Plan: {report.plan_name}",
        f"  Parallelism (DP×PP×TP×EP): {report.dp}×{report.pp}×{report.tp}×{report.ep}"
        f" = {report.world_size} GPUs ({'OK' if report.world_size_matches else 'MISMATCH'})",
        f"  Nodes/stage: {report.nodes_per_stage:.1f} | GPUs/stage: {report.gpus_per_stage:.1f}",
        f"  Stage layers: {report.stage_layers} (dense {report.dense_layers_per_stage}, MoE {report.moe_layers_per_stage})",
        f"  Pipeline bubble: {report.bubble_fraction:.2f}",
        f"  Step time breakdown (ms) -> compute {report.compute_ms:.1f}, DP {report.dp_time_ms:.1f},"
        f" pipeline {report.pipeline_time_ms:.1f}, EP {report.ep_time_ms:.1f}, total {report.estimated_step_ms:.1f}",
        f"  Throughput: {report.throughput_tokens_per_s:,.0f} tokens/s",
        f"  Memory (GB) -> params {report.params_gb:.1f}, optimizer {report.optimizer_gb:.1f},"
        f" grads {report.grad_gb:.1f}, activations {report.activation_gb:.1f}; margin {report.memory_margin_gb:.1f}",
        f"  Tokens/gpu {report.tokens_per_gpu:,.0f}, per-expert {report.tokens_per_expert:,.0f} (capacity {report.capacity_limit_tokens:,.0f})",
    ]
    if report.roofline is not None and (report.cp > 1 or report.schedule == "DualPipeV" or report.optimizer == "muon"):
        rf = report.roofline
        lines.append(
            f"  Schedule/Opt: {report.schedule}, {report.optimizer}, folded CP={report.cp} -> "
            f"routed M_exp={rf.routed_m_exp:.0f}, fwd/dX={rf.fwd_dx_flops_per_byte:.1f} FLOP/B, "
            f"FP32 beta=1 dW={rf.dw_fp32_beta1_flops_per_byte:.1f} FLOP/B "
            f"({'compute-bound' if rf.dw_compute_bound else 'HBM-bound'} vs {rf.ridge_point_flops_per_byte:.1f} ridge)"
        )
    if report.rack_topology is not None and (report.cp > 1 or report.schedule == "DualPipeV" or report.optimizer == "muon"):
        rt = report.rack_topology
        lines.append(
            f"  Rack domain (NVL{rt.gpus_per_rack}): {rt.racks_per_replica:.2f} racks/replica, "
            f"{rt.cross_rack_pp_edges_per_replica} cross-rack PP edges ({rt.pp_ib_duty_cycle_pct:.2f}% IB duty, {rt.pp_outbound_mb_per_mb:.1f} MB/MB), "
            f"static expert imbalance={rt.static_expert_imbalance_ratio:.2f}x (gcd={rt.expert_gcd}), "
            f"dynamic skew variance={rt.dynamic_skew_variance_reduction_vs_full_rack_ep:.2f}x vs full-rack EP"
        )
    if report.muon_analysis is not None and report.optimizer == "muon":
        ma = report.muon_analysis
        lines.append(
            f"  Distributed Muon (ZeRO-1, {ma.ns5_achieved_tflops_assumed:.1f} TF/s anchor): "
            f"NS5 avg={ma.ns5_time_ms_per_gpu:.1f} ms, critical={ma.ns5_critical_path_ms:.1f} ms ({ma.ns5_bottleneck_matrix}), "
            f"{ma.optimizer_bytes_per_param} B/param ({ma.optimizer_hbm_savings_pct:.0f}% vs AdamW)"
        )
        lines.append(
            f"  Stage-0 Non-Routed Sync ({ma.stage0_non_routed_params_b:.2f}B): "
            f"flat IB {ma.dense_sync_flat_ib_ndr400_ms:.0f}/{ma.dense_sync_flat_ib_xdr800_ms:.0f} ms (NDR/XDR) vs "
            f"hierarchical EP->DP {ma.dense_sync_hierarchical_ndr400_ms:.1f}/{ma.dense_sync_hierarchical_xdr800_ms:.1f} ms "
            f"({ma.dense_sync_ib_reduction_factor:.0f}x less IB)"
        )
    if report.stage_hbm is not None and (report.cp > 1 or report.schedule == "DualPipeV" or report.optimizer == "muon"):
        hb = report.stage_hbm
        lines.append(
            f"  Strict Stage-0 HBM3e: peak {hb.total_no_gemm_recompute_gb:.1f} / {hb.usable_hbm_gb:.0f} GB usable "
            f"(deferred-W={hb.deferred_w_activation_gb:.1f} GB, headroom={hb.peak_headroom_no_recompute_gb:.1f} GB, "
            f"selective recompute={hb.total_selective_recompute_gb:.1f} GB)"
        )
    if report.mqa_backward is not None and report.mqa_backward.q_per_kv_heads >= 16 and (report.cp > 1 or report.schedule == "DualPipeV"):
        mq = report.mqa_backward
        lines.append(
            f"  MQA/GQA Backward Split-Head: {mq.q_per_kv_heads}:1 -> G={mq.recommended_split_g} "
            f"({mq.recommended_ctas} CTAs = {mq.recommended_waves:.2f} waves, "
            f"{mq.recommended_fp32_partial_mb:.1f} MB FP32 partials inside {mq.l2_capacity_mb:.0f} MB L2, ~{mq.l2_reduce_us:.1f} us reduce)"
        )

    if report.hotspots:
        lines.append("  Hotspots:")
        for item in report.hotspots:
            lines.append(f"    - {item}")
    if report.affinity:
        lines.append("  Affinity:")
        for item in report.affinity:
            lines.append(f"    - {item}")
    if report.notes:
        lines.append("  Notes:")
        for item in report.notes:
            lines.append(f"    - {item}")
    return "\n".join(lines)
