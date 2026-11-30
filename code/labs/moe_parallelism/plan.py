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
    """Multi-rack NVL72 domain, divisibility, and cross-rack PP diagnostics."""

    gpus_per_rack: int
    gpus_per_replica: int
    racks_per_replica: float
    fractional_rack_replica: bool
    ep_within_rack: bool
    expert_gcd: int
    static_expert_imbalance_ratio: float
    cross_rack_pp_edges_per_replica: int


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


def analyze_rack_topology(
    cluster: ClusterSpec,
    plan: ParallelismPlan,
    model: ModelSpec,
) -> RackTopologyAnalysis:
    """Check NVL72 rack alignment, static expert divisibility, and cross-rack PP edges."""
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

    return RackTopologyAnalysis(
        gpus_per_rack=gpus_per_rack,
        gpus_per_replica=gpus_per_replica,
        racks_per_replica=racks_per_replica,
        fractional_rack_replica=fractional,
        ep_within_rack=ep_within_rack,
        expert_gcd=expert_gcd,
        static_expert_imbalance_ratio=imbalance,
        cross_rack_pp_edges_per_replica=cross_edges,
    )


def analyze_distributed_muon(
    model: ModelSpec,
    cluster: ClusterSpec,
    plan: ParallelismPlan,
    *,
    ns5_achieved_tflops: Optional[float] = None,
) -> MuonOptimizerAnalysis:
    """Model whole-matrix ZeRO-1 Distributed Muon NS5 FLOPs, HBM savings, and IB Reduce-Scatter."""
    d = model.hidden_size
    i_moe = model.effective_moe_intermediate
    ns5_routed_one = compute_newton_schulz_5_flops(i_moe, d)
    # 3 SwiGLU 2D matrices per routed expert across moe_layers
    routed_total_flops = 3.0 * model.experts_total * model.moe_layers * ns5_routed_one
    # Dense 2D matrices: attention Q/K/V/O + dense FFN + shared experts
    q_dim = model.num_heads * model.head_dim_qk
    kv_dim = model.kv_heads * model.head_dim_qk
    v_dim = model.kv_heads * model.head_dim_v
    o_dim = model.num_heads * model.head_dim_v
    attn_ns5 = (
        compute_newton_schulz_5_flops(q_dim, d)
        + compute_newton_schulz_5_flops(kv_dim, d)
        + compute_newton_schulz_5_flops(v_dim, d)
        + compute_newton_schulz_5_flops(o_dim, d)
    )
    dense_layers = max(model.layers - model.moe_layers, 0)
    shared_ns5 = 3.0 * model.shared_experts * model.moe_layers * compute_newton_schulz_5_flops(i_moe, d)
    dense_ffn_ns5 = 3.0 * dense_layers * compute_newton_schulz_5_flops(d * model.ffn_expansion, d)
    dense_total_flops = model.layers * attn_ns5 + shared_ns5 + dense_ffn_ns5

    total_ns5_flops = routed_total_flops + dense_total_flops
    # Routed matrices are owned by PP * EP * DP GPUs and dense matrices by PP * (EP * DP) GPUs.
    world = max(plan.dp * plan.pp * plan.tp * plan.ep, 1)
    ns5_flops_per_gpu = total_ns5_flops / world
    eff_tflops = ns5_achieved_tflops or (cluster.peak_bf16_tflops * 0.55)
    ns5_time_ms = (ns5_flops_per_gpu / (eff_tflops * 1e12)) * 1e3 if eff_tflops > 0 else 0.0

    opt_bpp = 8 if plan.optimizer == "muon" else 12
    adamw_bpp = 12
    savings_pct = (1.0 - opt_bpp / adamw_bpp) * 100.0

    # FP32 Reduce-Scatter payload per GPU per step across DP (4 B/param on stage shard)
    stage_params = (model.params_billion * 1e9) / max(plan.pp * plan.tp * plan.ep, 1)
    rs_bytes = stage_params * 4.0 * ((plan.dp - 1) / max(plan.dp, 1)) if plan.dp > 1 else 0.0
    dp_rs_ndr400_ms = _bytes_to_ms(rs_bytes, 40.0)
    dp_rs_xdr800_ms = _bytes_to_ms(rs_bytes, 80.0)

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
    )


def analyze_per_stage_hbm_breakdown(
    model: ModelSpec,
    cluster: ClusterSpec,
    plan: ParallelismPlan,
    *,
    stage_layers: Sequence[int],
) -> StageHbmBreakdown:
    """Compute realistic per-GPU HBM3e breakdown with ZeRO-1 sharding and activation recompute options."""
    max_stage_frac = max(stage_layers) / max(model.layers, 1)
    tp_ep = max(plan.tp * plan.ep, 1)
    # Routed weights shard across PP*TP*EP while dense/shared/lm_head (~4% of 1T) shard across PP*TP.
    total_params = model.params_billion * 1e9
    routed_params = (
        3.0 * model.hidden_size * model.effective_moe_intermediate * model.experts_total * model.moe_layers
    )
    routed_frac = min(0.96, max(0.0, routed_params / max(total_params, 1.0)))
    dense_frac = 1.0 - routed_frac

    stage_routed_per_gpu = total_params * routed_frac * max_stage_frac / tp_ep
    stage_dense_per_gpu = total_params * dense_frac * max_stage_frac / max(plan.tp, 1)
    params_per_gpu = stage_routed_per_gpu + stage_dense_per_gpu

    bf16_weights_gb = _bytes_to_gb(params_per_gpu * 2.0)
    fp32_grad_gb = _bytes_to_gb(params_per_gpu * 4.0)
    opt_bpp = 8.0 if plan.optimizer == "muon" else 12.0
    zero1_opt_gb = _bytes_to_gb(params_per_gpu * opt_bpp / max(plan.dp, 1))

    # Activations per microbatch in flight: S/CP tokens per GPU, hidden_size/TP
    tokens_per_gpu_mb = (model.sequence_length / max(plan.cp, 1)) * max(plan.microbatch_sequences, 1)
    in_flight = plan.pp if plan.schedule == "DualPipeV" else min(plan.pp, plan.microbatches)
    max_layers_stage = max(stage_layers)
    # No GEMM recompute stashes attention + SwiGLU inputs (~18 bytes/token/hidden/layer)
    act_no_recompute_bytes = (
        max_layers_stage * in_flight * tokens_per_gpu_mb * (model.hidden_size / max(plan.tp, 1)) * 10.0
    )
    # Selective recompute drops SwiGLU intermediates & attention softmax (~0.35x)
    act_selective_bytes = act_no_recompute_bytes * 0.35
    act_no_recompute_gb = _bytes_to_gb(act_no_recompute_bytes)
    act_selective_gb = _bytes_to_gb(act_selective_bytes)
    workspace_gb = 8.0

    total_no = bf16_weights_gb + fp32_grad_gb + zero1_opt_gb + act_no_recompute_gb + workspace_gb
    total_sel = bf16_weights_gb + fp32_grad_gb + zero1_opt_gb + act_selective_gb + workspace_gb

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
    )


def analyze_step_time_sensitivity(
    model: ModelSpec,
    cluster: ClusterSpec,
    plan: ParallelismPlan,
    *,
    efficiencies: Sequence[float] = (0.40, 0.50, 0.60, 0.70),
) -> List[Dict[str, float]]:
    """Estimate modeled step time and MFU across realistic BF16 GEMM efficiencies."""
    # Active FLOPs per token (forward + backward = 6 * active_params + 12 * L * S * H * d_qk)
    d = model.hidden_size
    i_moe = model.effective_moe_intermediate
    active_moe_params = 3.0 * d * i_moe * (model.router_topk + model.shared_experts) * model.moe_layers
    dense_layers = max(model.layers - model.moe_layers, 0)
    dense_ffn_params = 3.0 * d * (d * model.ffn_expansion) * dense_layers
    attn_params = model.layers * d * (
        model.num_heads * (model.head_dim_qk + model.head_dim_v)
        + model.kv_heads * (model.head_dim_qk + model.head_dim_v)
    )
    lm_head_params = d * model.vocab_size
    active_params = active_moe_params + dense_ffn_params + attn_params + lm_head_params
    flops_per_token = 6.0 * active_params + 12.0 * model.layers * model.sequence_length * model.num_heads * model.head_dim_qk

    # Effective tokens per global step: microbatches * (S/CP * EP) * DP when CP folded in EP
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
    exposed_dp_ms = 0.0 if plan.dp_overlap else (
        muon.dp_rs_xdr800_ms if cluster.ib_usable_gbps_per_gpu >= 60.0 else muon.dp_rs_ndr400_ms
    )
    exposed_ep_frac = 0.08 if plan.schedule == "DualPipeV" else 0.22
    opt_ms = muon.ns5_time_ms_per_gpu if plan.optimizer == "muon" else 3.0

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

        moe_layers_per_stage = _even_split(model.moe_layers, plan.pp)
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
        muon_analysis = analyze_distributed_muon(model, cluster, plan)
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

        notes = list(plan.notes)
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
            f"{rt.cross_rack_pp_edges_per_replica} cross-rack PP edges, "
            f"static expert imbalance={rt.static_expert_imbalance_ratio:.2f}x (gcd={rt.expert_gcd})"
        )
    if report.muon_analysis is not None and report.optimizer == "muon":
        ma = report.muon_analysis
        lines.append(
            f"  Distributed Muon (ZeRO-1): NS5={ma.ns5_time_ms_per_gpu:.2f} ms/GPU, "
            f"{ma.optimizer_bytes_per_param} B/param ({ma.optimizer_hbm_savings_pct:.0f}% vs AdamW), "
            f"FP32 RS NDR400={ma.dp_rs_ndr400_ms:.1f} ms / XDR800={ma.dp_rs_xdr800_ms:.1f} ms"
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
