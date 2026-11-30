"""Hybrid Gated DeltaNet V-major state layout, norm parity, and fused router/shared-gate demo.

Demonstrates the four Blackwell fusion and correctness patterns discovered on
hybrid linear-attention + MoE architectures (such as Qwen3.5 / Qwen3.6):

1. Store Gated DeltaNet recurrent state `S` in V-major `[B, H_v, V, K]` layout
   (contiguous along `K = 128`) so each warp streams rows with 100% coalesced
   `float4` loads and stores (`32 lanes x 4 floats = 128`).
2. Map `Grid = (B, H_k)` with each CTA owning both paired value heads
   (`2 * kh` and `2 * kh + 1`) when `H_v = 2 * H_k`. This eliminates write
   races on shared `Q`/`K` `conv_state` updates in a single fused kernel.
3. Distinguish zero-centered `GemmaRMSNorm (1.0 + weight)` (used on layer and
   Q/K norms) from standard `RMSNormGated (weight)` (used on `linear_attn.norm`).
4. Pre-pack `[Router(E), SharedExpertGate(1)]` once at weight load time into a
   single `[E + 1, H]` weight matrix so runtime executes one GEMM instead of
   two launches.
"""

from __future__ import annotations

import torch
import torch.nn.functional as functional


def gemma_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Zero-centered GemmaRMSNorm: `x * rsqrt(mean(x^2) + eps) * (1.0 + weight)`."""
    x_fp32 = x.to(torch.float32)
    inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x_fp32 * inv_rms * (1.0 + weight.to(torch.float32))).to(x.dtype)


def standard_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Standard RMSNorm: `x * rsqrt(mean(x^2) + eps) * weight`."""
    x_fp32 = x.to(torch.float32)
    inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x_fp32 * inv_rms * weight.to(torch.float32)).to(x.dtype)


def standard_rmsnorm_gated(
    x: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """Standard gated RMSNorm used by `linear_attn.norm`: multiplies by `weight` (not `1 + weight`)."""
    normed = standard_rmsnorm(x, weight, eps=eps).to(torch.float32)
    return (normed * functional.silu(z.to(torch.float32))).to(x.dtype)


def deltanet_step_k_major(
    state_kv: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decay: torch.Tensor,
    beta: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference DeltaNet recurrence in K-major `[B, H_v, K, V]` layout."""
    decayed = state_kv * decay.unsqueeze(-1).unsqueeze(-1)
    v_hat = torch.einsum("bhkv,bhk->bhv", decayed, k)
    delta = (v - v_hat) * beta.unsqueeze(-1)
    new_state = decayed + torch.einsum("bhk,bhv->bhkv", k, delta)
    out = torch.einsum("bhkv,bhk->bhv", new_state, q)
    return out, new_state


def deltanet_step_v_major_paired_heads(
    state_vk: torch.Tensor,
    q_hk: torch.Tensor,
    k_hk: torch.Tensor,
    v_hv: torch.Tensor,
    decay_hv: torch.Tensor,
    beta_hv: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Coalesced V-major `[B, H_v, V, K]` recurrence with paired-V-head ownership.

    Each key head `kh in [0, H_k)` owns paired value heads `(2 * kh, 2 * kh + 1)`
    when `H_v = 2 * H_k`. Keeping `K` as the innermost stride-1 dimension lets
    each 32-lane warp stream `K = 128` floats with coalesced `float4` instructions.
    """
    b, h_v, v_dim, k_dim = state_vk.shape
    h_k = q_hk.shape[1]
    if h_v != 2 * h_k:
        raise ValueError(f"Expected H_v == 2 * H_k, got H_v={h_v}, H_k={h_k}")
    if state_vk.stride(-1) != 1:
        raise ValueError("V-major state must be contiguous along K (stride(-1) == 1)")

    q_hv = q_hk.repeat_interleave(2, dim=1)
    k_hv = k_hk.repeat_interleave(2, dim=1)

    decayed = state_vk * decay_hv.unsqueeze(-1).unsqueeze(-1)
    v_hat = (decayed * k_hv.unsqueeze(-2)).sum(dim=-1)
    delta = (v_hv - v_hat) * beta_hv.unsqueeze(-1)
    new_state = decayed + delta.unsqueeze(-1) * k_hv.unsqueeze(-2)
    out = (new_state * q_hv.unsqueeze(-2)).sum(dim=-1)
    assert out.shape == (b, h_v, v_dim) and new_state.shape == (b, h_v, v_dim, k_dim)
    return out, new_state


def pack_router_and_shared_gate_weight(
    router_weight: torch.Tensor, shared_gate_weight: torch.Tensor
) -> torch.Tensor:
    """Concatenate `[Router(E), SharedExpertGate(1)]` once at model load time."""
    if shared_gate_weight.ndim != 2 or shared_gate_weight.shape[0] != 1:
        raise ValueError("shared_gate_weight must have shape [1, hidden_dim]")
    if router_weight.ndim != 2 or router_weight.shape[1] != shared_gate_weight.shape[1]:
        raise ValueError("router_weight and shared_gate_weight must share hidden_dim")
    return torch.cat([router_weight, shared_gate_weight], dim=0).contiguous()


def fused_router_and_shared_gate(
    hidden: torch.Tensor,
    packed_weight: torch.Tensor,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute one `[B, H] @ [H, E + 1]` GEMM using the load-time packed weight."""
    fused_logits = hidden @ packed_weight.T
    return fused_logits[..., :num_experts], fused_logits[..., num_experts:]


def main() -> None:
    gen = torch.Generator().manual_seed(17)
    b, h_k, h_v, v_dim, k_dim = 4, 8, 16, 64, 128

    state_vk = torch.randn(b, h_v, v_dim, k_dim, generator=gen, dtype=torch.float32)
    state_kv = state_vk.transpose(-1, -2).contiguous()

    q_hk = functional.normalize(torch.randn(b, h_k, k_dim, generator=gen), dim=-1)
    k_hk = functional.normalize(torch.randn(b, h_k, k_dim, generator=gen), dim=-1)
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

    out_diff = float((out_k - out_v).abs().max().item())
    state_diff = float((new_state_kv - new_state_vk.transpose(-1, -2)).abs().max().item())
    print(f"V-major vs K-major DeltaNet parity: max_out_diff={out_diff:.2e}, max_state_diff={state_diff:.2e}")
    print(f"V-major K-stride={new_state_vk.stride(-1)} (coalesced float4 along K={k_dim})")

    # Demonstrate both symmetric norm bugs cleanly without conflating SiLU gating
    x = torch.randn(b, 64, generator=gen)
    z = torch.randn(b, 64, generator=gen)
    w_zero_centered = torch.randn(64, generator=gen) * 0.05  # layer norm weights ~ 0
    w_unit_centered = torch.ones(64) + w_zero_centered  # linear_attn.norm weights ~ 1
    print(
        f"Layer norm (zero-centered w~0): correct (1+w) norm={gemma_rmsnorm(x, w_zero_centered).norm():.2f}, "
        f"buggy standard (w) norm={standard_rmsnorm(x, w_zero_centered).norm():.2f}"
    )
    print(
        f"linear_attn.norm (unit-centered w~1): correct (w) norm={standard_rmsnorm_gated(x, z, w_unit_centered).norm():.2f}, "
        f"buggy (1+w) norm={(gemma_rmsnorm(x, w_unit_centered) * functional.silu(z)).norm():.2f}"
    )

    # Pre-pack once at load time, execute a single GEMM at runtime
    hidden = torch.randn(b, 256, generator=gen)
    router_w = torch.randn(128, 256, generator=gen)
    shared_w = torch.randn(1, 256, generator=gen)
    packed_w = pack_router_and_shared_gate_weight(router_w, shared_w)
    r_fused, s_fused = fused_router_and_shared_gate(hidden, packed_w, num_experts=128)
    r_ref, s_ref = hidden @ router_w.T, hidden @ shared_w.T
    print(
        f"Fused [Router(128), SharedGate(1)] parity (load-time packed): "
        f"router_diff={(r_fused - r_ref).abs().max().item():.2e}, "
        f"shared_diff={(s_fused - s_ref).abs().max().item():.2e}"
    )


if __name__ == "__main__":
    main()
