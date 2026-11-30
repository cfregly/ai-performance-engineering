"""Blackwell frontier decode benchmark pairs: Absorbed NoPE MLA and Fused mHC-4 Sinkhorn-Knopp."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as functional

from core.benchmark.verification_mixin import VerificationPayloadMixin
from core.harness.benchmark_harness import BaseBenchmark, BenchmarkConfig

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except Exception:
    triton = None
    tl = None
    TRITON_AVAILABLE = False


if TRITON_AVAILABLE:

    @triton.jit
    def _mhc4_sinkhorn_kernel(
        proj_ptr,
        scale_ptr,
        base_ptr,
        pre_out_ptr,
        post_out_ptr,
        comb_out_ptr,
        batch_size,
        hc_eps: tl.constexpr,
        num_iters: tl.constexpr,
    ):
        """Fuse pre/post sigmoid + 20-iter 4x4 Sinkhorn-Knopp entirely in registers."""
        b = tl.program_id(0)
        if b >= batch_size:
            return

        pre_s = tl.load(scale_ptr + 0).to(tl.float32)
        post_s = tl.load(scale_ptr + 1).to(tl.float32)
        comb_s = tl.load(scale_ptr + 2).to(tl.float32)

        row_base = b * 24

        # pre [4] and post [4]
        offs4 = tl.arange(0, 4)
        pre_w = tl.load(proj_ptr + row_base + offs4).to(tl.float32)
        pre_b = tl.load(base_ptr + offs4).to(tl.float32)
        pre_val = tl.sigmoid(pre_w * pre_s + pre_b) + hc_eps
        tl.store(pre_out_ptr + b * 4 + offs4, pre_val)

        post_w = tl.load(proj_ptr + row_base + 4 + offs4).to(tl.float32)
        post_b = tl.load(base_ptr + 4 + offs4).to(tl.float32)
        post_val = 2.0 * tl.sigmoid(post_w * post_s + post_b)
        tl.store(post_out_ptr + b * 4 + offs4, post_val)

        # comb [4, 4]: softmax over dim=-1 + eps, then 20-iter alternating col/row norms
        r = tl.arange(0, 4)[:, None]
        c = tl.arange(0, 4)[None, :]
        idx16 = r * 4 + c
        comb_w = tl.load(proj_ptr + row_base + 8 + idx16).to(tl.float32)
        comb_b = tl.load(base_ptr + 8 + idx16).to(tl.float32)
        logits = comb_w * comb_s + comb_b

        row_max = tl.max(logits, axis=1)[:, None]
        exp_v = tl.exp(logits - row_max)
        comb = exp_v / tl.sum(exp_v, axis=1)[:, None] + hc_eps

        comb = comb / (tl.sum(comb, axis=0)[None, :] + hc_eps)
        for _ in range(num_iters - 1):
            comb = comb / (tl.sum(comb, axis=1)[:, None] + hc_eps)
            comb = comb / (tl.sum(comb, axis=0)[None, :] + hc_eps)

        tl.store(comb_out_ptr + b * 16 + idx16, comb)

    @triton.jit
    def _mhc4_mix_streams_kernel(
        streams_ptr,
        sub_out_ptr,
        pre_ptr,
        post_ptr,
        comb_ptr,
        collapsed_out_ptr,
        next_streams_ptr,
        hidden_size,
        block_h: tl.constexpr,
    ):
        """Fuse 4-stream pre-collapse and doubly-stochastic post-mix in one HBM pass."""
        b = tl.program_id(0)
        h_blk = tl.program_id(1)
        h_offs = h_blk * block_h + tl.arange(0, block_h)
        mask = h_offs < hidden_size

        base_s = b * 4 * hidden_size
        s0 = tl.load(streams_ptr + base_s + 0 * hidden_size + h_offs, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(streams_ptr + base_s + 1 * hidden_size + h_offs, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(streams_ptr + base_s + 2 * hidden_size + h_offs, mask=mask, other=0.0).to(tl.float32)
        s3 = tl.load(streams_ptr + base_s + 3 * hidden_size + h_offs, mask=mask, other=0.0).to(tl.float32)
        sub = tl.load(sub_out_ptr + b * hidden_size + h_offs, mask=mask, other=0.0).to(tl.float32)

        pre0 = tl.load(pre_ptr + b * 4 + 0)
        pre1 = tl.load(pre_ptr + b * 4 + 1)
        pre2 = tl.load(pre_ptr + b * 4 + 2)
        pre3 = tl.load(pre_ptr + b * 4 + 3)
        collapsed = pre0 * s0 + pre1 * s1 + pre2 * s2 + pre3 * s3
        tl.store(collapsed_out_ptr + b * hidden_size + h_offs, collapsed.to(tl.bfloat16), mask=mask)

        post0 = tl.load(post_ptr + b * 4 + 0)
        post1 = tl.load(post_ptr + b * 4 + 1)
        post2 = tl.load(post_ptr + b * 4 + 2)
        post3 = tl.load(post_ptr + b * 4 + 3)

        # next_streams[b, j, h] = post[b, j] * sub[b, h] + sum_i comb[b, i, j] * streams[b, i, h]
        cb = b * 16
        c00 = tl.load(comb_ptr + cb + 0)
        c01 = tl.load(comb_ptr + cb + 1)
        c02 = tl.load(comb_ptr + cb + 2)
        c03 = tl.load(comb_ptr + cb + 3)
        c10 = tl.load(comb_ptr + cb + 4)
        c11 = tl.load(comb_ptr + cb + 5)
        c12 = tl.load(comb_ptr + cb + 6)
        c13 = tl.load(comb_ptr + cb + 7)
        c20 = tl.load(comb_ptr + cb + 8)
        c21 = tl.load(comb_ptr + cb + 9)
        c22 = tl.load(comb_ptr + cb + 10)
        c23 = tl.load(comb_ptr + cb + 11)
        c30 = tl.load(comb_ptr + cb + 12)
        c31 = tl.load(comb_ptr + cb + 13)
        c32 = tl.load(comb_ptr + cb + 14)
        c33 = tl.load(comb_ptr + cb + 15)

        n0 = post0 * sub + c00 * s0 + c10 * s1 + c20 * s2 + c30 * s3
        n1 = post1 * sub + c01 * s0 + c11 * s1 + c21 * s2 + c31 * s3
        n2 = post2 * sub + c02 * s0 + c12 * s1 + c22 * s2 + c32 * s3
        n3 = post3 * sub + c03 * s0 + c13 * s1 + c23 * s2 + c33 * s3

        tl.store(next_streams_ptr + base_s + 0 * hidden_size + h_offs, n0.to(tl.bfloat16), mask=mask)
        tl.store(next_streams_ptr + base_s + 1 * hidden_size + h_offs, n1.to(tl.bfloat16), mask=mask)
        tl.store(next_streams_ptr + base_s + 2 * hidden_size + h_offs, n2.to(tl.bfloat16), mask=mask)
        tl.store(next_streams_ptr + base_s + 3 * hidden_size + h_offs, n3.to(tl.bfloat16), mask=mask)


class NopeMlaDecodeBenchmark(VerificationPayloadMixin, BaseBenchmark):
    """Compare naive K/V decompression vs absorbed latent decode for NoPE MLA.

    Absorbing `W_uk` into the query (`q_abs = q_nope @ W_uk`) and attending
    directly over the compressed `[B, S, d_latent]` KV cache is algebraically
    identical to decompressing full `[B, H, S, d_k]` and `[B, H, S, d_v]`
    tensors while cutting KV-cache HBM traffic by `(H * (d_k + d_v)) / d_latent`
    (`24.0x` at `H=32, d_k=128, d_v=256, d_latent=512`).
    """

    def __init__(
        self,
        *,
        absorbed: bool,
        batch_size: int = 16,
        num_heads: int = 32,
        seq_len: int = 1024,
        d_k: int = 128,
        d_v: int = 256,
        d_latent: int = 512,
    ) -> None:
        super().__init__()
        self.absorbed = absorbed
        self.batch_size = batch_size
        self.num_heads = num_heads
        self.seq_len = seq_len
        self.d_k = d_k
        self.d_v = d_v
        self.d_latent = d_latent
        self.scale = d_k**-0.5

        self.q_nope: torch.Tensor | None = None
        self.kv_latent: torch.Tensor | None = None
        self.w_uk: torch.Tensor | None = None
        self.w_uv_t: torch.Tensor | None = None
        self.w_uk_flat: torch.Tensor | None = None
        self.w_uv_flat: torch.Tensor | None = None
        self.output: torch.Tensor | None = None

        self.register_workload_metadata(
            requests_per_iteration=float(batch_size),
            tokens_per_iteration=float(batch_size),
            custom_units_per_iteration=float(batch_size * seq_len),
            custom_unit_name="kv_tokens_attended",
        )

    def setup(self) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("SKIPPED: CUDA required for NoPE MLA decode benchmark")
        device = self.device
        dtype = torch.bfloat16
        self.q_nope = torch.randn(
            self.batch_size, self.num_heads, self.d_k, device=device, dtype=dtype
        )
        self.kv_latent = torch.randn(
            self.batch_size, self.seq_len, self.d_latent, device=device, dtype=dtype
        )
        self.w_uk = (
            torch.randn(self.num_heads, self.d_k, self.d_latent, device=device, dtype=dtype)
            / math.sqrt(self.d_latent)
        )
        self.w_uv_t = (
            torch.randn(self.num_heads, self.d_latent, self.d_v, device=device, dtype=dtype)
            / math.sqrt(self.d_latent)
        )
        # Pre-packed 2D views for baseline decompression projections
        self.w_uk_flat = self.w_uk.reshape(self.num_heads * self.d_k, self.d_latent).contiguous()
        self.w_uv_flat = (
            self.w_uv_t.permute(0, 2, 1)
            .reshape(self.num_heads * self.d_v, self.d_latent)
            .contiguous()
        )
        self.output = None
        torch.cuda.synchronize(device)

    def benchmark_fn(self) -> None:
        assert self.q_nope is not None
        assert self.kv_latent is not None
        assert self.w_uk is not None
        assert self.w_uv_t is not None
        assert self.w_uk_flat is not None
        assert self.w_uv_flat is not None

        if self.absorbed:
            # Absorb W_uk into query and attend directly over compressed [B, S, d_latent] cache
            q_abs = torch.bmm(self.q_nope.transpose(0, 1), self.w_uk).transpose(0, 1)
            scores = (
                torch.matmul(q_abs, self.kv_latent.transpose(-1, -2)).to(torch.float32)
                * self.scale
            )
            probs = torch.softmax(scores, dim=-1).to(self.kv_latent.dtype)
            latent_out = torch.matmul(probs, self.kv_latent)
            self.output = torch.bmm(latent_out.transpose(0, 1), self.w_uv_t).transpose(0, 1)
        else:
            # Materialize full decompressed K [B, H, S, d_k] and V [B, H, S, d_v] per step
            kv_2d = self.kv_latent.reshape(self.batch_size * self.seq_len, self.d_latent)
            k_full = (
                functional.linear(kv_2d, self.w_uk_flat)
                .view(self.batch_size, self.seq_len, self.num_heads, self.d_k)
                .transpose(1, 2)
            )
            v_full = (
                functional.linear(kv_2d, self.w_uv_flat)
                .view(self.batch_size, self.seq_len, self.num_heads, self.d_v)
                .transpose(1, 2)
            )
            scores = (
                torch.matmul(self.q_nope.unsqueeze(-2), k_full.transpose(-1, -2))
                .squeeze(-2)
                .to(torch.float32)
                * self.scale
            )
            probs = torch.softmax(scores, dim=-1).to(v_full.dtype)
            self.output = torch.matmul(probs.unsqueeze(-2), v_full).squeeze(-2)

    def capture_verification_payload(self) -> None:
        if self.output is None:
            raise RuntimeError("benchmark_fn() must run before capture_verification_payload()")
        assert self.q_nope is not None and self.kv_latent is not None
        param_count = self.num_heads * self.d_latent * (self.d_k + self.d_v)
        self._set_verification_payload(
            inputs={"q_nope": self.q_nope, "kv_latent": self.kv_latent},
            output=self.output.detach().clone(),
            batch_size=self.batch_size,
            parameter_count=param_count,
            precision_flags={"bf16": True, "tf32": False},
            output_tolerance=(2e-2, 2e-2),
        )

    def get_custom_metrics(self) -> dict[str, float]:
        ratio = float(self.num_heads * (self.d_k + self.d_v)) / float(self.d_latent)
        return {"mla_kv_compression_ratio": ratio}

    def get_config(self) -> BenchmarkConfig:
        return BenchmarkConfig(iterations=30, warmup=10)

    def teardown(self) -> None:
        self.q_nope = None
        self.kv_latent = None
        self.w_uk = None
        self.w_uv_t = None
        self.w_uk_flat = None
        self.w_uv_flat = None
        self.output = None
        super().teardown()


class Mhc4SinkhornBenchmark(VerificationPayloadMixin, BaseBenchmark):
    """Compare eager PyTorch vs fused Triton mHC-4 (20-iter Sinkhorn-Knopp + stream mix).

    Eager execution launches 45+ tiny CUDA kernels per layer (RMSNorm, linear,
    20 Python-loop Sinkhorn-Knopp row/col normalizations, pre-collapse, and
    post-residual mixing). Fusing all 20 Sinkhorn-Knopp iterations into one
    register-resident Triton kernel and fusing pre-collapse + post-mix into a
    single-pass stream kernel eliminates launch overhead and intermediate HBM traffic.
    """

    def __init__(
        self,
        *,
        fused: bool,
        batch_size: int = 64,
        hc_mult: int = 4,
        hidden_size: int = 4096,
        sinkhorn_iters: int = 20,
    ) -> None:
        super().__init__()
        if hc_mult != 4:
            raise ValueError("Mhc4SinkhornBenchmark requires hc_mult == 4")
        self.fused = fused
        self.batch_size = batch_size
        self.hc_mult = hc_mult
        self.hidden_size = hidden_size
        self.sinkhorn_iters = sinkhorn_iters
        self.rms_eps = 1e-5
        self.hc_eps = 1e-6

        self.streams: torch.Tensor | None = None
        self.fn_weight: torch.Tensor | None = None
        self.scale: torch.Tensor | None = None
        self.base: torch.Tensor | None = None
        self.sublayer_out: torch.Tensor | None = None
        self._pre_buf: torch.Tensor | None = None
        self._post_buf: torch.Tensor | None = None
        self._comb_buf: torch.Tensor | None = None
        self._collapsed_buf: torch.Tensor | None = None
        self._next_streams_buf: torch.Tensor | None = None
        self.collapsed_output: torch.Tensor | None = None
        self.output: torch.Tensor | None = None

        self.register_workload_metadata(
            requests_per_iteration=float(batch_size),
            tokens_per_iteration=float(batch_size),
            custom_units_per_iteration=float(batch_size * hc_mult),
            custom_unit_name="mhc4_stream_rows",
        )

    def setup(self) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("SKIPPED: CUDA required for mHC-4 Sinkhorn-Knopp benchmark")
        if self.fused and not TRITON_AVAILABLE:
            raise RuntimeError("SKIPPED: Triton required for fused mHC-4 benchmark")

        device = self.device
        dtype = torch.bfloat16
        flat_dim = self.hc_mult * self.hidden_size
        proj_dim = 2 * self.hc_mult + self.hc_mult * self.hc_mult  # 24

        self.streams = torch.randn(
            self.batch_size, self.hc_mult, self.hidden_size, device=device, dtype=dtype
        )
        self.fn_weight = (
            torch.randn(proj_dim, flat_dim, device=device, dtype=dtype) / math.sqrt(flat_dim)
        )
        self.scale = torch.tensor([0.1, 0.1, 0.1], device=device, dtype=torch.float32)
        self.base = torch.zeros(proj_dim, device=device, dtype=torch.float32)
        self.sublayer_out = (
            torch.randn(self.batch_size, self.hidden_size, device=device, dtype=dtype) * 0.2
        )

        if self.fused:
            self._pre_buf = torch.empty((self.batch_size, 4), device=device, dtype=torch.float32)
            self._post_buf = torch.empty((self.batch_size, 4), device=device, dtype=torch.float32)
            self._comb_buf = torch.empty((self.batch_size, 4, 4), device=device, dtype=torch.float32)
            self._collapsed_buf = torch.empty(
                (self.batch_size, self.hidden_size), device=device, dtype=dtype
            )
            self._next_streams_buf = torch.empty_like(self.streams)
            # Trigger Triton JIT compilation during setup, outside timed benchmark_fn
            self.benchmark_fn()

        self.collapsed_output = None
        self.output = None
        torch.cuda.synchronize(device)

    def benchmark_fn(self) -> None:
        assert self.streams is not None
        assert self.fn_weight is not None
        assert self.scale is not None
        assert self.base is not None
        assert self.sublayer_out is not None

        b = self.batch_size
        flat = self.streams.reshape(b, -1)
        inv_r = torch.rsqrt(flat.to(torch.float32).square().mean(dim=-1, keepdim=True) + self.rms_eps)
        flat_n = (flat.to(torch.float32) * inv_r).to(self.streams.dtype)
        proj = functional.linear(flat_n, self.fn_weight)

        if self.fused:
            assert self._pre_buf is not None
            assert self._post_buf is not None
            assert self._comb_buf is not None
            assert self._collapsed_buf is not None
            assert self._next_streams_buf is not None

            _mhc4_sinkhorn_kernel[(b,)](
                proj,
                self.scale,
                self.base,
                self._pre_buf,
                self._post_buf,
                self._comb_buf,
                b,
                hc_eps=self.hc_eps,
                num_iters=self.sinkhorn_iters,
                num_warps=1,
            )
            block_h = 256
            grid_mix = (b, (self.hidden_size + block_h - 1) // block_h)
            _mhc4_mix_streams_kernel[grid_mix](
                self.streams,
                self.sublayer_out,
                self._pre_buf,
                self._post_buf,
                self._comb_buf,
                self._collapsed_buf,
                self._next_streams_buf,
                self.hidden_size,
                block_h=block_h,
                num_warps=4,
            )
            self.collapsed_output = self._collapsed_buf
            self.output = self._next_streams_buf
        else:
            proj_f = proj.to(torch.float32)
            pre_w, post_w, comb_w = proj_f.split([4, 4, 16], dim=-1)
            pre_b, post_b, comb_b = self.base.split([4, 4, 16])
            pre_s, post_s, comb_s = self.scale.unbind(0)

            pre = torch.sigmoid(pre_w * pre_s + pre_b) + self.hc_eps
            post = 2.0 * torch.sigmoid(post_w * post_s + post_b)
            comb = (
                torch.softmax(comb_w.view(b, 4, 4) * comb_s + comb_b.view(4, 4), dim=-1)
                + self.hc_eps
            )
            comb = comb / (comb.sum(dim=-2, keepdim=True) + self.hc_eps)
            for _ in range(self.sinkhorn_iters - 1):
                comb = comb / (comb.sum(dim=-1, keepdim=True) + self.hc_eps)
                comb = comb / (comb.sum(dim=-2, keepdim=True) + self.hc_eps)

            # Match both outputs (collapsed + next_streams) computed by the fused path
            self.collapsed_output = (
                (pre.unsqueeze(-1) * self.streams.to(torch.float32))
                .sum(dim=1)
                .to(self.streams.dtype)
            )
            self.output = (
                post.to(self.streams.dtype).unsqueeze(-1) * self.sublayer_out.unsqueeze(1)
                + torch.matmul(comb.to(self.streams.dtype).transpose(-1, -2), self.streams)
            )

    def capture_verification_payload(self) -> None:
        if self.output is None or self.collapsed_output is None:
            raise RuntimeError("benchmark_fn() must run before capture_verification_payload()")
        assert self.streams is not None and self.sublayer_out is not None
        param_count = 24 * self.hc_mult * self.hidden_size + 27
        combined_output = torch.cat(
            [self.collapsed_output.unsqueeze(1), self.output], dim=1
        ).detach().clone()
        self._set_verification_payload(
            inputs={"streams": self.streams, "sublayer_out": self.sublayer_out},
            output=combined_output,
            batch_size=self.batch_size,
            parameter_count=param_count,
            precision_flags={"bf16": True, "tf32": False},
            output_tolerance=(2e-2, 2e-2),
        )

    def get_config(self) -> BenchmarkConfig:
        return BenchmarkConfig(iterations=30, warmup=10)

    def teardown(self) -> None:
        self.streams = None
        self.fn_weight = None
        self.scale = None
        self.base = None
        self.sublayer_out = None
        self._pre_buf = None
        self._post_buf = None
        self._comb_buf = None
        self._collapsed_buf = None
        self._next_streams_buf = None
        self.collapsed_output = None
        self.output = None
        super().teardown()
