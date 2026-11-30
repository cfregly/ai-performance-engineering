"""Single-GPU routed MoE FP32 beta=1 wgrad (dW) arithmetic-intensity cliff benchmark.

Compares two mathematically identical BF16 -> FP32 beta=1 weight-gradient accumulation
schedules over M_total = 2,048 rows/expert across 16 local routed experts x 3 SwiGLU
matrices (48 total GEMMs of shape 2048 x 7168):

- Baseline (two M=1,024 micro-passes, simulating over-sharded CP=8):
  Each pass has arithmetic intensity 220.6 FLOP/byte (HBM-bound below GB200's 312.5
  and B200's 281.25 FLOP/byte BF16 ridge) and reads/writes the 2.82 GB FP32 gradient
  accumulator twice.
- Optimized (one M=2,048 pass, simulating CP=4):
  Computes the exact same mathematical FP32 beta=1 gradient in one pass at 387.5
  FLOP/byte (compute-bound above both Blackwell BF16 ridges), halving FP32 gradient
  HBM traffic and GEMM launch/epilogue overhead.
"""

from __future__ import annotations

import math

import torch

from core.benchmark.verification_mixin import VerificationPayloadMixin
from core.harness.benchmark_harness import BaseBenchmark, BenchmarkConfig
from labs.moe_parallelism.plan import compute_routed_moe_roofline


class MoeWgradCliffBenchmark(VerificationPayloadMixin, BaseBenchmark):
    """Compare split-M=1024 (CP8) vs fused-M=2048 (CP4) FP32 beta=1 routed MoE wgrad."""

    def __init__(
        self,
        *,
        num_micro_passes: int,
        num_experts: int = 16,
        num_matrices: int = 3,
        m_total: int = 2048,
        hidden_dim: int = 7168,
        intermediate_dim: int = 2048,
    ) -> None:
        super().__init__()
        if num_micro_passes not in (1, 2):
            raise ValueError("num_micro_passes must be 1 (CP4) or 2 (CP8)")
        if m_total % num_micro_passes != 0:
            raise ValueError("m_total must be divisible by num_micro_passes")
        self.num_micro_passes = num_micro_passes
        self.num_experts = num_experts
        self.num_matrices = num_matrices
        self.m_total = m_total
        self.m_pass = m_total // num_micro_passes
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim

        self.x: torch.Tensor | None = None
        self.dy: torch.Tensor | None = None
        self.dw_init: torch.Tensor | None = None
        self.dw_out: torch.Tensor | None = None
        self._partial_bf16: torch.Tensor | None = None

        self.register_workload_metadata(
            requests_per_iteration=float(num_experts),
            tokens_per_iteration=float(num_experts * m_total),
            custom_units_per_iteration=float(num_experts * num_matrices),
            custom_unit_name="routed_wgrad_gemms",
        )

    def setup(self) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("SKIPPED: CUDA required for routed MoE wgrad cliff benchmark")

        device = self.device
        e = self.num_experts
        g = self.num_matrices
        m = self.m_total
        k = self.hidden_dim
        n = self.intermediate_dim

        # Shared BF16 activations [E, M_total, K] and 3 output-grad tensors [G, E, M_total, N]
        scale_x = 1.0 / math.sqrt(k)
        scale_dy = 1.0 / math.sqrt(n)
        self.x = (torch.randn(e, m, k, device=device, dtype=torch.bfloat16) * scale_x).contiguous()
        self.dy = (
            torch.randn(g, e, m, n, device=device, dtype=torch.bfloat16) * scale_dy
        ).contiguous()
        # Non-zero prior gradient accumulator for genuine FP32 beta=1 read-modify-write traffic
        self.dw_init = (
            torch.randn(g, e, n, k, device=device, dtype=torch.float32) * 0.05
        ).contiguous()
        self.dw_out = torch.empty_like(self.dw_init)
        self._partial_bf16 = torch.empty((e, n, k), device=device, dtype=torch.bfloat16)
        torch.cuda.synchronize(device)

    def benchmark_fn(self) -> None:
        assert self.x is not None
        assert self.dy is not None
        assert self.dw_init is not None
        assert self.dw_out is not None
        assert self._partial_bf16 is not None

        m_step = self.m_pass
        for mat_idx in range(self.num_matrices):
            dy_g = self.dy[mat_idx]
            dw_init_g = self.dw_init[mat_idx]
            dw_out_g = self.dw_out[mat_idx]

            # Pass 0: compute partial BF16 GEMM and accumulate into dw_out with beta=1 from dw_init
            torch.bmm(
                dy_g[:, :m_step, :].transpose(1, 2),
                self.x[:, :m_step, :],
                out=self._partial_bf16,
            )
            torch.add(dw_init_g, self._partial_bf16, out=dw_out_g)

            # Additional micro-passes (baseline CP8): accumulate beta=1 into the FP32 gradient buffer
            for p_idx in range(1, self.num_micro_passes):
                s = p_idx * m_step
                e = s + m_step
                torch.bmm(
                    dy_g[:, s:e, :].transpose(1, 2),
                    self.x[:, s:e, :],
                    out=self._partial_bf16,
                )
                dw_out_g.add_(self._partial_bf16)

    def capture_verification_payload(self) -> None:
        if self.dw_out is None:
            raise RuntimeError("benchmark_fn() must run before capture_verification_payload()")
        assert self.x is not None and self.dy is not None and self.dw_init is not None
        param_count = self.num_matrices * self.num_experts * self.intermediate_dim * self.hidden_dim
        self._set_verification_payload(
            inputs={"x": self.x, "dy": self.dy, "dw_init": self.dw_init},
            output=self.dw_out.detach().clone(),
            batch_size=self.num_experts,
            parameter_count=param_count,
            precision_flags={"bf16": True, "tf32": False},
            output_tolerance=(2e-2, 2e-2),
        )

    def get_custom_metrics(self) -> dict[str, float]:
        rf_b200 = compute_routed_moe_roofline(
            self.m_pass,
            self.hidden_dim,
            self.intermediate_dim,
            peak_bf16_tflops=2250.0,
            hbm_bw_tbps=8.0,
        )
        return {
            "m_rows_per_pass": float(self.m_pass),
            "dw_fp32_beta1_flops_per_byte": float(rf_b200.dw_fp32_beta1_flops_per_byte),
            "b200_ridge_flops_per_byte": float(rf_b200.ridge_point_flops_per_byte),
        }

    def get_config(self) -> BenchmarkConfig:
        return BenchmarkConfig(iterations=20, warmup=5)

    def teardown(self) -> None:
        self.x = None
        self.dy = None
        self.dw_init = None
        self.dw_out = None
        self._partial_bf16 = None
        super().teardown()
