"""2-GPU NVLink dual-stream MoE EP All-to-All + grouped BF16 GEMM overlap benchmark.

Models a 2-rank Expert Parallel (EP=2) SwiGLU MoE layer over direct NVLink P2P
between cuda:0 and cuda:1 across multiple microbatch chunks:

- Baseline (serialized 1F1B-style):
  Each chunk runs NVLink P2P dispatch -> local routed expert SwiGLU GEMMs -> NVLink P2P
  combine sequentially on one stream per GPU.
- Optimized (DualPipeV-style full-duplex multi-stream overlap):
  Overlaps chunk k+1 NVLink P2P dispatch and chunk k-1 NVLink P2P combine on dedicated
  dispatch and combine streams while chunk k executes local routed BF16 expert GEMMs on
  the compute stream, producing mathematically identical outputs on both GPUs.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as functional

from core.benchmark.gpu_requirements import require_min_gpus
from core.benchmark.verification_mixin import VerificationPayloadMixin
from core.harness.benchmark_harness import BaseBenchmark, BenchmarkConfig


class MoeEpOverlapMultiGpuBenchmark(VerificationPayloadMixin, BaseBenchmark):
    """Compare serialized vs dual-stream overlapped NVLink EP All-to-All + MoE GEMMs."""

    multi_gpu_required = True
    # The harness times cuda:0, so synchronizing both GPUs at step end measures true 2-GPU latency
    allowed_benchmark_fn_antipatterns = ("sync",)

    def __init__(
        self,
        *,
        overlap: bool,
        num_chunks: int = 8,
        local_experts: int = 8,
        tokens_per_expert_chunk: int = 512,
        hidden_dim: int = 7168,
        intermediate_dim: int = 2048,
    ) -> None:
        super().__init__()
        self.overlap = overlap
        self.num_chunks = num_chunks
        self.local_experts = local_experts
        self.tokens_per_expert_chunk = tokens_per_expert_chunk
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        # Each GPU sends half its routed tokens to peer GPU and keeps half locally
        self.half_experts = local_experts // 2
        if local_experts % 2 != 0:
            raise ValueError("local_experts must be even for symmetric 2-rank EP dispatch")

        self.x_chunks: list[list[torch.Tensor]] = []
        self.w_gate: list[torch.Tensor] = []
        self.w_up: list[torch.Tensor] = []
        self.w_down: list[torch.Tensor] = []
        self._recv_buf: list[list[torch.Tensor]] = []
        self._expert_out: list[list[torch.Tensor]] = []
        self._final_out: list[list[torch.Tensor]] = []
        self._compute_streams: list[torch.cuda.Stream] = []
        self._dispatch_streams: list[torch.cuda.Stream] = []
        self._combine_streams: list[torch.cuda.Stream] = []
        self._dispatch_done: list[list[torch.cuda.Event]] = []
        self._compute_done: list[list[torch.cuda.Event]] = []
        self.output: torch.Tensor | None = None

        total_tokens = 2 * num_chunks * local_experts * tokens_per_expert_chunk
        self.register_workload_metadata(
            requests_per_iteration=float(2 * num_chunks),
            tokens_per_iteration=float(total_tokens),
            custom_units_per_iteration=float(2 * num_chunks * local_experts),
            custom_unit_name="ep_expert_chunks",
        )

    def _sync_both(self) -> None:
        torch.cuda.synchronize(0)
        torch.cuda.synchronize(1)

    def setup(self) -> None:
        require_min_gpus(2, "moe_ep_overlap_multigpu")
        devices = [torch.device("cuda:0"), torch.device("cuda:1")]
        dtype = torch.bfloat16
        c = self.num_chunks
        e = self.local_experts
        t = self.tokens_per_expert_chunk
        d = self.hidden_dim
        i_dim = self.intermediate_dim

        # Create unit-variance RMSNorm-like inputs deterministically on cuda:0 first, then place
        # rank 1 shard on cuda:1 so baseline and optimized receive identical inputs under VerifyRunner
        all_x0 = [torch.randn(e, t, d, device=devices[0], dtype=dtype) for _ in range(c)]
        all_x1 = [
            torch.randn(e, t, d, device=devices[0], dtype=dtype).to(devices[1])
            for _ in range(c)
        ]
        self.x_chunks = [all_x0, all_x1]

        w_scale = 1.0 / math.sqrt(d)
        d_scale = 1.0 / math.sqrt(i_dim)
        w_g0 = torch.randn(e, d, i_dim, device=devices[0], dtype=dtype) * w_scale
        w_u0 = torch.randn(e, d, i_dim, device=devices[0], dtype=dtype) * w_scale
        w_d0 = torch.randn(e, i_dim, d, device=devices[0], dtype=dtype) * d_scale
        w_g1 = (torch.randn(e, d, i_dim, device=devices[0], dtype=dtype) * w_scale).to(devices[1])
        w_u1 = (torch.randn(e, d, i_dim, device=devices[0], dtype=dtype) * w_scale).to(devices[1])
        w_d1 = (torch.randn(e, i_dim, d, device=devices[0], dtype=dtype) * d_scale).to(devices[1])
        self.w_gate = [w_g0.contiguous(), w_g1.contiguous()]
        self.w_up = [w_u0.contiguous(), w_u1.contiguous()]
        self.w_down = [w_d0.contiguous(), w_d1.contiguous()]

        self._recv_buf = [
            [torch.empty((e, t, d), device=dev, dtype=dtype) for _ in range(c)] for dev in devices
        ]
        self._expert_out = [
            [torch.empty((e, t, d), device=dev, dtype=dtype) for _ in range(c)] for dev in devices
        ]
        self._final_out = [
            [torch.empty((e, t, d), device=dev, dtype=dtype) for _ in range(c)] for dev in devices
        ]

        self._compute_streams = [torch.cuda.Stream(device=dev) for dev in devices]
        self._dispatch_streams = [torch.cuda.Stream(device=dev) for dev in devices]
        self._combine_streams = [torch.cuda.Stream(device=dev) for dev in devices]
        self._dispatch_done = [
            [torch.cuda.Event(enable_timing=False) for _ in range(c)] for _ in devices
        ]
        self._compute_done = [
            [torch.cuda.Event(enable_timing=False) for _ in range(c)] for _ in devices
        ]
        self.output = None
        self._sync_both()

    def _dispatch_chunk(self, chunk_idx: int, streams: list[torch.cuda.Stream]) -> None:
        h = self.half_experts
        # Rank 0 keeps experts [0:h] locally and sends [h:2h] to Rank 1's [h:2h] slot
        # Rank 1 keeps experts [0:h] locally and sends [h:2h] to Rank 0's [h:2h] slot
        with torch.cuda.stream(streams[0]):
            self._recv_buf[0][chunk_idx][:h].copy_(self.x_chunks[0][chunk_idx][:h], non_blocking=True)
            self._recv_buf[1][chunk_idx][h:].copy_(self.x_chunks[0][chunk_idx][h:], non_blocking=True)
        with torch.cuda.stream(streams[1]):
            self._recv_buf[1][chunk_idx][:h].copy_(self.x_chunks[1][chunk_idx][:h], non_blocking=True)
            self._recv_buf[0][chunk_idx][h:].copy_(self.x_chunks[1][chunk_idx][h:], non_blocking=True)

    def _compute_chunk(self, chunk_idx: int, streams: list[torch.cuda.Stream]) -> None:
        for rank in (0, 1):
            with torch.cuda.stream(streams[rank]):
                inp = self._recv_buf[rank][chunk_idx]
                gate = torch.bmm(inp, self.w_gate[rank])
                up = torch.bmm(inp, self.w_up[rank])
                act = functional.silu(gate) * up
                torch.bmm(act, self.w_down[rank], out=self._expert_out[rank][chunk_idx])

    def _combine_chunk(self, chunk_idx: int, streams: list[torch.cuda.Stream]) -> None:
        h = self.half_experts
        # Return remote expert outputs back to their originating rank over NVLink P2P
        with torch.cuda.stream(streams[0]):
            self._final_out[0][chunk_idx][:h].copy_(
                self._expert_out[0][chunk_idx][:h], non_blocking=True
            )
            self._final_out[1][chunk_idx][h:].copy_(
                self._expert_out[0][chunk_idx][h:], non_blocking=True
            )
        with torch.cuda.stream(streams[1]):
            self._final_out[1][chunk_idx][:h].copy_(
                self._expert_out[1][chunk_idx][:h], non_blocking=True
            )
            self._final_out[0][chunk_idx][h:].copy_(
                self._expert_out[1][chunk_idx][h:], non_blocking=True
            )

    def benchmark_fn(self) -> None:
        c = self.num_chunks
        if not self.overlap:
            # Serialized baseline: dispatch -> compute -> combine on compute_streams per chunk
            for k in range(c):
                self._dispatch_chunk(k, self._compute_streams)
                # Ensure peer P2P dispatch writes into each rank's recv buffer completed
                for rank in (0, 1):
                    self._dispatch_done[rank][k].record(self._compute_streams[rank])
                self._compute_streams[0].wait_event(self._dispatch_done[1][k])
                self._compute_streams[1].wait_event(self._dispatch_done[0][k])

                self._compute_chunk(k, self._compute_streams)
                self._combine_chunk(k, self._compute_streams)
            self._sync_both()
        else:
            # DualPipeV-style full-duplex overlap:
            # Prefetch all chunk dispatches on dispatch_streams while compute_streams
            # runs SwiGLU GEMMs and combine_streams drains completed expert outputs
            self._dispatch_chunk(0, self._dispatch_streams)
            for rank in (0, 1):
                self._dispatch_done[rank][0].record(self._dispatch_streams[rank])

            for k in range(c):
                if k + 1 < c:
                    self._dispatch_chunk(k + 1, self._dispatch_streams)
                    for rank in (0, 1):
                        self._dispatch_done[rank][k + 1].record(self._dispatch_streams[rank])

                # Wait on both local and peer dispatch events for chunk k before computing
                self._compute_streams[0].wait_event(self._dispatch_done[0][k])
                self._compute_streams[0].wait_event(self._dispatch_done[1][k])
                self._compute_streams[1].wait_event(self._dispatch_done[1][k])
                self._compute_streams[1].wait_event(self._dispatch_done[0][k])

                self._compute_chunk(k, self._compute_streams)
                for rank in (0, 1):
                    self._compute_done[rank][k].record(self._compute_streams[rank])

                # Hand off chunk k combine to combine_streams so chunk k+1 compute overlaps it
                self._combine_streams[0].wait_event(self._compute_done[0][k])
                self._combine_streams[1].wait_event(self._compute_done[1][k])
                self._combine_chunk(k, self._combine_streams)

            self._sync_both()

        self.output = self._final_out[0][-1]

    def capture_verification_payload(self) -> None:
        if not self._final_out:
            raise RuntimeError("benchmark_fn() must run before capture_verification_payload()")
        # Gather full outputs from all chunks across BOTH GPUs onto cuda:0 for strict parity
        rank0_all = torch.stack(self._final_out[0], dim=0)
        rank1_all = torch.stack(self._final_out[1], dim=0).to("cuda:0")
        combined = torch.cat([rank0_all, rank1_all], dim=0).detach().clone()
        param_count = 2 * 3 * self.local_experts * self.hidden_dim * self.intermediate_dim
        self._set_verification_payload(
            inputs={"x0_chunk0": self.x_chunks[0][0], "x1_chunk0": self.x_chunks[1][0].to("cuda:0")},
            output=combined,
            batch_size=2 * self.num_chunks,
            parameter_count=param_count,
            precision_flags={"bf16": True, "tf32": False},
            output_tolerance=(1e-3, 1e-3),
        )

    def get_config(self) -> BenchmarkConfig:
        return BenchmarkConfig(iterations=20, warmup=5, multi_gpu_required=True)

    def teardown(self) -> None:
        self.x_chunks = []
        self.w_gate = []
        self.w_up = []
        self.w_down = []
        self._recv_buf = []
        self._expert_out = []
        self._final_out = []
        self._compute_streams = []
        self._dispatch_streams = []
        self._combine_streams = []
        self._dispatch_done = []
        self._compute_done = []
        self.output = None
        super().teardown()
