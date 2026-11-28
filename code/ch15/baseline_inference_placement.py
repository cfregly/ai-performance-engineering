"""Baseline inference placement policy (intentionally cross-node heavy)."""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch

from ch15.placement_sim import (  # noqa: E402
    PlacementConfig,
    PlacementMetrics,
    PlacementSimulator,
    percentiles,
    sample_request_lengths,
)
from core.benchmark.verification import resolve_verification_input_seed
from core.benchmark.verification_mixin import VerificationPayloadMixin  # noqa: E402
from core.harness.benchmark_harness import BaseBenchmark, BenchmarkConfig  # noqa: E402


class _PlacementBenchmark(VerificationPayloadMixin, BaseBenchmark):
    """Shared scaffolding for placement simulations."""

    def __init__(self, cfg: PlacementConfig, prefix: str) -> None:
        super().__init__()
        self.cfg = cfg
        self.prefix = prefix
        self.sessions = 64
        self.simulator = PlacementSimulator()
        self._summary_keys = (
            f"{prefix}.ttft_p50_ms",
            f"{prefix}.ttft_p95_ms",
            f"{prefix}.decode_p50_ms",
            f"{prefix}.decode_p95_ms",
            f"{prefix}.tokens_per_s_est",
            f"{prefix}.cross_node_kv_moves",
            f"{prefix}.cross_node_collectives",
            f"{prefix}.prefill_collective_ms",
            f"{prefix}.decode_collective_ms",
            f"{prefix}.remote_expert_ms",
        )
        self._summary: Dict[str, float] = {key: 0.0 for key in self._summary_keys}
        self.output: Optional[torch.Tensor] = None
        self._request_lengths: Optional[tuple[torch.Tensor, torch.Tensor]] = None
        self._last_run: Optional[PlacementMetrics] = None
        self.register_workload_metadata(requests_per_iteration=float(self.sessions))
        self.input_jitter_bounds = {
            "prompt_lengths": (cfg.prompt_tokens[0], cfg.prompt_tokens[1] + 1),
            "decode_lengths": (cfg.decode_tokens[0], cfg.decode_tokens[1] + 1),
        }

    def setup(self) -> None:
        self._request_lengths = sample_request_lengths(
            self.cfg, sessions=self.sessions, seed=resolve_verification_input_seed(17),
        )
        self.register_workload_metadata(
            requests_per_iteration=float(self.sessions),
            tokens_per_iteration=float(sum(int(lengths.sum()) for lengths in self._request_lengths)),
        )

    def benchmark_fn(self) -> None:
        if self._request_lengths is None:
            raise RuntimeError("Placement requests are not initialized")
        run = self.simulator.simulate(self.cfg, sessions=self.sessions, request_lengths=self._request_lengths)
        ttft_p50, ttft_p95 = percentiles(run.ttft_ms, (50, 95))
        decode_p50, decode_p95 = percentiles(run.decode_ms, (50, 95))
        total_ms = run.ttft_total_ms + run.decode_total_ms
        tput_tokens_s = run.tokens_processed / max(total_ms / 1000.0, 1e-6)
        self._total_tokens = int(run.tokens_processed)
        self._total_requests = int(run.sessions)

        summary = self._summary
        keys = self._summary_keys
        summary[keys[0]] = ttft_p50
        summary[keys[1]] = ttft_p95
        summary[keys[2]] = decode_p50
        summary[keys[3]] = decode_p95
        summary[keys[4]] = tput_tokens_s
        summary[keys[5]] = float(run.cross_node_kv_moves)
        summary[keys[6]] = float(run.cross_node_collectives)
        summary[keys[7]] = run.prefill_collective_ms
        summary[keys[8]] = run.decode_collective_ms
        summary[keys[9]] = run.remote_expert_ms
        self._last_run = run

    def capture_verification_payload(self) -> None:
        if self._last_run is None or self._request_lengths is None:
            raise RuntimeError("benchmark_fn() must run before capture_verification_payload()")
        run = self._last_run
        prompts, decode = self._request_lengths
        self.output = torch.tensor(run.completed_tokens, dtype=torch.int64, device="cpu")
        if (
            run.sessions != self.sessions
            or run.tokens_processed != int(prompts.sum() + decode.sum())
            or not torch.equal(self.output, torch.stack((prompts, decode), dim=-1))
        ):
            raise RuntimeError("Placement simulation did not complete the requested workload")
        if any(not math.isfinite(value) or value < 0 for value in self._summary.values()):
            raise RuntimeError("Placement simulation reported an invalid modeled metric")
        self._set_verification_payload(
            inputs={"prompt_lengths": prompts, "decode_lengths": decode},
            output=self.output,
            batch_size=self.sessions,
            parameter_count=0,
            precision_flags={
                "fp16": False,
                "bf16": False,
                "fp8": False,
                "tf32": False,
            },
            output_tolerance=(0.0, 0.0),
        )

    def teardown(self) -> None:
        self.output = None
        self._request_lengths = None
        self._last_run = None
        super().teardown()

    def get_config(self) -> Optional[BenchmarkConfig]:
        return BenchmarkConfig(
            iterations=1,
            warmup=5,
            measurement_timeout_seconds=60,
            timeout_multiplier=2.0,
        )

    def get_custom_metrics(self) -> Optional[dict]:
        """Return inference metrics for inference_placement."""
        from core.benchmark.metrics import compute_inference_metrics
        return compute_inference_metrics(
            ttft_ms=None,
            tpot_ms=None,
            total_tokens=int(getattr(self, '_total_tokens', self.cfg.batch_size)),
            total_requests=int(getattr(self, '_total_requests', self.sessions)),
            batch_size=int(getattr(self, 'batch_size', self.cfg.batch_size)),
            max_batch_size=int(getattr(self, 'max_batch_size', self.cfg.batch_size)),
        )


class BaselineInferencePlacementBenchmark(_PlacementBenchmark):
    """Naive placement with cross-node TP/EP and non-sticky decode."""

    def __init__(self) -> None:
        cfg = PlacementConfig(
            prefill_tp_size=8,
            prefill_span_nodes=True,
            decode_tp_size=2,
            decode_span_nodes=True,
            decode_microbatch=16,
            remote_expert_fraction=0.35,
            router_sticky_decode=False,
            kv_transfer_policy="allow_cross_node",
            notes="Cross-node TP/EP, larger decode microbatches, no KV locality.",
        )
        super().__init__(cfg, prefix="placement_baseline")


def get_benchmark() -> BaseBenchmark:
    return BaselineInferencePlacementBenchmark()
