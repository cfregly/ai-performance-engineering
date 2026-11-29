"""Optimized decode with bucketed shapes, reusable outputs, and modeled counters."""

from __future__ import annotations

import argparse
import sys
from typing import Dict, Iterable, Optional, Tuple

# Workaround for importlib.util.spec_from_file_location loading:
# Register this module in sys.modules so @dataclass works correctly
if __name__ not in sys.modules:
    sys.modules[__name__] = sys.modules.get(__name__, type(sys)(__name__))

from dataclasses import dataclass

import torch

try:
    from ch18.baseline_vllm_decode_graphs import (  # noqa: E402
        DecodeMetrics,
        KV_BLOCK_CAPACITIES,
        default_trace,
        export_prom_metrics,
        format_metrics,
    )
except ImportError as exc:
    raise RuntimeError(
        "FAIL FAST: Unable to import ch18.baseline_vllm_decode_graphs. "
        "Ensure the benchmark is executed from repo root with `ch18` on PYTHONPATH."
    ) from exc

from ch18.decode_kernels import DEVICE, build_decode_kernel  # noqa: E402
from ch18.vllm_decode_graphs_common import (  # noqa: E402
    DECODE_BUCKETS,
    TOKEN_JITTER_BOUNDS,
    active_decode_output_numel,
    build_decode_input_bank,
    copy_active_decode_logits,
    copy_active_seq_lens,
    decode_verification_inputs,
    pick_decode_bucket,
)
from core.benchmark.verification_mixin import VerificationPayloadMixin
from core.harness.benchmark_harness import BaseBenchmark, BenchmarkConfig  # noqa: E402

# Keep a moderately coarse bucket set that limits padding overhead while still
# reducing shape churn relative to the ragged baseline.
BUCKETS = DECODE_BUCKETS
FRAG_LIMIT = 0.20
AGE_LIMIT = 6  # steps; small for the toy demo


def pick_bucket(size: int) -> int:
    return pick_decode_bucket(size, BUCKETS)


@dataclass
class BucketWorkspace:
    batch: int
    hidden: int
    device: str = DEVICE
    output_slots: int = 1
    tokens_kv: torch.Tensor | None = None
    tokens: torch.Tensor | None = None
    kv: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    stream: torch.cuda.Stream | None = None
    initialized: bool = False

    def ensure(self) -> None:
        if self.initialized:
            return
        if self.tokens_kv is None:
            raise RuntimeError("workspace is missing its matched token and KV inputs")
        if tuple(self.tokens_kv.shape) != (2, self.batch, self.hidden):
            raise RuntimeError("workspace token and KV inputs do not match its physical bucket")
        if self.output_slots < 1:
            raise RuntimeError("workspace must retain at least one decode output")
        dtype = self.tokens_kv.dtype
        self.tokens = self.tokens_kv[0]
        self.kv = self.tokens_kv[1]
        output_shape = (self.output_slots, self.batch, self.hidden)
        if self.tokens_kv.is_cuda:
            self.stream = torch.cuda.Stream(device=self.tokens_kv.device)
            with torch.cuda.stream(self.stream):
                self.logits = torch.empty(
                    output_shape,
                    device=self.tokens_kv.device,
                    dtype=dtype,
                )
            self.stream.synchronize()
        else:
            self.logits = torch.empty(
                output_shape,
                device=self.tokens_kv.device,
                dtype=dtype,
            )
        self.initialized = True

    @property
    def output_bytes(self) -> int:
        """Bytes reserved for decode outputs. Input-bank storage is excluded."""
        if self.logits is None:
            return 0
        return self.logits.numel() * self.logits.element_size()


@dataclass
class KVBlock:
    capacity: int
    used: int = 0
    age: int = 0

    @property
    def free_ratio(self) -> float:
        if self.capacity == 0:
            return 0.0
        return max(0.0, 1.0 - (self.used / self.capacity))

    def advance(self, tokens_written: int) -> None:
        self.used = min(self.capacity, self.used + tokens_written)
        self.age += 1

    def maybe_compact(self) -> bool:
        if self.free_ratio > FRAG_LIMIT and self.age > AGE_LIMIT:
            self.used = 0
            self.age = 0
            return True
        return False


class LazyKVLayout:
    """Track lazy compaction state without adding synthetic GPU work."""

    def __init__(self, blocks: Iterable[int] = KV_BLOCK_CAPACITIES) -> None:
        self.blocks = [KVBlock(b) for b in blocks]

    def simulate_step(self, tokens_written: int) -> int:
        """Advance the counter model and compact eligible blocks lazily."""
        compactions = 0
        for block in self.blocks:
            block.advance(tokens_written)
            if block.maybe_compact():
                compactions += 1
        return compactions


class OptimizedDecodeDriver:
    """
    Keep shapes stable, preallocate complete per-bucket outputs, and model lazy KV compaction.
    """

    def __init__(
        self,
        trace: Iterable[int] | None = None,
        hidden: int = 256,
        *,
        input_seed: int | None = None,
    ) -> None:
        self.trace = list(trace) if trace is not None else default_trace()
        self.hidden = hidden
        self.decode_kernel = build_decode_kernel(hidden=self.hidden, max_batch=max(BUCKETS))
        self.kv_layout = LazyKVLayout()
        self.workspaces: Dict[int, BucketWorkspace] = {}
        self.seen_shapes: set[Tuple[int, int]] = set()
        self._output_slots_by_bucket: Dict[int, int] = {}
        for batch_size in self.trace:
            bucket = pick_bucket(batch_size)
            self._output_slots_by_bucket[bucket] = self._output_slots_by_bucket.get(bucket, 0) + 1
        self._vllm_kernel = self._resolve_vllm_kernel()
        if self._vllm_kernel is None:
            raise RuntimeError("FAIL FAST: optimized decode driver requires the vLLM kernel")
        setup_seed = int(torch.initial_seed()) if input_seed is None else int(input_seed)
        self.input_bank = build_decode_input_bank(
            buckets=BUCKETS,
            hidden=self.hidden,
            device=DEVICE,
            dtype=self._vllm_kernel.key_cache.dtype,
            seed=setup_seed,
        )
        self._seq_lens_profiles: Dict[Tuple[int, int], torch.Tensor] = {}
        self._trace_schedule: list[Tuple[int, BucketWorkspace, int, Optional[torch.Tensor]]] = []
        self._verification_seq_lens: list[torch.Tensor] = []
        self._last_logits: list[Optional[torch.Tensor]] = [None] * len(self.trace)
        self._prepare_trace_schedule()

    def _resolve_vllm_kernel(self):
        if getattr(self.decode_kernel, "backend", None) != "vllm":
            return None
        kernel = getattr(self.decode_kernel, "fn", None)
        if kernel is None:
            raise RuntimeError("vLLM decode kernel missing 'fn' implementation")
        if not hasattr(kernel, "seq_lens") or not hasattr(kernel, "block_size"):
            raise RuntimeError("vLLM decode kernel missing required 'seq_lens'/'block_size' attributes")
        return kernel

    def workspace_for(self, bucket: int) -> BucketWorkspace:
        if bucket not in self.workspaces:
            self.workspaces[bucket] = BucketWorkspace(
                batch=bucket,
                hidden=self.hidden,
                output_slots=self._output_slots_by_bucket[bucket],
                tokens_kv=self.input_bank[bucket],
            )
        return self.workspaces[bucket]

    def seq_lens_profile(self, batch_size: int, bucket: int) -> torch.Tensor:
        if self._vllm_kernel is None:
            raise RuntimeError("vLLM seq_lens profile requested without a vLLM kernel")
        key = (batch_size, bucket)
        profile = self._seq_lens_profiles.get(key)
        if profile is None:
            seq_lens = self._vllm_kernel.seq_lens
            profile = torch.empty(bucket, device=seq_lens.device, dtype=seq_lens.dtype)
            profile[:batch_size].fill_(self._vllm_kernel.block_size)
            if bucket > batch_size:
                profile[batch_size:bucket].zero_()
            self._seq_lens_profiles[key] = profile
        return profile

    def _prepare_trace_schedule(self) -> None:
        self._trace_schedule = []
        self._verification_seq_lens = []
        next_output_slot: Dict[int, int] = {}
        for batch_size in self.trace:
            bucket = pick_bucket(batch_size)
            workspace = self.workspace_for(bucket)
            output_slot = next_output_slot.get(bucket, 0)
            next_output_slot[bucket] = output_slot + 1
            seq_lens_profile = (
                self.seq_lens_profile(batch_size, bucket)
                if self._vllm_kernel is not None
                else None
            )
            self._trace_schedule.append((batch_size, workspace, output_slot, seq_lens_profile))
            if seq_lens_profile is None:
                raise RuntimeError("vLLM seq_lens profile missing from trace schedule")
            self._verification_seq_lens.append(seq_lens_profile)

    def run(self) -> DecodeMetrics:
        metrics = DecodeMetrics()
        for batch_size, ws, output_slot, seq_lens_profile in self._trace_schedule:
            step_idx = metrics.steps
            ws.ensure()

            if ws.tokens is None or ws.kv is None or ws.tokens_kv is None or ws.logits is None:
                raise RuntimeError("workspace not initialized")
            if self._vllm_kernel is not None:
                if seq_lens_profile is None:
                    raise RuntimeError("vLLM seq_lens profile missing from trace schedule")
                # Mark padded rows as "inactive" by setting seq_lens=0 for them.
                # This keeps bucketed shapes stable (good for CUDA graphs / workspace reuse)
                # without paying full attention cost on dummy rows.
                seq_lens = self._vllm_kernel.seq_lens
                bucket = ws.batch
                seq_lens[:bucket].copy_(seq_lens_profile)
            output = ws.logits[output_slot]
            logits = self.decode_kernel(ws.tokens, ws.kv, None, output)
            if logits.data_ptr() != output.data_ptr():
                raise RuntimeError("decode kernel did not reuse the selected output workspace")
            self._last_logits[step_idx] = logits

            shape_key = (logits.shape[0], logits.shape[1])
            if shape_key not in self.seen_shapes:
                metrics.unique_decode_shapes += 1
                self.seen_shapes.add(shape_key)

            # Match the baseline unit: decode-output bytes produced by one replay.
            # The bucketed arm counts its physical padded output for each step.
            metrics.allocator_bytes += output.numel() * output.element_size()
            metrics.compactions += self.kv_layout.simulate_step(tokens_written=batch_size)
            metrics.tokens += batch_size
            metrics.steps += 1

        return metrics

    def poison_output_slots(self) -> None:
        """Invalidate every retained output before a measured replay."""
        for workspace in self.workspaces.values():
            workspace.ensure()
            if workspace.logits is None:
                raise RuntimeError("workspace output slots were not initialized")
            workspace.logits.fill_(float("nan"))
        self._last_logits = [None] * len(self.trace)

    def require_complete_output_slots(self) -> None:
        """Require every active row from the latest replay to be finite."""
        for step_idx, (logits, seq_lens) in enumerate(
            zip(self._last_logits, self._verification_seq_lens, strict=True)
        ):
            if logits is None:
                raise RuntimeError(f"decode step {step_idx} did not retain measured logits")
            active_logits = logits[seq_lens.ne(0)]
            if active_logits.numel() == 0 or not bool(torch.isfinite(active_logits).all().item()):
                raise RuntimeError(
                    f"decode step {step_idx} left unwritten or non-finite active logits"
                )

    def copy_active_logits(self, output: torch.Tensor) -> torch.Tensor:
        return copy_active_decode_logits(
            self._last_logits,
            self._verification_seq_lens,
            output,
        )

    def copy_active_seq_lens(self, output: torch.Tensor) -> torch.Tensor:
        return copy_active_seq_lens(self._verification_seq_lens, output)

    def verification_inputs(
        self,
        trace: torch.Tensor,
        active_seq_lens: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        return decode_verification_inputs(
            trace=trace,
            input_bank=self.input_bank,
            active_seq_lens=active_seq_lens,
            vllm_kernel=self._vllm_kernel,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bucketed decode loop with reusable workspaces.")
    parser.add_argument("--steps", type=int, default=24, help="Decode iterations to run.")
    parser.add_argument("--hidden", type=int, default=128, help="Hidden size for the mock decode op.")
    parser.add_argument("--seed", type=int, default=0, help="Seed for the ragged trace.")
    parser.add_argument("--prom-port", type=int, default=None, help="Optional Prometheus port to export metrics.")
    parser.add_argument(
        "--prom-duration",
        type=int,
        default=0,
        help="If --prom-port is set, keep the server alive this many seconds (0 = fire-and-exit).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    trace = default_trace(num_steps=args.steps, seed=args.seed)
    driver = OptimizedDecodeDriver(trace=trace, hidden=args.hidden)
    metrics = driver.run()
    backend = getattr(driver.decode_kernel, "backend", "torch")
    print(format_metrics("optimized", metrics, backend=backend))

    if args.prom_port is not None:
        export_prom_metrics("optimized", metrics, backend=backend, port=args.prom_port, duration_s=args.prom_duration)


class OptimizedVLLMDecodeGraphsBenchmark(VerificationPayloadMixin, BaseBenchmark):
    """
    Measure bucketed decode on the baseline's request trace. The driver runs
    with fixed bucket shapes, reusable complete outputs, and modeled KV compaction.
    """

    def __init__(self, steps: int = 32, hidden: int = 192, seed: int = 42) -> None:
        super().__init__()
        self.steps = steps
        self.hidden = hidden
        self.seed = seed
        self._trace: list[int] = default_trace(num_steps=self.steps, seed=self.seed)
        self._driver: Optional[OptimizedDecodeDriver] = None
        self._last_metrics: Optional[DecodeMetrics] = None
        self.output: Optional[torch.Tensor] = None
        self._output_tensor: Optional[torch.Tensor] = None
        self._trace_tensor: Optional[torch.Tensor] = None
        self._active_seq_lens_tensor: Optional[torch.Tensor] = None
        self._verification_payload = None
        self.input_jitter_bounds = {
            f"tokens_bucket_{bucket:02d}": TOKEN_JITTER_BOUNDS
            for bucket in BUCKETS
        }
        self.register_workload_metadata(requests_per_iteration=1.0)

    def get_config(self) -> BenchmarkConfig:
        return BenchmarkConfig(
            iterations=8,
            warmup=5,
            percentiles=[50, 75, 90, 99],
        )

    def setup(self) -> None:
        setup_seed = int(torch.initial_seed())
        self._driver = OptimizedDecodeDriver(
            trace=self._trace,
            hidden=self.hidden,
            input_seed=setup_seed,
        )
        dtype = next(iter(self._driver.input_bank.values())).dtype
        active_rows = int(sum(self._trace))
        self._output_tensor = torch.empty(
            active_decode_output_numel(self._trace, self.hidden),
            dtype=dtype,
            device=DEVICE,
        )
        self._trace_tensor = torch.tensor(self._trace, device=DEVICE)
        self._active_seq_lens_tensor = torch.empty(
            active_rows,
            dtype=torch.int32,
            device=DEVICE,
        )

    def benchmark_fn(self) -> None:
        if self._driver is None:
            raise RuntimeError("FAIL FAST: optimized decode driver not initialized")
        self._last_metrics = self._driver.run()

    def prepare_timed_iteration(self) -> None:
        if self._driver is None:
            raise RuntimeError("setup() must initialize the optimized decode driver")
        self._last_metrics = None
        self._driver.poison_output_slots()

    def finalize_iteration_metrics(self) -> None:
        if self._last_metrics is None or self._driver is None:
            raise RuntimeError("the measured optimized decode replay did not complete")
        self._driver.require_complete_output_slots()

    def capture_verification_payload(self) -> None:
        if self._last_metrics is None:
            raise RuntimeError("benchmark_fn() must run before capture_verification_payload()")
        if self._driver is None:
            raise RuntimeError("setup() must initialize the optimized decode driver")
        if (
            self._output_tensor is None
            or self._trace_tensor is None
            or self._active_seq_lens_tensor is None
        ):
            raise RuntimeError("setup() must initialize verification tensors")
        self._driver.require_complete_output_slots()
        self._driver.copy_active_logits(self._output_tensor)
        self._driver.copy_active_seq_lens(self._active_seq_lens_tensor)
        self.output = self._output_tensor
        self._set_verification_payload(
            inputs=self._driver.verification_inputs(
                self._trace_tensor,
                self._active_seq_lens_tensor,
            ),
            output=self.output,
            batch_size=int(sum(self._trace)),
            parameter_count=0,
            precision_flags={"fp16": True, "bf16": False, "fp8": False, "tf32": False},
            output_tolerance=(0.0, 0.0),
        )

    def teardown(self) -> None:
        super().teardown()
        self._driver = None
        self._output_tensor = None
        self._trace_tensor = None
        self._active_seq_lens_tensor = None

    def get_custom_metrics(self) -> Optional[Dict[str, float]]:
        if self._last_metrics is None:
            return None
        return {
            "vllm_decode_graphs.steps": float(self._last_metrics.steps),
            "vllm_decode_graphs.tokens": float(self._last_metrics.tokens),
            "vllm_decode_graphs.unique_decode_shapes": float(self._last_metrics.unique_decode_shapes),
            "vllm_decode_graphs.modeled_allocator_mb": float(self._last_metrics.allocator_bytes) / (1024 * 1024),
            "vllm_decode_graphs.modeled_compactions": float(self._last_metrics.compactions),
        }


def get_benchmark() -> BaseBenchmark:
    return OptimizedVLLMDecodeGraphsBenchmark()
