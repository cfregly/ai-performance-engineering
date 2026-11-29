"""Decode ragged batches with eager outputs and modeled output and KV counters."""

from __future__ import annotations

import argparse
import os
import random
import sys
import threading
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

# Workaround for importlib.util.spec_from_file_location loading:
# Register this module in sys.modules so @dataclass works correctly
if __name__ not in sys.modules:
    sys.modules[__name__] = sys.modules.get(__name__, type(sys)(__name__))

from dataclasses import dataclass

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent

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

# Defer decode_kernels import so the harness can load this module while still
# surfacing dependency failures as explicit FAIL FAST errors.
DECODE_KERNEL_AVAILABLE = False
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
build_decode_kernel = None
KV_BLOCK_CAPACITIES = (64, 96, 128, 192)
try:
    from ch18.decode_kernels import DEVICE as _DEV  # noqa: E402
    from ch18.decode_kernels import build_decode_kernel as _build  # noqa: E402
    DEVICE = _DEV
    build_decode_kernel = _build
    DECODE_KERNEL_AVAILABLE = True
except ImportError:
    pass


def default_trace(num_steps: int = 24, seed: int = 0) -> List[int]:
    """Generate a ragged decode schedule to mimic continuous batching."""
    rng = random.Random(seed)
    candidates = (3, 5, 7, 9, 12, 15, 18, 24, 28)
    return [rng.choice(candidates) for _ in range(num_steps)]


@dataclass
class KVBlock:
    capacity: int
    used: int = 0

    @property
    def free(self) -> int:
        return max(0, self.capacity - self.used)

    def fill(self, tokens: int) -> None:
        self.used = min(self.capacity, self.used + tokens)

    def compact(self) -> None:
        self.used = 0


class NaiveKVLayout:
    """Track eager compaction state without adding synthetic GPU work."""

    def __init__(self, blocks: Sequence[int] = KV_BLOCK_CAPACITIES) -> None:
        self.blocks: List[KVBlock] = [KVBlock(b) for b in blocks]

    def simulate_step(self, tokens_written: int) -> int:
        """Advance the counter model and compact every block eagerly."""
        compactions = 0
        for block in self.blocks:
            block.fill(tokens_written)
            block.compact()
            compactions += 1
        return compactions


@dataclass
class DecodeMetrics:
    steps: int = 0
    tokens: int = 0
    unique_decode_shapes: int = 0
    # Physical decode-output tensor footprint presented in one replay.
    output_bytes: int = 0
    compactions: int = 0


class BaselineDecodeDriver:
    """
    Decode loop without buckets or preallocation.

    Each step allocates a new output and advances the modeled KV compaction count.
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
        self.decode_kernel = build_decode_kernel(
            hidden=self.hidden,
            max_batch=max(DECODE_BUCKETS),
        )
        dtype = torch.float16 if getattr(self.decode_kernel, "backend", "") == "vllm" else torch.float32
        self._vllm_kernel = getattr(self.decode_kernel, "fn", None)
        if getattr(self.decode_kernel, "backend", None) != "vllm" or self._vllm_kernel is None:
            raise RuntimeError("FAIL FAST: baseline decode driver requires the vLLM kernel")
        self.kv_layout = NaiveKVLayout()
        self.seen_shapes: set[Tuple[int, int]] = set()
        setup_seed = int(torch.initial_seed()) if input_seed is None else int(input_seed)
        self.input_bank = build_decode_input_bank(
            buckets=DECODE_BUCKETS,
            hidden=self.hidden,
            device=DEVICE,
            dtype=dtype,
            seed=setup_seed,
        )
        self._trace_schedule: list[tuple[int, torch.Tensor, torch.Tensor]] = []
        self._seq_lens_profiles: list[torch.Tensor] = []
        for batch_size in self.trace:
            bucket = pick_decode_bucket(batch_size)
            tokens_kv = self.input_bank[bucket]
            self._trace_schedule.append(
                (batch_size, tokens_kv[0, :batch_size], tokens_kv[1, :batch_size])
            )
            self._seq_lens_profiles.append(self._vllm_kernel.seq_lens[:batch_size])
        self._last_logits: list[Optional[torch.Tensor]] = [None] * len(self.trace)
        self._poisoned_output_bytes: dict[int, int] | None = None

    def run(self) -> DecodeMetrics:
        metrics = DecodeMetrics()
        for step_idx, (batch_size, tokens, kv) in enumerate(self._trace_schedule):
            # Release this step's previous result before the kernel allocates its
            # replacement. This retains the complete last run without changing
            # steady-state allocator reuse in the measured loop.
            self._last_logits[step_idx] = None
            logits = self.decode_kernel(tokens, kv, None)
            self._last_logits[step_idx] = logits

            shape_key = (logits.shape[0], logits.shape[1])
            if shape_key not in self.seen_shapes:
                metrics.unique_decode_shapes += 1
                self.seen_shapes.add(shape_key)

            metrics.output_bytes += logits.numel() * logits.element_size()
            metrics.compactions += self.kv_layout.simulate_step(tokens_written=batch_size)
            metrics.tokens += batch_size
            metrics.steps += 1

        return metrics

    def poison_output_slots(self) -> None:
        """Poison every retained ragged output before the next timed replay."""
        if any(logits is None for logits in self._last_logits):
            raise RuntimeError(
                "baseline output freshness requires one complete warmup replay"
            )
        poisoned_bytes: dict[int, int] = {}
        for logits in self._last_logits:
            if logits is None:  # Guarded above. Keeps the type narrowing local.
                raise AssertionError("unreachable missing baseline output")
            if not logits.is_contiguous():
                raise RuntimeError("baseline output freshness requires contiguous logits")
            logits.fill_(float("nan"))
            poisoned_bytes[logits.data_ptr()] = logits.nbytes
        if len(poisoned_bytes) != len(self._last_logits):
            raise RuntimeError("baseline warmup outputs unexpectedly alias storage")
        self._poisoned_output_bytes = poisoned_bytes

    def require_complete_output_slots(self) -> None:
        """Require each measured span to be poisoned first and finite after replay."""
        if self._poisoned_output_bytes is None:
            raise RuntimeError("baseline output storage was not poisoned before measurement")
        for step_idx, (logits, seq_lens) in enumerate(
            zip(self._last_logits, self._seq_lens_profiles, strict=True)
        ):
            if logits is None:
                raise RuntimeError(f"decode step {step_idx} did not retain measured logits")
            previous_bytes = self._poisoned_output_bytes.get(logits.data_ptr(), 0)
            if not logits.is_contiguous() or logits.nbytes > previous_bytes:
                raise RuntimeError(
                    f"decode step {step_idx} used unpoisoned output storage"
                )
            active_logits = logits[seq_lens.ne(0)]
            if active_logits.numel() == 0 or not bool(torch.isfinite(active_logits).all().item()):
                raise RuntimeError(
                    f"decode step {step_idx} left unwritten or non-finite active logits"
                )

    def copy_active_logits(self, output: torch.Tensor) -> torch.Tensor:
        return copy_active_decode_logits(self._last_logits, self._seq_lens_profiles, output)

    def copy_active_seq_lens(self, output: torch.Tensor) -> torch.Tensor:
        return copy_active_seq_lens(self._seq_lens_profiles, output)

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


def format_metrics(label: str, metrics: DecodeMetrics, backend: str = "torch") -> str:
    output_mib = metrics.output_bytes / (1024 * 1024)
    return (
        f"[{label}] backend={backend}, steps={metrics.steps}, tokens={metrics.tokens}, "
        f"new_decode_shapes={metrics.unique_decode_shapes}, modeled_output_mib={output_mib:.1f}, "
        f"modeled_compactions={metrics.compactions}"
    )


def export_prom_metrics(
    label: str,
    metrics: DecodeMetrics,
    backend: str,
    port: int,
    duration_s: int,
) -> None:
    """Expose decode-driver output-footprint and compaction counters."""
    try:
        from prometheus_client import Counter, Gauge, start_http_server
    except Exception as exc:  # pragma: no cover - optional dependency
        print(f"[warn] prometheus_client unavailable, skipping export: {exc}")
        return

    unique_decode_shapes = Counter(
        "vllm:decode_unique_decode_shapes_total",
        "Number of decode output shapes first encountered by the demo driver.",
        ["variant", "backend"],
    )
    modeled_output_bytes = Gauge(
        "vllm:decode_modeled_output_bytes",
        "Physical decode-output tensor bytes presented in one replay.",
        ["variant", "backend"],
    )
    kv_compactions = Counter(
        "vllm:decode_modeled_kv_compactions_total",
        "Number of modeled KV compaction operations in the demo driver.",
        ["variant", "backend"],
    )

    start_http_server(port)
    unique_decode_shapes.labels(variant=label, backend=backend).inc(metrics.unique_decode_shapes)
    modeled_output_bytes.labels(variant=label, backend=backend).set(metrics.output_bytes)
    kv_compactions.labels(variant=label, backend=backend).inc(metrics.compactions)

    if duration_s > 0:
        print(f"[metrics] exporting on :{port} for {duration_s}s")
        threading.Event().wait(timeout=duration_s)
        print(f"[metrics] Prometheus window elapsed on :{port}")
        return

    print(f"[metrics] exported once on :{port} (process will exit)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Baseline ragged decode loop (no buckets/prealloc).")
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
    if not DECODE_KERNEL_AVAILABLE:
        raise RuntimeError(
            "FAIL FAST: vllm_decode_graphs dependencies unavailable for CLI run. "
            "Install the pinned serving stack and verify `ch18.decode_kernels` imports."
        )
    args = parse_args()
    trace = default_trace(num_steps=args.steps, seed=args.seed)
    driver = BaselineDecodeDriver(trace=trace, hidden=args.hidden)
    metrics = driver.run()
    backend = getattr(driver.decode_kernel, "backend", "torch")
    print(format_metrics("baseline", metrics, backend=backend))

    if args.prom_port is not None:
        export_prom_metrics("baseline", metrics, backend=backend, port=args.prom_port, duration_s=args.prom_duration)


class VLLMDecodeGraphsBenchmark(VerificationPayloadMixin, BaseBenchmark):
    """
    Run eager ragged vLLM decode launches under the harness. This pair does not
    capture a CUDA graph. It reports output-tensor footprint and modeled KV counts.
    """

    def __init__(self, steps: int = 32, hidden: int = 192, seed: int = 42) -> None:
        if not DECODE_KERNEL_AVAILABLE:
            raise RuntimeError(
                "FAIL FAST: vllm_decode_graphs dependencies unavailable. "
                "Install the pinned serving stack and verify `ch18.decode_kernels` imports."
            )
        super().__init__()
        self.steps = steps
        self.hidden = hidden
        self.seed = seed
        self._trace: List[int] = default_trace(num_steps=self.steps, seed=self.seed)
        self._driver: Optional[BaselineDecodeDriver] = None
        self._last_metrics: Optional[DecodeMetrics] = None
        self.output: Optional[torch.Tensor] = None
        self._output_tensor: Optional[torch.Tensor] = None
        self._trace_tensor: Optional[torch.Tensor] = None
        self._active_seq_lens_tensor: Optional[torch.Tensor] = None
        self._verification_payload = None
        self.input_jitter_bounds = {
            f"tokens_bucket_{bucket:02d}": TOKEN_JITTER_BOUNDS
            for bucket in DECODE_BUCKETS
        }
        self.register_workload_metadata(requests_per_iteration=1.0)

    def get_config(self) -> BenchmarkConfig:
        # Keep iterations modest—the kernel is compiled once and re-used.
        return BenchmarkConfig(
            iterations=8,
            warmup=5,
            percentiles=[50, 75, 90, 99],
        )

    def setup(self) -> None:
        setup_seed = int(torch.initial_seed())
        self._driver = BaselineDecodeDriver(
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
            raise RuntimeError("FAIL FAST: decode driver not initialized")
        self._last_metrics = self._driver.run()

    def prepare_timed_iteration(self) -> None:
        if self._driver is None:
            raise RuntimeError("setup() must initialize the decode driver")
        self._last_metrics = None
        self._driver.poison_output_slots()

    def finalize_iteration_metrics(self) -> None:
        if self._last_metrics is None or self._driver is None:
            raise RuntimeError("the measured baseline decode replay did not complete")
        self._driver.require_complete_output_slots()

    def capture_verification_payload(self) -> None:
        if self._last_metrics is None:
            raise RuntimeError("benchmark_fn() must run before capture_verification_payload()")
        if self._driver is None:
            raise RuntimeError("setup() must initialize the decode driver")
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
            "vllm_decode_graphs.modeled_output_mib": float(self._last_metrics.output_bytes) / (1024 * 1024),
            "vllm_decode_graphs.modeled_compactions": float(self._last_metrics.compactions),
        }


def get_benchmark() -> BaseBenchmark:
    return VLLMDecodeGraphsBenchmark()
