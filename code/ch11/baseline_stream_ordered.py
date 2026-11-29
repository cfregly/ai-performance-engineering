"""baseline_stream_ordered.py - cudaMalloc baseline for stream-ordered allocators.

This benchmark measures the cost of repeated device allocations inside a
multi-stream workload using the default (synchronizing) allocator path.
"""

from __future__ import annotations

from typing import Optional

import torch

from core.benchmark.verification_mixin import VerificationPayloadMixin
from core.harness.benchmark_harness import BaseBenchmark, BenchmarkConfig
from core.profiling.nvtx_helper import canonicalize_nvtx_name
from core.profiling.stream_ordered import load_stream_ordered_module


class BaselineStreamOrderedBenchmark(VerificationPayloadMixin, BaseBenchmark):
    """Baseline: cudaMalloc / cudaFree inside a multi-stream loop."""

    # The extension initializes its own fixed input pattern. Its captured
    # result depends only on elements and inner_iterations, not on RNG state.
    _is_deterministic = True

    def __init__(self) -> None:
        super().__init__()
        # Keep buffers small so allocator overhead dominates.
        self.elements = 1 << 12  # 4,096 floats (~16KB) per stream buffer
        # Many alloc/free cycles to amplify stream-ordered allocator benefit.
        # Increased from 200 to 500 to better demonstrate the speedup from
        # avoiding global synchronization in cudaMalloc/cudaFree.
        self.inner_iterations = 500
        self.profile_inner_iterations = 8
        self.num_streams = 8
        self.output: Optional[torch.Tensor] = None
        self._last_inner_iterations = self.inner_iterations
        self._active_inner_iterations_count = self.inner_iterations
        self._elements_tensor = torch.tensor([self.elements], dtype=torch.int64)
        self._inner_iterations_tensor = torch.empty((1,), dtype=torch.int64)
        self._inner_iterations_tensor[0] = self.inner_iterations
        self._workspace = None
        # Application replay is not stable for this allocator-heavy profile on NCU.
        self.preferred_ncu_replay_mode = "kernel"
        self.preferred_ncu_metric_set = "minimal"
        self._register_active_workload()

    def _register_active_workload(self) -> None:
        requests = float(self._active_inner_iterations_count)
        bytes_per_request = self.num_streams * self.elements * 4 * 2
        self.register_workload_metadata(
            bytes_per_iteration=bytes_per_request * requests,
            requests_per_iteration=requests,
        )

    def _active_inner_iterations(self) -> int:
        config = getattr(self, "_config", None)
        if config is not None and bool(getattr(config, "enable_profiling", False)):
            return self.profile_inner_iterations
        return self.inner_iterations

    def setup(self) -> None:
        self._active_inner_iterations_count = self._active_inner_iterations()
        self._register_active_workload()
        if self._active_inner_iterations_count != self.inner_iterations:
            print(
                f"Stream-ordered allocator profile covers {self._active_inner_iterations_count} allocation cycles "
                f"per sample. Unprofiled timing uses {self.inner_iterations}.",
                flush=True,
            )
        module = load_stream_ordered_module()
        with torch.cuda.device(self.device):
            self._workspace = module.AllocationWorkspace(self.elements, stream_ordered=False)
            self._workspace.run(1)
        self._elements_tensor[0] = self.elements
        self.prepare_timed_iteration()

    def prepare_timed_iteration(self) -> None:
        if self._workspace is None:
            raise RuntimeError("Stream-ordered allocator workspace not initialized")
        self.output = None
        self._workspace.poison_output()

    def benchmark_fn(self) -> None:
        if self._workspace is None:
            raise RuntimeError("Stream-ordered allocator workspace not initialized")
        inner_iterations = self._active_inner_iterations_count
        with torch.inference_mode(), self._nvtx_range("stream_ordered_baseline"):
            self.output = self._workspace.run(inner_iterations)
        if self.output is None:
            raise RuntimeError("benchmark_fn() must produce output for verification")
        self._last_inner_iterations = inner_iterations
        self._inner_iterations_tensor[0] = inner_iterations

    def finalize_iteration_metrics(self) -> None:
        error = self.validate_result()
        if error is not None:
            raise RuntimeError(error)

    def capture_verification_payload(self) -> None:
        if self.output is None or self._workspace is None:
            raise RuntimeError("benchmark_fn() must run before capture_verification_payload()")
        self.finalize_iteration_metrics()
        self._set_verification_payload(
            inputs={
                "input": self._workspace.initial_input(),
                "elements": self._elements_tensor,
                "inner_iterations": self._inner_iterations_tensor,
            },
            output=self.output,
            batch_size=int(self._last_inner_iterations),
            precision_flags={"fp16": False, "bf16": False, "fp8": False, "tf32": False},
            output_tolerance=(0.0, 0.0),
        )

    def get_config(self) -> BenchmarkConfig:
        return BenchmarkConfig(
            iterations=10,
            warmup=5,
            ncu_replay_mode=self.preferred_ncu_replay_mode,
            ncu_metric_set=self.preferred_ncu_metric_set,
            nsys_nvtx_include=[canonicalize_nvtx_name("stream_ordered_baseline")],
        )

    def get_custom_metrics(self) -> dict[str, float]:
        return {"stream_ordered.allocation_cycles_per_sample": float(self._last_inner_iterations)}

    def validate_result(self) -> Optional[str]:
        if self.output is None:
            return "Timed stream-ordered workload did not produce output"
        if self.output.shape != (self.num_streams, self.elements):
            return "Timed stream-ordered workload did not return every stream buffer"
        if not torch.isfinite(self.output).all():
            return "Timed stream-ordered workload left unwritten or non-finite output values"
        return None

    def teardown(self) -> None:
        self.output = None
        self._workspace = None
        super().teardown()


def get_benchmark() -> BaseBenchmark:
    return BaselineStreamOrderedBenchmark()
