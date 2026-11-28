"""Python harness wrapper for optimized_dsmem_reduction.cu - Cross-CTA Reduction via DSMEM."""

from __future__ import annotations
from typing import Optional

from pathlib import Path
from core.harness.benchmark_harness import BaseBenchmark, BenchmarkConfig
from core.benchmark.cuda_binary_benchmark import (
    CudaBinaryBenchmark,
    NativeCaptureSpec,
    NativeTensorCaptureSpec,
)
from core.benchmark.verification import simple_signature
class OptimizedDSMEMReductionBenchmark(CudaBinaryBenchmark):
    """Wraps the DSMEM cluster reduction kernel for cross-CTA aggregation."""

    def __init__(self) -> None:
        chapter_dir = Path(__file__).parent
        workload_n = 64 * 1024 * 1024
        super().__init__(
            chapter_dir=chapter_dir,
            binary_name="optimized_dsmem_reduction",
            friendly_name="Optimized Dsmem Reduction",
            iterations=3,
            warmup=5,
            run_args=("--dsmem-only",),
            # Full deep-dive instrumentation can slow the standalone CUDA binary
            # enough that the default subprocess budget becomes a false failure.
            timeout_seconds=600,
            time_regex=(
                r"(?m)^AISP_DSMEM_OPTIMIZED_TIME_MS: ([0-9]+\.[0-9]{9})$"
            ),
            workload_params={
                "batch_size": 1,
                "dtype": "float32",
                "N": workload_n,
                "cluster_size": 4,
                "block_elems": 4096,
                "timed_iterations": 50,
            },
            capture_spec=NativeCaptureSpec(
                inputs=(NativeTensorCaptureSpec("input", "float32", (workload_n,)),),
                outputs=(NativeTensorCaptureSpec("cluster_sums", "float32", (4096,)),),
            ),
        )
        self.register_workload_metadata(
            bytes_per_iteration=float((workload_n + 4096) * 4)
        )

    def get_custom_metrics(self) -> Optional[dict]:
        """Report the reduction workload without fake pipeline timing."""
        from ch10.benchmark_metrics_common import compute_workload_param_metrics

        metrics = compute_workload_param_metrics(self._workload_params)
        metrics["reduction.uses_dsmem"] = 1.0
        metrics["reduction.cluster_size"] = float(self._workload_params["cluster_size"])
        return metrics

    def get_input_signature(self) -> dict:
        """Signature for DSMEM cluster reduction."""
        return simple_signature(
            batch_size=1,
            dtype="float32",
            N=64 * 1024 * 1024,
            cluster_size=4,
            block_elems=4096,
            timed_iterations=50,
        ).to_dict()

    def get_output_tolerance(self) -> tuple[float, float]:
        return (0.0, 0.0)

    def get_config(self) -> BenchmarkConfig:
        config = super().get_config()
        # This standalone CUDA binary does not benefit from full library tracing,
        # and deep-dive NSYS captures are more reliable with the light preset.
        config.nsys_timeout_seconds = 300
        config.nsys_preset_override = "light"
        config.profiling_warmup = 0
        config.profiling_iterations = 1
        config.profile_env_overrides = {
            "AISP_CUDA_BINARY_PROFILE_WARMUP": "0",
            "AISP_CUDA_BINARY_PROFILE_ITERATIONS": "1",
        }
        return config
def get_benchmark() -> BaseBenchmark:
    """Factory for discover_benchmarks()."""
    return OptimizedDSMEMReductionBenchmark()
