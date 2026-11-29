"""Python harness wrapper for optimized_cutlass_gemm_fp4_all_concepts.cu."""

from __future__ import annotations
from typing import Optional

from pathlib import Path

from ch09.native_gemm_workload import (
    leaderboard_shape_params,
    packed_nvfp4_capture_spec,
    register_reported_gemm_workload,
)
from core.harness.benchmark_harness import BaseBenchmark, ExecutionMode
from core.benchmark.cuda_binary_benchmark import CudaBinaryBenchmark


class OptimizedCutlassGemmFp4AllConceptsBenchmark(CudaBinaryBenchmark):
    """Wraps the optimized CUDA binary."""

    def __init__(self) -> None:
        chapter_dir = Path(__file__).parent
        shapes = ((128, 7168, 16384), (128, 4096, 7168), (128, 7168, 2048))
        super().__init__(
            chapter_dir=chapter_dir,
            binary_name="optimized_cutlass_gemm_fp4_all_concepts",
            friendly_name="Optimized Cutlass Gemm Fp4 All Concepts",
            iterations=1,
            warmup=5,
            timeout_seconds=180,
            time_regex=r"(?m)^TIME_MS: ([0-9.eE+-]+)$",
            workload_params={
                **leaderboard_shape_params(shapes),
                "kIterations": 50,
                "dtype": "nvfp4",
            },
            capture_spec=packed_nvfp4_capture_spec(shapes),
        )
        register_reported_gemm_workload(self, shapes=shapes)

    def get_custom_metrics(self) -> Optional[dict]:
        return None

    def get_config(self):
        config = super().get_config()
        # Match the baseline portable request. Subprocess runs historically hit
        # intermittent BrokenPipe failures when stdout was detached. Strict
        # chapter runs override this request and use subprocess isolation.
        config.use_subprocess = False
        config.execution_mode = ExecutionMode.THREAD
        # Keep NCU capture overhead low and stable for schedule comparisons.
        config.ncu_metric_set = "minimal"
        config.ncu_replay_mode = "kernel"
        config.ncu_replay_mode_override = True
        config._sync_execution_mode()
        return config


def get_benchmark() -> BaseBenchmark:
    return OptimizedCutlassGemmFp4AllConceptsBenchmark()


