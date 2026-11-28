"""Baseline FlashAttention-style micro-pipeline with blocking copies."""

from __future__ import annotations
from typing import Optional

from pathlib import Path

from core.harness.benchmark_harness import BaseBenchmark
from core.benchmark.cuda_binary_benchmark import (
    CudaBinaryBenchmark,
    NativeCaptureSpec,
    NativeTensorCaptureSpec,
)
from core.benchmark.verification import simple_signature


class BaselineFlashAttnTmaMicroPipelineBenchmark(CudaBinaryBenchmark):
    """Runs the baseline flash-attn micro-pipeline (no async copies/TMA)."""

    def __init__(self) -> None:
        chapter_dir = Path(__file__).parent
        super().__init__(
            chapter_dir=chapter_dir,
            binary_name="baseline_flash_attn_tma_micro_pipeline",
            friendly_name="Baseline Flash Attn Tma Micro Pipeline",
            iterations=1,
            warmup=5,
            timeout_seconds=120,
            run_args=(),
            # Require pipeline-capable/TMA GPUs to keep A/B runs aligned; SKIP otherwise.
            requires_pipeline_api=True,
            workload_params={
                "batch_size": 4096,
                "dtype": "float32",
                "seq_len": 4096,
                "d_head": 64,
                "tile_kv": 32,
                "threads": 128,
                "timed_iterations": 10,
            },
            capture_spec=NativeCaptureSpec(
                inputs=(
                    NativeTensorCaptureSpec("q", "float32", (4096, 64)),
                    NativeTensorCaptureSpec("k", "float32", (4096, 64)),
                    NativeTensorCaptureSpec("v", "float32", (4096, 64)),
                ),
                outputs=(NativeTensorCaptureSpec("o", "float32", (4096, 64)),),
            ),
        )
        self.register_workload_metadata(
            bytes_per_iteration=float(4 * 4096 * 64 * 4)
        )

    def get_custom_metrics(self) -> Optional[dict]:
        """Report the blocking-copy workload without fake stage timing."""
        from ch10.benchmark_metrics_common import compute_pipeline_variant_metrics

        return compute_pipeline_variant_metrics(
            self._workload_params,
            num_stages=1,
            uses_tma=False,
        )

    def get_input_signature(self) -> dict:
        """Signature for FlashAttn micro-pipeline baseline."""
        return simple_signature(
            batch_size=4096,
            dtype="float32",
            seq_len=4096,
            d_head=64,
            tile_kv=32,
            threads=128,
            timed_iterations=10,
        ).to_dict()

    def get_output_tolerance(self) -> tuple[float, float]:
        return (0.0, 0.0)

def get_benchmark() -> BaseBenchmark:
    return BaselineFlashAttnTmaMicroPipelineBenchmark()


