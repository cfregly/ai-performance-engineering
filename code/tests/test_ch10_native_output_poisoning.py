"""Regressions for native output provenance after warmup."""

from __future__ import annotations

from pathlib import Path

import pytest


CODE_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "relative_path",
    (
        "ch10/baseline_pipeline_3stage.cu",
        "ch10/optimized_pipeline_3stage.cu",
    ),
)
def test_pipeline_capture_poison_occurs_after_warmup_and_before_timing(
    relative_path: str,
) -> None:
    source = (CODE_ROOT / relative_path).read_text(encoding="utf-8")
    warmup_end = source.index("CUDA_CHECK(cudaDeviceSynchronize());", source.index("// Warmup"))
    capture_guard = source.index("if (aisp_capture::enabled())", warmup_end)
    poison = source.index("CUDA_CHECK(cudaMemset(d_output, 0xff, N * sizeof(float)));", capture_guard)
    timing_start = source.index("CUDA_CHECK(cudaEventRecord(start));", poison)
    capture_write = source.index('aisp_capture::write_host_tensor(\n        "output"', timing_start)

    assert warmup_end < capture_guard < poison < timing_start < capture_write


def test_cluster_capture_poison_and_baseline_reset_prove_timed_writes() -> None:
    optimized = (CODE_ROOT / "ch10" / "optimized_cluster_group.cu").read_text(
        encoding="utf-8"
    )
    warmup_end = optimized.index(
        "CUDA_CHECK(cudaDeviceSynchronize());",
        optimized.index("CUDA_CHECK(cudaLaunchKernelExC(&config"),
    )
    capture_guard = optimized.index("if (aisp_capture::enabled())", warmup_end)
    poison_sum = optimized.index("CUDA_CHECK(cudaMemset(d_sum, 0xff, result_bytes));", capture_guard)
    poison_squares = optimized.index("CUDA_CHECK(cudaMemset(d_sq, 0xff, result_bytes));", poison_sum)
    timing_start = optimized.index("CUDA_CHECK(cudaEventRecord(start));", poison_squares)
    capture_write = optimized.index('"output", "chunk_sums"', timing_start)
    assert warmup_end < capture_guard < poison_sum < poison_squares < timing_start < capture_write

    baseline = (CODE_ROOT / "ch10" / "baseline_cluster_group.cu").read_text(
        encoding="utf-8"
    )
    timing_start = baseline.index("CUDA_CHECK(cudaEventRecord(start));")
    timing_stop = baseline.index("CUDA_CHECK(cudaEventRecord(stop));", timing_start)
    timed_loop = baseline[timing_start:timing_stop]
    assert "CUDA_CHECK(cudaMemsetAsync(d_sum, 0, result_bytes));" in timed_loop
    assert "CUDA_CHECK(cudaMemsetAsync(d_sq, 0, result_bytes));" in timed_loop
    assert timed_loop.index("cudaMemsetAsync(d_sum") < timed_loop.index(
        "baseline_atomic_kernel<<<grid, block>>>"
    )
