"""Exact workload counters shared by Chapter 9 native GEMM wrappers."""

from __future__ import annotations

import math
from collections.abc import Sequence

from core.benchmark.cuda_binary_benchmark import (
    NativeCaptureSpec,
    NativeTensorCaptureSpec,
)
from core.harness.benchmark_harness import BaseBenchmark


GemmShape = tuple[int, int, int]


def _batched_shape(batch_count: int, *dimensions: int) -> tuple[int, ...]:
    if batch_count <= 0:
        raise ValueError("batch_count must be positive")
    if batch_count == 1:
        return tuple(dimensions)
    return (batch_count, *dimensions)


def dense_gemm_capture_spec(
    shape: GemmShape,
    *,
    input_dtype: str,
    output_dtype: str,
    batch_count: int = 1,
    block_scale_vector_size: int | None = None,
    channel_scale: bool = False,
) -> NativeCaptureSpec:
    """Declare complete logical inputs and output for a dense native GEMM.

    Quantized implementations may store or swizzle their operands differently.
    Their wrappers capture the common logical operand bytes before those derived
    transformations so baseline and optimized arms prove identical workloads.
    When block scales are part of the kernel input, A_scale and B_scale follow A
    and B in canonical logical row-by-reduction-block order. Any physical scale
    swizzle is reversed after timing before those bytes are written.
    """
    m, n, k = shape
    inputs = [
        NativeTensorCaptureSpec("A", input_dtype, _batched_shape(batch_count, m, k)),
        NativeTensorCaptureSpec("B", input_dtype, _batched_shape(batch_count, k, n)),
    ]
    if block_scale_vector_size is not None:
        if block_scale_vector_size <= 0 or k % block_scale_vector_size != 0:
            raise ValueError(
                "block_scale_vector_size must be positive and divide K exactly"
            )
        reduction_blocks = k // block_scale_vector_size
        inputs.extend(
            (
                NativeTensorCaptureSpec(
                    "A_scale",
                    "uint8",
                    _batched_shape(batch_count, m, reduction_blocks),
                ),
                NativeTensorCaptureSpec(
                    "B_scale",
                    "uint8",
                    _batched_shape(batch_count, n, reduction_blocks),
                ),
            )
        )
    if channel_scale:
        inputs.append(NativeTensorCaptureSpec("channel_scale", "float32", (n,)))
    return NativeCaptureSpec(
        inputs=tuple(inputs),
        outputs=(
            NativeTensorCaptureSpec(
                "C",
                output_dtype,
                _batched_shape(batch_count, m, n),
            ),
        ),
    )


def packed_nvfp4_capture_spec(
    shapes: Sequence[GemmShape],
    *,
    output_dtype: str = "float16",
    channel_scale: bool = False,
    scale_vector_size: int = 16,
) -> NativeCaptureSpec:
    """Declare packed NVFP4 data, block scales, and complete outputs.

    SFA and SFB are flat vectors in CUTLASS ``filter_zeros`` storage order.
    Keeping that order explicit avoids describing the SM100 blocked layout as
    row-major while still preserving every byte consumed by the timed GEMM.
    """
    if scale_vector_size <= 0:
        raise ValueError("scale_vector_size must be positive")
    inputs: list[NativeTensorCaptureSpec] = []
    outputs: list[NativeTensorCaptureSpec] = []
    for index, (m, n, k) in enumerate(shapes):
        if k % 2 != 0 or k % scale_vector_size != 0:
            raise ValueError(
                "Packed NVFP4 capture requires K divisible by both 2 and "
                f"scale_vector_size={scale_vector_size}, got {k}"
            )
        inputs.extend(
            (
                NativeTensorCaptureSpec(f"A{index}", "uint8", (m, k // 2)),
                NativeTensorCaptureSpec(f"B{index}", "uint8", (n, k // 2)),
                NativeTensorCaptureSpec(
                    f"SFA{index}", "uint8", (m * k // scale_vector_size,)
                ),
                NativeTensorCaptureSpec(
                    f"SFB{index}", "uint8", (n * k // scale_vector_size,)
                ),
            )
        )
        outputs.append(NativeTensorCaptureSpec(f"C{index}", output_dtype, (m, n)))
    if channel_scale:
        if len(shapes) != 1:
            raise ValueError("Per-channel capture currently supports one GEMM shape")
        inputs.append(
            NativeTensorCaptureSpec("channel_scale", "float32", (shapes[0][1],))
        )
    return NativeCaptureSpec(inputs=tuple(inputs), outputs=tuple(outputs))


def gemm_flops(shape: GemmShape, *, post_ops_per_output: int = 0) -> int:
    """Count one GEMM and any timed elementwise output operations."""
    m, n, k = shape
    return 2 * m * n * k + post_ops_per_output * m * n


def register_reported_gemm_workload(
    benchmark: BaseBenchmark,
    *,
    shapes: Sequence[GemmShape],
    post_ops_per_output: int = 0,
) -> float:
    """Register work represented by the binary's final reported time.

    Single-shape binaries report average time per GEMM. Leaderboard binaries
    report a geometric mean over shapes, so their operation count uses the same
    geometric aggregation. Internal timing repetitions do not multiply either
    counter because each binary divides them out before printing its time.
    """
    if not shapes:
        raise ValueError("At least one GEMM shape is required")
    operation_counts = [
        gemm_flops(shape, post_ops_per_output=post_ops_per_output)
        for shape in shapes
    ]
    if len(operation_counts) == 1:
        reported_operations = float(operation_counts[0])
    else:
        reported_operations = math.exp(
            sum(math.log(float(count)) for count in operation_counts)
            / len(operation_counts)
        )
    benchmark.register_workload_metadata(
        custom_units_per_iteration=reported_operations,
        custom_unit_name="FLOPs",
    )
    return reported_operations


def leaderboard_shape_params(shapes: Sequence[GemmShape]) -> dict[str, int]:
    """Describe every shape that contributes to a leaderboard geomean."""
    params: dict[str, int] = {"shape_count": len(shapes)}
    for index, (m, n, k) in enumerate(shapes):
        params[f"shape_{index}_M"] = m
        params[f"shape_{index}_N"] = n
        params[f"shape_{index}_K"] = k
    return params
