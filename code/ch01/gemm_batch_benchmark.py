"""Shared workload for individual, pointer-batched, and strided GEMMs."""

from core.benchmark.cuda_binary_benchmark import NativeCaptureSpec, NativeTensorCaptureSpec

_ROWS, _COLUMNS, _INNER = 32, 256, 256
_BATCHES = 40

GEMM_BATCH_PARAMS = {
    "M": _ROWS,
    "N": _COLUMNS,
    "K": _INNER,
    "batch_count": _BATCHES,
    "timed_iterations": 100,
    "dtype": "float32",
}
GEMM_BATCH_CAPTURE = NativeCaptureSpec(
    inputs=(
        NativeTensorCaptureSpec("A", "float32", (_BATCHES, _ROWS, _INNER)),
        NativeTensorCaptureSpec("B", "float32", (_BATCHES, _INNER, _COLUMNS)),
    ),
    outputs=(NativeTensorCaptureSpec("C", "float32", (_BATCHES, _ROWS, _COLUMNS)),),
)
GEMM_BATCH_BYTES = (_ROWS * _INNER + _INNER * _COLUMNS + _ROWS * _COLUMNS) * 4 * _BATCHES
