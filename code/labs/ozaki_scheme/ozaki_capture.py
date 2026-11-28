"""Measured array capture and the declared Ozaki output bound."""

import math
import re

from core.benchmark.cuda_binary_benchmark import NativeCaptureSpec, NativeTensorCaptureSpec


def capture_spec(shape: tuple[int, int, int]) -> NativeCaptureSpec:
    m, n, k = shape
    return NativeCaptureSpec(
        inputs=(
            NativeTensorCaptureSpec("A", "float64", (m, k)),
            NativeTensorCaptureSpec("B", "float64", (k, n)),
        ),
        outputs=(NativeTensorCaptureSpec("C", "float64", (m, n)),),
    )


def measured_output_tolerance(stdout: str | None, normalized_limit: float) -> tuple[float, float]:
    if not normalized_limit:
        return (0.0, 0.0)
    references = re.findall(r"(?m)^REFERENCE_MAX_ABS: ([0-9.eE+-]+)$", stdout or "")
    if len(references) != 1:
        raise RuntimeError("Ozaki verification requires the measured native reference scale")
    reference_scale = float(references[0])
    if not math.isfinite(reference_scale) or reference_scale < 0:
        raise ValueError("Ozaki reference scale must be finite and nonnegative")
    return (0.0, normalized_limit * reference_scale)
