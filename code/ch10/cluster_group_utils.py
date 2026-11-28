"""Shared helpers for thread block cluster benchmarks."""

from __future__ import annotations

from core.benchmark.skip_reason import extract_benchmark_skip_reason, has_benchmark_failure_marker
from core.harness.hardware_capabilities import detect_capabilities


def should_skip_cluster_error(message: str) -> bool:
    """Recognize an explicit capability skip in the primary diagnostic."""
    lines = message.splitlines()
    if has_benchmark_failure_marker(lines) or any(line.lstrip().startswith("ERROR:") for line in lines):
        return False
    return extract_benchmark_skip_reason((message,)) is not None


def _cluster_hint() -> str:
    cap = detect_capabilities()
    if cap is None:
        return "CUDA hardware unavailable."
    if cap.cluster.has_dsmem:
        return (
            "Cluster launch failed despite DSMEM support; inspect driver logs or "
            "rerun under compute-sanitizer for more detail."
        )
    hint = cap.cluster.notes or "Upgrade to a CUDA/driver release that enables DSMEM on this architecture."
    return f"{cap.device_name} disables DSMEM ({hint})"


def raise_cluster_skip(message: str) -> None:
    """Raise a standardized SKIPPED RuntimeError when cluster launch is unsupported."""
    if should_skip_cluster_error(message):
        raise RuntimeError(
            f"SKIPPED: Thread block clusters unavailable on this driver/CUDA build. {_cluster_hint()}"
        ) from None
