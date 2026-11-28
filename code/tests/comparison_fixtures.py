"""Serialized comparison receipts for CPU-only reader and policy tests."""

from hashlib import sha256

from core.benchmark.expectations import COMPARISON_VERIFICATION_VERSION, comparison_summary_evidence


def comparison_receipts() -> dict:
    return {
        "comparison_verified": True,
        "comparison_verification_version": COMPARISON_VERIFICATION_VERSION,
        "input_verification": {
            "passed": True,
            "input_values_match": True,
            "input_hashes": {"x": sha256(b"reader fixture tensor").hexdigest()},
        },
        "verification": {"passed": True, "max_diff": None},
    }


def comparison_summary(speedup: float, optimized_ms: float) -> dict:
    return comparison_summary_evidence({
        **comparison_receipts(), "speedup": speedup, "time_ms": optimized_ms,
    })
