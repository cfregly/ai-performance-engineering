"""Fail-closed comparison of already executed benchmark pairs."""

from __future__ import annotations

import math
from typing import Any

import torch

from core.benchmark.models import BenchmarkRun
from core.benchmark.runtime_comparison import (
    ExecutedRuntimeComparisonError,
    compare_executed_runtime_provenance,
)
from core.benchmark.verification import (
    InputSignature,
    OutputToleranceMap,
    ToleranceSpec,
    coerce_input_signature,
    get_output_tolerance,
    get_output_tolerances,
    get_signature_equivalence_spec,
    output_tolerances_to_dict,
    resolve_global_output_tolerance,
    resolve_output_tolerances,
    signature_workload_dict,
)
from core.benchmark.verify_runner import VerifyRunner
from core.harness.verify_output_codec import get_captured_verify_output


class VerifiedComparisonError(RuntimeError):
    """Raised when captured verification evidence cannot admit a comparison."""

    def __init__(self, code: str, detail: str, *, evidence: Any = None) -> None:
        self.code = code
        self.detail = detail
        self.evidence = evidence
        super().__init__(f"VERIFIED COMPARISON FAILED [{code}]: {detail}")


def _positive_finite(value: object, *, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{field_name} must be numeric")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0:
        raise ValueError(f"{field_name} must be finite and positive")
    return numeric


def _nonnegative_finite(value: object, *, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{field_name} must be numeric")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0:
        raise ValueError(f"{field_name} must be finite and nonnegative")
    return numeric


def calculate_speed_metrics(
    baseline_mean_ms: float,
    optimized_mean_ms: float,
    *,
    regression_threshold_pct: float = 5.0,
) -> dict[str, Any]:
    """Calculate speedup and mathematically accurate slowdown percentage."""

    baseline_mean = _positive_finite(
        baseline_mean_ms,
        field_name="baseline_mean_ms",
    )
    optimized_mean = _positive_finite(
        optimized_mean_ms,
        field_name="optimized_mean_ms",
    )
    threshold = _nonnegative_finite(
        regression_threshold_pct,
        field_name="regression_threshold_pct",
    )

    speedup = baseline_mean / optimized_mean
    slowdown_pct = (optimized_mean / baseline_mean - 1.0) * 100.0
    is_slower = optimized_mean > baseline_mean
    return {
        "speedup": speedup,
        "regression": is_slower and slowdown_pct >= threshold,
        "regression_pct": slowdown_pct if is_slower else None,
    }


def _require_signature(benchmark: Any, *, side: str) -> InputSignature:
    getter = getattr(benchmark, "get_input_signature", None)
    if not callable(getter):
        raise VerifiedComparisonError(
            f"{side}_input_signature_missing",
            f"{side.title()} benchmark must expose get_input_signature().",
        )
    try:
        return coerce_input_signature(getter())
    except Exception as exc:
        raise VerifiedComparisonError(
            f"{side}_input_signature_invalid",
            f"{side.title()} captured input signature is unavailable or invalid: {exc}",
        ) from exc


def _compare_signatures(baseline: Any, optimized: Any) -> dict[str, Any]:
    baseline_signature = _require_signature(baseline, side="baseline")
    optimized_signature = _require_signature(optimized, side="optimized")
    try:
        baseline_equivalence = get_signature_equivalence_spec(baseline)
        optimized_equivalence = get_signature_equivalence_spec(optimized)
    except Exception as exc:
        raise VerifiedComparisonError(
            "signature_equivalence_invalid",
            f"Signature equivalence declaration is invalid: {exc}",
        ) from exc

    if baseline_equivalence != optimized_equivalence:
        raise VerifiedComparisonError(
            "signature_equivalence_mismatch",
            "Baseline and optimized signature-equivalence declarations differ.",
            evidence={
                "baseline": baseline_equivalence,
                "optimized": optimized_equivalence,
            },
        )

    baseline_workload = signature_workload_dict(
        baseline_signature,
        equivalence=baseline_equivalence,
    )
    optimized_workload = signature_workload_dict(
        optimized_signature,
        equivalence=baseline_equivalence,
    )
    if baseline_workload != optimized_workload:
        differing_fields = sorted(
            key
            for key in set(baseline_workload) | set(optimized_workload)
            if baseline_workload.get(key) != optimized_workload.get(key)
        )
        raise VerifiedComparisonError(
            "input_signature_mismatch",
            "Captured input signatures differ for fields: "
            + ", ".join(differing_fields),
            evidence={
                "baseline": baseline_workload,
                "optimized": optimized_workload,
            },
        )

    equivalence_receipt = None
    if baseline_equivalence is not None:
        equivalence_receipt = {
            "group": baseline_equivalence.group,
            "ignore_fields": list(baseline_equivalence.ignore_fields),
        }
    return {
        "passed": True,
        "baseline_signature": baseline_signature.to_dict(),
        "optimized_signature": optimized_signature.to_dict(),
        "equivalence": equivalence_receipt,
    }


def require_matching_python_inputs(baseline: Any, optimized: Any) -> dict[str, Any]:
    """Require input-value evidence from both measured Python executions."""
    hashes_by_side: dict[str, dict[str, str]] = {}
    for side, benchmark in (("baseline", baseline), ("optimized", optimized)):
        if getattr(benchmark, "parameter_signature_only", False):
            raise VerifiedComparisonError(
                "input_values_missing",
                f"{side.title()} benchmark only declares a parameter signature.",
            )
        hashes = getattr(benchmark, "_verification_input_hashes", None)
        if not isinstance(hashes, dict) or not hashes or any(
            not isinstance(name, str) or not isinstance(digest, str) or len(digest) != 64
            for name, digest in hashes.items()
        ):
            raise VerifiedComparisonError(
                "input_values_missing",
                f"{side.title()} is missing a valid measured Python input receipt.",
            )
        hashes_by_side[side] = hashes

    baseline_hashes = hashes_by_side["baseline"]
    optimized_hashes = hashes_by_side["optimized"]
    if baseline_hashes != optimized_hashes:
        mismatched_inputs = sorted(
            name for name in baseline_hashes.keys() | optimized_hashes.keys()
            if baseline_hashes.get(name) != optimized_hashes.get(name)
        )
        raise VerifiedComparisonError(
            "input_values_mismatch",
            f"Measured Python input values differ for {', '.join(mismatched_inputs)}.",
            evidence={"mismatched_inputs": mismatched_inputs},
        )
    return {"input_values_match": True, "input_hashes": dict(baseline_hashes)}


def _require_tolerance(benchmark: Any, *, side: str) -> ToleranceSpec:
    try:
        tolerance = get_output_tolerance(benchmark)
    except Exception as exc:
        raise VerifiedComparisonError(
            f"{side}_output_tolerance_invalid",
            f"{side.title()} output tolerance is unavailable or invalid: {exc}",
        ) from exc
    if tolerance is None:
        raise VerifiedComparisonError(
            f"{side}_output_tolerance_missing",
            f"{side.title()} benchmark did not provide an output tolerance.",
        )
    if tolerance.comparator_fn is not None:
        raise VerifiedComparisonError(
            f"{side}_output_tolerance_unsupported",
            "Post-timing comparison requires explicit numeric rtol/atol values.",
        )
    return tolerance


def _require_captured_output(benchmark: Any, *, side: str) -> torch.Tensor | dict[str, torch.Tensor]:
    if not any(hasattr(benchmark, attr) for attr in ("_thread_verify_output", "_subprocess_verify_output")):
        if not callable(getattr(benchmark, "get_verify_output", None)):
            raise VerifiedComparisonError(
                f"{side}_verify_output_missing",
                f"{side.title()} benchmark must expose get_verify_output().",
            )
    try:
        output = get_captured_verify_output(benchmark)
    except Exception as exc:
        raise VerifiedComparisonError(
            f"{side}_verify_output_invalid",
            f"{side.title()} captured verify output is unavailable: {exc}",
        ) from exc

    tensors: list[tuple[str, torch.Tensor]]
    if isinstance(output, torch.Tensor):
        tensors = [("output", output)]
    elif isinstance(output, dict):
        if not output:
            raise VerifiedComparisonError(
                f"{side}_verify_output_empty",
                f"{side.title()} captured verify-output dictionary is empty.",
            )
        invalid = {
            name: type(value).__name__
            for name, value in output.items()
            if not isinstance(name, str) or not name or not isinstance(value, torch.Tensor)
        }
        if invalid:
            raise VerifiedComparisonError(
                f"{side}_verify_output_invalid",
                f"{side.title()} verify-output dictionary contains invalid entries: {invalid!r}.",
            )
        tensors = list(output.items())
    else:
        raise VerifiedComparisonError(
            f"{side}_verify_output_invalid",
            f"{side.title()} get_verify_output() returned {type(output).__name__}; "
            "expected a tensor or nonempty tensor dictionary.",
        )

    empty_names = [name for name, tensor in tensors if tensor.numel() == 0]
    if empty_names:
        raise VerifiedComparisonError(
            f"{side}_verify_output_empty",
            f"{side.title()} captured verify output contains empty tensors: {empty_names!r}.",
        )
    return output


def _require_output_tolerances(
    benchmark: Any,
    *,
    side: str,
) -> OutputToleranceMap | None:
    try:
        return get_output_tolerances(benchmark)
    except Exception as exc:
        raise VerifiedComparisonError(
            f"{side}_output_tolerances_invalid",
            f"{side.title()} per-output tolerances are invalid: {exc}",
        ) from exc


def _output_names(output: torch.Tensor | dict[str, torch.Tensor]) -> set[str]:
    return {"output"} if isinstance(output, torch.Tensor) else set(output)


def require_matching_expected_zero_outputs(
    baseline: Any,
    optimized: Any,
    baseline_output: torch.Tensor | dict[str, torch.Tensor],
    optimized_output: torch.Tensor | dict[str, torch.Tensor],
) -> tuple[str, ...]:
    """Require both arms to declare the same analytically zero outputs."""
    try:
        baseline_names = VerifyRunner._expected_zero_outputs(
            baseline, {"output": baseline_output} if isinstance(baseline_output, torch.Tensor) else baseline_output
        )
        optimized_names = VerifyRunner._expected_zero_outputs(
            optimized, {"output": optimized_output} if isinstance(optimized_output, torch.Tensor) else optimized_output
        )
    except (TypeError, ValueError) as exc:
        raise VerifiedComparisonError("expected_zero_outputs_invalid", str(exc)) from exc
    if baseline_names != optimized_names:
        raise VerifiedComparisonError(
            "expected_zero_outputs_mismatch",
            "The baseline and optimized arms must declare the same expected-zero outputs",
            evidence={"baseline": baseline_names, "optimized": optimized_names},
        )
    if baseline_names and set(baseline_names) == _output_names(baseline_output):
        raise VerifiedComparisonError(
            "expected_zero_outputs_only",
            "The measured output must include evidence of work beyond the expected-zero tensors",
        )
    return baseline_names


def _compare_outputs(
    baseline: Any,
    optimized: Any,
    *,
    baseline_times_ms: list[float] | None = None,
    optimized_times_ms: list[float] | None = None,
) -> dict[str, Any]:
    baseline_tolerance = _require_tolerance(baseline, side="baseline")
    optimized_tolerance = _require_tolerance(optimized, side="optimized")
    try:
        effective_tolerance = resolve_global_output_tolerance(baseline_tolerance, optimized_tolerance)
    except ValueError as exc:
        raise VerifiedComparisonError(
            "optimized_output_tolerance_looser",
            str(exc),
            evidence={
                "baseline_tolerance": baseline_tolerance.to_dict(),
                "optimized_tolerance": optimized_tolerance.to_dict(),
            },
        ) from exc

    baseline_output = _require_captured_output(baseline, side="baseline")
    optimized_output = _require_captured_output(optimized, side="optimized")
    expected_zero_outputs = require_matching_expected_zero_outputs(
        baseline, optimized, baseline_output, optimized_output,
    )
    try:
        _, baseline_capture = VerifyRunner.get_measured_native_capture(
            baseline, baseline_output, baseline_times_ms,
        )
        _, optimized_capture = VerifyRunner.get_measured_native_capture(
            optimized, optimized_output, optimized_times_ms,
        )
        VerifyRunner.require_matching_native_inputs(baseline_capture, optimized_capture)
    except RuntimeError as exc:
        raise VerifiedComparisonError("native_capture_invalid", str(exc)) from exc
    baseline_output_tolerances = _require_output_tolerances(baseline, side="baseline")
    optimized_output_tolerances = _require_output_tolerances(optimized, side="optimized")
    try:
        output_tolerances = resolve_output_tolerances(
            baseline_output_tolerances,
            optimized_output_tolerances,
            baseline_output_names=_output_names(baseline_output),
            optimized_output_names=_output_names(optimized_output),
        )
    except (TypeError, ValueError) as exc:
        raise VerifiedComparisonError(
            "output_tolerances_mismatch",
            str(exc),
            evidence={
                "baseline": output_tolerances_to_dict(baseline_output_tolerances),
                "optimized": output_tolerances_to_dict(optimized_output_tolerances),
            },
        ) from exc
    comparison = VerifyRunner().compare_perf_outputs(
        baseline_output,
        optimized_output,
        output_tolerances
        if output_tolerances is not None
        else (effective_tolerance.rtol, effective_tolerance.atol),
        require_discriminating_tolerance=True,
        expected_zero_outputs=expected_zero_outputs,
    )
    comparison_receipt = comparison.to_dict()
    comparison_receipt.update(
        {
            "max_diff": comparison.max_diff,
            "baseline_tolerance": baseline_tolerance.to_dict(),
            "optimized_tolerance": optimized_tolerance.to_dict(),
            "output_tolerances": output_tolerances_to_dict(output_tolerances),
            "expected_zero_outputs": list(expected_zero_outputs),
        }
    )
    if baseline_capture is not None:
        comparison_receipt["native_capture"] = {
            "baseline": baseline_capture,
            "optimized": optimized_capture,
            "input_hashes_match": True,
        }
    if output_tolerances is None:
        comparison_receipt["rtol"] = effective_tolerance.rtol
        comparison_receipt["atol"] = effective_tolerance.atol
    else:
        comparison_receipt.pop("tolerance_used", None)
    if not comparison.passed:
        detail = comparison.rejection_reason or "Captured full timed outputs do not match"
        if comparison.max_diff is not None:
            detail += f" (max_diff={comparison.max_diff})"
        raise VerifiedComparisonError(
            "output_mismatch",
            detail + ".",
            evidence=comparison_receipt,
        )
    return comparison_receipt


def _timing_summary(run: BenchmarkRun) -> dict[str, float]:
    timing = run.result.timing
    return {
        "mean_ms": timing.mean_ms,
        "median_ms": timing.median_ms,
        "std_ms": timing.std_ms,
        "min_ms": timing.min_ms,
        "max_ms": timing.max_ms,
    }


def require_comparison_available(*benchmarks: Any) -> None:
    """Raise the reason a benchmark is held before using or executing its results."""
    for benchmark in benchmarks:
        reason = getattr(benchmark, "comparison_unavailable_reason", None)
        if reason:
            raise VerifiedComparisonError("comparison_unavailable", reason)


def compare_verified_benchmark_runs(
    baseline: Any,
    optimized: Any,
    baseline_run: BenchmarkRun,
    optimized_run: BenchmarkRun,
    *,
    name: str = "Comparison",
    regression_threshold_pct: float = 5.0,
) -> dict[str, Any]:
    """Compare two completed runs without executing either benchmark again."""

    require_comparison_available(baseline, optimized)

    if not isinstance(baseline_run, BenchmarkRun):
        raise TypeError("baseline_run must be a BenchmarkRun")
    if not isinstance(optimized_run, BenchmarkRun):
        raise TypeError("optimized_run must be a BenchmarkRun")

    runtime_comparison = compare_executed_runtime_provenance(
        baseline_run,
        optimized_run,
    )
    if not runtime_comparison.matches:
        raise ExecutedRuntimeComparisonError(runtime_comparison)

    input_verification = _compare_signatures(baseline, optimized)
    if all(getattr(benchmark, "capture_spec", None) is None for benchmark in (baseline, optimized)):
        input_verification.update(require_matching_python_inputs(baseline, optimized))
    output_verification = _compare_outputs(
        baseline,
        optimized,
        baseline_times_ms=baseline_run.result.timing.raw_times_ms,
        optimized_times_ms=optimized_run.result.timing.raw_times_ms,
    )
    speed_metrics = calculate_speed_metrics(
        baseline_run.result.timing.mean_ms,
        optimized_run.result.timing.mean_ms,
        regression_threshold_pct=regression_threshold_pct,
    )

    return {
        "name": name,
        "baseline": _timing_summary(baseline_run),
        "optimized": _timing_summary(optimized_run),
        **speed_metrics,
        "baseline_result": baseline_run.result,
        "optimized_result": optimized_run.result,
        "runtime_comparison": runtime_comparison.model_dump(mode="json"),
        "input_verification": input_verification,
        "verification": output_verification,
    }


__all__ = [
    "VerifiedComparisonError",
    "calculate_speed_metrics",
    "compare_verified_benchmark_runs",
    "require_comparison_available",
]
