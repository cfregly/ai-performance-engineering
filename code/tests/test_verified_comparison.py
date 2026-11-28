"""Real CPU coverage for fail-closed convenience comparisons."""

from __future__ import annotations

import pytest
import torch

from core.benchmark.runtime_comparison import ExecutedRuntimeComparisonError
from core.benchmark.verification_mixin import VerificationPayloadMixin
from core.benchmark.verify_runner import VerifyRunner
from core.benchmark.verified_comparison import (
    VerifiedComparisonError,
    _compare_outputs,
    calculate_speed_metrics,
    compare_verified_benchmark_runs,
)
from core.harness.benchmark_harness import (
    BaseBenchmark,
    BenchmarkConfig,
    BenchmarkHarness,
    BenchmarkMode,
    ExecutionMode,
    compare_benchmarks,
)


class _CpuComparisonBenchmark(VerificationPayloadMixin, BaseBenchmark):
    allow_cpu = True

    def __init__(
        self, *, output_offset: float = 0.0, fail: bool = False,
        output_tolerance: tuple[float, float] = (0.0, 0.0),
        output_tolerances: dict[str, tuple[float, float]] | None = None,
        reshape_output: bool = False,
        square_input_sign: int | None = None,
    ) -> None:
        super().__init__()
        self.device = torch.device("cpu")
        self.output_offset = output_offset
        self.output_tolerance = output_tolerance
        self.output_tolerances = output_tolerances
        self.reshape_output = reshape_output
        self.square_input_sign = square_input_sign
        self.fail = fail
        self.benchmark_calls = 0
        self.input_tensor: torch.Tensor | None = None
        self.output: torch.Tensor | None = None

    def setup(self) -> None:
        if self.square_input_sign is None:
            self.input_tensor = torch.arange(32, dtype=torch.float32, device=self.device)
        else:
            generator = torch.Generator(device=self.device).manual_seed(42)
            self.input_tensor = (torch.rand(32, generator=generator, device=self.device) + 0.25) * self.square_input_sign

    def benchmark_fn(self) -> torch.Tensor:
        self.benchmark_calls += 1
        if self.fail:
            raise RuntimeError("intentional comparison execution failure")
        if self.input_tensor is None:  # pragma: no cover - lifecycle guard
            raise RuntimeError("setup() must initialize input_tensor")
        if self.square_input_sign is None:
            self.output = self.input_tensor * 2.0 + self.output_offset
        else:
            self.output = self.input_tensor.square()
        if self.reshape_output:
            self.output = self.output.reshape(4, 8)
        return self.output

    def capture_verification_payload(self) -> None:
        if self.input_tensor is None or self.output is None:
            raise RuntimeError("timed execution did not produce a verification payload")
        self._set_verification_payload(
            inputs={"input": self.input_tensor},
            output=self.output,
            batch_size=32,
            parameter_count=0,
            output_tolerance=self.output_tolerance,
            output_tolerances=self.output_tolerances,
        )

    def validate_result(self) -> None:
        return None


def _cpu_harness() -> BenchmarkHarness:
    config = BenchmarkConfig(
        device=torch.device("cpu"),
        iterations=2,
        warmup=5,
        use_subprocess=False,
        execution_mode=ExecutionMode.THREAD,
        enable_profiling=False,
        enable_memory_tracking=False,
        enable_cleanup=False,
        lock_gpu_clocks=False,
        enforce_environment_validation=False,
        detect_setup_precomputation=False,
        adaptive_iterations=False,
        clear_compile_cache=False,
        measurement_timeout_seconds=15,
    )
    return BenchmarkHarness(mode=BenchmarkMode.CUSTOM, config=config)


def test_public_compare_benchmarks_returns_verified_real_cpu_results() -> None:
    baseline = _CpuComparisonBenchmark()
    optimized = _CpuComparisonBenchmark()

    comparison = compare_benchmarks(
        baseline,
        optimized,
        harness=_cpu_harness(),
        name="real CPU comparison",
    )

    assert comparison["name"] == "real CPU comparison"
    assert not comparison["baseline_result"].errors
    assert not comparison["optimized_result"].errors
    assert comparison["runtime_comparison"]["matches"] is True
    assert comparison["input_verification"]["passed"] is True
    assert comparison["input_verification"]["input_values_match"] is True
    assert set(comparison["input_verification"]["input_hashes"]) == {"input"}
    assert comparison["verification"]["passed"] is True
    assert comparison["verification"]["max_diff"] is None
    assert comparison["speedup"] == pytest.approx(
        comparison["baseline"]["mean_ms"] / comparison["optimized"]["mean_ms"]
    )
    assert baseline.benchmark_calls > 5
    assert optimized.benchmark_calls > 5


def test_threaded_comparison_retains_training_outputs_before_teardown() -> None:
    class TrainingBenchmark(_CpuComparisonBenchmark):
        def __init__(self, update_offset: float):
            super().__init__()
            self.update_offset = update_offset
            self.updated_parameters = None

        def benchmark_fn(self):
            output = super().benchmark_fn()
            self.updated_parameters = output * 3 + self.update_offset
            return output

        def get_verify_output(self):
            if self.updated_parameters is None:
                return super().get_verify_output()
            return {
                "predictions": super().get_verify_output(),
                "updated_parameters": self.updated_parameters,
            }

        def teardown(self):
            self.updated_parameters.zero_()
            self.updated_parameters = None

    baseline = TrainingBenchmark(0.0)
    optimized = TrainingBenchmark(1.0)
    with pytest.raises(VerifiedComparisonError, match="output_mismatch"):
        compare_benchmarks(baseline, optimized, harness=_cpu_harness())
    assert baseline.updated_parameters is optimized.updated_parameters is None
    assert baseline._thread_verify_output["updated_parameters"][1] == 6.0
    assert optimized._thread_verify_output["updated_parameters"][1] == 7.0


def test_thread_output_capture_does_not_require_input_hashing() -> None:
    harness = _cpu_harness()
    harness.config.capture_verify_output = True
    benchmark = _CpuComparisonBenchmark()

    run = harness.benchmark_with_manifest(benchmark)

    assert not run.result.errors
    torch.testing.assert_close(benchmark._thread_verify_output, torch.arange(32, dtype=torch.float32) * 2)
    assert not hasattr(benchmark, "_verification_input_hashes")


@pytest.mark.parametrize(
    ("baseline_declares", "optimized_declares", "reason"),
    [(True, True, None), (True, False, "expected_zero_outputs_mismatch"), (False, False, "all zero")],
)
def test_public_compare_requires_both_arms_to_declare_an_analytic_zero_field(
    baseline_declares, optimized_declares, reason,
) -> None:
    class BoundaryBenchmark(_CpuComparisonBenchmark):
        def get_verify_output(self):
            output = super().get_verify_output()
            return {"values": output, "boundary_residual": torch.zeros_like(output)}

    baseline = BoundaryBenchmark()
    optimized = BoundaryBenchmark()
    if baseline_declares:
        baseline.verification_expected_zero_outputs = ("boundary_residual",)
    if optimized_declares:
        optimized.verification_expected_zero_outputs = ("boundary_residual",)
    if reason:
        with pytest.raises(VerifiedComparisonError, match=reason):
            compare_benchmarks(baseline, optimized, harness=_cpu_harness())
    else:
        result = compare_benchmarks(baseline, optimized, harness=_cpu_harness())
        assert result["verification"]["expected_zero_outputs"] == ["boundary_residual"]


def test_harness_verify_reports_a_hold_before_reading_signatures() -> None:
    class HeldBenchmark(_CpuComparisonBenchmark):
        comparison_unavailable_reason = "pending matched accuracy calibration"

        def get_input_signature(self):
            pytest.fail("A held benchmark should not construct verification evidence")

    result = _cpu_harness().verify(_CpuComparisonBenchmark(), HeldBenchmark())
    assert not result.passed
    assert "pending matched accuracy calibration" in result.reason


@pytest.mark.parametrize("held_arm", ["baseline", "optimized"])
def test_public_compare_reports_a_hold_before_running_either_arm(held_arm) -> None:
    baseline = _CpuComparisonBenchmark()
    optimized = _CpuComparisonBenchmark()
    held = {"baseline": baseline, "optimized": optimized}[held_arm]
    held.comparison_unavailable_reason = "pending matched accuracy calibration"

    with pytest.raises(VerifiedComparisonError, match="comparison_unavailable"):
        compare_benchmarks(baseline, optimized, harness=_cpu_harness())

    assert baseline.benchmark_calls == optimized.benchmark_calls == 0
    assert baseline.input_tensor is optimized.input_tensor is None


@pytest.mark.parametrize("locked", [False, True])
def test_harness_setup_observes_the_merged_benchmark_setup_budget(locked) -> None:
    class BudgetBenchmark(_CpuComparisonBenchmark):
        def get_config(self):
            return BenchmarkConfig(setup_timeout_seconds=None)

        def setup(self):
            self.observed_setup_budget = self._config.setup_timeout_seconds
            super().setup()

    benchmark = BudgetBenchmark()
    harness = _cpu_harness()
    if locked:
        harness.config.locked_fields = ["setup_timeout_seconds"]
    expected = harness.config.setup_timeout_seconds if locked else None

    assert not harness.benchmark(benchmark).errors
    assert benchmark.observed_setup_budget == expected


def test_public_compare_rejects_different_inputs_with_equal_outputs() -> None:
    baseline = _CpuComparisonBenchmark(square_input_sign=1)
    optimized = _CpuComparisonBenchmark(square_input_sign=-1)

    with pytest.raises(VerifiedComparisonError, match="input_values_mismatch") as error:
        compare_benchmarks(baseline, optimized, harness=_cpu_harness())

    assert error.value.evidence == {"mismatched_inputs": ["input"]}
    assert not torch.equal(baseline.input_tensor, optimized.input_tensor)
    assert torch.equal(baseline.output, optimized.output)
    assert baseline.output.unique().numel() == 32


def test_bare_harness_run_clears_a_previous_measured_input_receipt() -> None:
    harness = _cpu_harness()
    baseline = _CpuComparisonBenchmark()
    optimized = _CpuComparisonBenchmark()
    harness.benchmark_with_manifest(baseline, capture_input_hashes=True)
    assert getattr(baseline, "_verification_input_hashes", None)
    assert hasattr(baseline, "_thread_verify_output")

    baseline_run = harness.benchmark_with_manifest(baseline)
    assert not hasattr(baseline, "_thread_verify_output")
    optimized_run = harness.benchmark_with_manifest(optimized)

    assert not baseline_run.result.errors and not optimized_run.result.errors
    assert not hasattr(baseline, "_verification_input_hashes")
    with pytest.raises(VerifiedComparisonError, match="input_values_missing"):
        compare_verified_benchmark_runs(baseline, optimized, baseline_run, optimized_run)


def test_parameter_only_signature_cannot_verify_a_measured_comparison() -> None:
    class ParameterOnlyBenchmark(_CpuComparisonBenchmark):
        parameter_signature_only = True

        def get_verify_inputs(self) -> dict[str, torch.Tensor]:
            return {"placeholder": torch.zeros(1)}

    baseline = ParameterOnlyBenchmark(square_input_sign=1)
    optimized = ParameterOnlyBenchmark(square_input_sign=-1)
    harness = _cpu_harness()
    baseline_run = harness.benchmark_with_manifest(baseline, capture_input_hashes=True)
    optimized_run = harness.benchmark_with_manifest(optimized, capture_input_hashes=True)

    assert not baseline_run.result.errors and not optimized_run.result.errors
    assert torch.equal(baseline.output, optimized.output)
    assert not torch.equal(baseline.input_tensor, optimized.input_tensor)
    assert not hasattr(baseline, "_verification_input_hashes")
    assert not hasattr(optimized, "_verification_input_hashes")
    with pytest.raises(VerifiedComparisonError, match="input_values_missing"):
        compare_verified_benchmark_runs(baseline, optimized, baseline_run, optimized_run)


def test_public_compare_benchmarks_rejects_real_execution_failure() -> None:
    baseline = _CpuComparisonBenchmark()
    optimized = _CpuComparisonBenchmark(fail=True)

    with pytest.raises(ExecutedRuntimeComparisonError) as exc_info:
        compare_benchmarks(baseline, optimized, harness=_cpu_harness())

    failures = exc_info.value.comparison.integrity_failures
    assert any(
        failure.code == "result_errors" and failure.run == "candidate"
        for failure in failures
    )
    assert any(
        "intentional comparison execution failure" in failure.detail
        for failure in failures
    )


def test_public_compare_benchmarks_rejects_incorrect_full_output() -> None:
    baseline = _CpuComparisonBenchmark(output_offset=0.0)
    optimized = _CpuComparisonBenchmark(output_offset=1.0)

    with pytest.raises(VerifiedComparisonError, match="output_mismatch") as exc_info:
        compare_benchmarks(baseline, optimized, harness=_cpu_harness())

    assert exc_info.value.code == "output_mismatch"
    assert exc_info.value.evidence["passed"] is False
    assert exc_info.value.evidence["max_diff"] == pytest.approx(1.0)


@pytest.mark.parametrize("tolerance", [(0.0, 64.0), (1.0, 0.0)])
def test_public_compare_rejects_tolerance_that_accepts_zero_output(tolerance) -> None:
    reference = torch.arange(32, dtype=torch.float32) * 2
    assert torch.allclose(torch.zeros_like(reference), reference, rtol=tolerance[0], atol=tolerance[1])
    baseline = _CpuComparisonBenchmark(output_tolerance=tolerance)
    optimized = _CpuComparisonBenchmark(output_tolerance=tolerance)

    with pytest.raises(VerifiedComparisonError, match="admits an all-zero output") as exc_info:
        compare_benchmarks(baseline, optimized, harness=_cpu_harness())

    assert exc_info.value.evidence["passed"] is False


def test_public_compare_benchmarks_records_stricter_output_tolerance() -> None:
    baseline = _CpuComparisonBenchmark(output_tolerance=(0.0, 1.0))
    optimized = _CpuComparisonBenchmark(output_offset=0.5)

    with pytest.raises(VerifiedComparisonError, match="output_mismatch") as exc_info:
        compare_benchmarks(baseline, optimized, harness=_cpu_harness())

    evidence = exc_info.value.evidence
    assert evidence["atol"] == 0.0
    assert evidence["baseline_tolerance"]["atol"] == 1.0
    assert evidence["optimized_tolerance"]["atol"] == 0.0


def test_tolerance_rejects_an_accepted_half_scale_output(tmp_path) -> None:
    reference = torch.linspace(-4, 4, 65)
    altered = reference * 0.5
    tolerance = (0.2, 2.0)
    assert torch.allclose(reference, altered, rtol=tolerance[0], atol=tolerance[1])

    result = VerifyRunner(cache_dir=tmp_path).compare_perf_outputs(
        reference, altered, tolerance, require_discriminating_tolerance=True,
    )
    assert not result.passed
    assert "half-scale output" in result.rejection_reason


def test_relative_tolerance_uses_the_baseline_magnitude(tmp_path) -> None:
    reference = torch.tensor([-400.0, 400.0])
    doubled = reference * 2
    tolerance = (0.5, 5.0)
    assert torch.allclose(reference, doubled, rtol=tolerance[0], atol=tolerance[1])

    runner = VerifyRunner(cache_dir=tmp_path)
    assert not runner.compare_perf_outputs(reference, doubled, tolerance).passed
    assert not runner.compare_perf_outputs(
        reference, doubled, tolerance, require_discriminating_tolerance=True,
    ).passed
    assert runner.compare_perf_outputs(
        reference, reference * 1.03, (0.04, 0.0), require_discriminating_tolerance=True,
    ).passed


def test_tolerance_rejects_zeroing_most_nonzero_values(tmp_path) -> None:
    reference = torch.tensor([1.1, -1.1, 0.25, -0.25, 8.0, -8.0, 0.0])
    altered = reference.masked_fill(reference.abs() < 1.2, 0)
    tolerance = (0.1, 1.0)
    assert torch.allclose(altered, reference, rtol=tolerance[0], atol=tolerance[1])

    result = VerifyRunner(cache_dir=tmp_path).compare_perf_outputs(
        reference, altered, tolerance, require_discriminating_tolerance=True,
    )
    assert not result.passed
    assert "most nonzero values" in result.rejection_reason


def test_comparison_rejects_matched_infinite_outputs(tmp_path) -> None:
    reference = torch.tensor([float("inf"), 2.0])
    result = VerifyRunner(cache_dir=tmp_path).compare_perf_outputs(
        reference, reference.clone(), (0.0, 0.0), require_discriminating_tolerance=True,
    )
    assert not result.passed
    assert "non-finite values" in result.rejection_reason


@pytest.mark.parametrize("offset", [0.5, 2.0], ids=["match", "mismatch"])
def test_public_compare_benchmarks_reports_only_the_applied_output_map(offset: float) -> None:
    output_tolerances = {"output": (0.0, 1.0)}
    baseline = _CpuComparisonBenchmark(output_tolerances=output_tolerances)
    optimized = _CpuComparisonBenchmark(output_offset=offset, output_tolerances=output_tolerances)

    if offset > 1.0:
        with pytest.raises(VerifiedComparisonError, match="output_mismatch") as exc_info:
            compare_benchmarks(baseline, optimized, harness=_cpu_harness())
        receipt = exc_info.value.evidence
    else:
        receipt = compare_benchmarks(baseline, optimized, harness=_cpu_harness())["verification"]
    assert receipt["passed"] is (offset <= 1.0)
    assert "rtol" not in receipt and "atol" not in receipt
    assert "tolerance_used" not in receipt
    assert receipt["output_tolerances"] == {"output": {"rtol": 0.0, "atol": 1.0}}


def test_output_comparison_records_global_policy_for_mismatched_output_shapes() -> None:
    baseline = _CpuComparisonBenchmark(output_tolerance=(0.01, 0.25))
    optimized = _CpuComparisonBenchmark(output_tolerance=(0.01, 0.25), reshape_output=True)
    assert not _cpu_harness().benchmark(baseline).errors
    assert not _cpu_harness().benchmark(optimized).errors

    with pytest.raises(VerifiedComparisonError, match="output_mismatch") as exc_info:
        _compare_outputs(baseline, optimized)

    assert exc_info.value.evidence["rtol"] == 0.01
    assert exc_info.value.evidence["atol"] == 0.25


def test_slowdown_percentage_uses_elapsed_time_ratio() -> None:
    metrics = calculate_speed_metrics(
        100.0,
        150.0,
        regression_threshold_pct=40.0,
    )

    assert metrics == {
        "speedup": pytest.approx(2.0 / 3.0),
        "regression": True,
        "regression_pct": pytest.approx(50.0),
    }
