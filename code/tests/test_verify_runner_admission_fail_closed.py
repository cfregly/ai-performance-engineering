from __future__ import annotations

from pathlib import Path

import pytest
import torch

from core.benchmark.verification_mixin import VerificationPayloadMixin
from core.benchmark.verify_runner import VerifyConfig, VerifyRunner
from core.harness.benchmark_harness import BaseBenchmark, BenchmarkConfig


class _CpuVerificationBenchmark(VerificationPayloadMixin, BaseBenchmark):
    allow_cpu = True

    def __init__(
        self,
        *,
        zero_output: bool = False,
        expected_zero_output: bool = False,
        zero_field_with_live_output: bool = False,
        zero_dtype: torch.dtype = torch.float32,
        unavailable_reason: str | None = None,
        fail_on_setup_call: int | None = None,
    ) -> None:
        super().__init__()
        self.device = torch.device("cpu")
        self.zero_output = zero_output
        self.zero_field_with_live_output = zero_field_with_live_output
        self.zero_dtype = zero_dtype
        self.fail_on_setup_call = fail_on_setup_call
        self.setup_calls = 0
        self.benchmark_calls = 0
        self.input_tensor: torch.Tensor | None = None
        self.output: torch.Tensor | dict[str, torch.Tensor] | None = None
        if expected_zero_output:
            self.verification_expected_zero_outputs = (
                ("zero_field",) if zero_field_with_live_output else ("output",)
            )
        if unavailable_reason is not None:
            self.comparison_unavailable_reason = unavailable_reason
        self.register_workload_metadata(samples_per_iteration=8)

    def setup(self) -> None:
        self.setup_calls += 1
        if self.setup_calls == self.fail_on_setup_call:
            raise RuntimeError("intentional fresh-seed setup failure")
        self.input_tensor = torch.randn((2, 4), dtype=torch.float32)
        self.output = None

    def benchmark_fn(self) -> None:
        if self.input_tensor is None:
            raise RuntimeError("setup() must run before benchmark_fn()")
        self.benchmark_calls += 1
        if self.zero_field_with_live_output:
            self.output = {
                "zero_field": torch.zeros(
                    self.input_tensor.shape,
                    dtype=self.zero_dtype,
                    device=self.input_tensor.device,
                ),
                "live_output": self.input_tensor * 2.0,
            }
        elif self.zero_output:
            self.output = torch.zeros(
                self.input_tensor.shape,
                dtype=self.zero_dtype,
                device=self.input_tensor.device,
            )
        else:
            self.output = self.input_tensor * 2.0

    def capture_verification_payload(self) -> None:
        if self.input_tensor is None or self.output is None:
            raise RuntimeError("benchmark_fn() must run before verification capture")
        payload_output = (
            self.output["live_output"]
            if isinstance(self.output, dict)
            else self.output
        )
        self._set_verification_payload(
            inputs={"input": self.input_tensor},
            output=payload_output,
            batch_size=self.input_tensor.shape[0],
            output_tolerance=(0.0, 0.0),
        )

    def get_verify_output(self) -> torch.Tensor | dict[str, torch.Tensor]:
        if isinstance(self.output, dict):
            return {name: tensor.detach().clone() for name, tensor in self.output.items()}
        return super().get_verify_output()

    def get_config(self) -> BenchmarkConfig:
        return BenchmarkConfig(
            device=torch.device("cpu"),
            iterations=2,
            warmup=5,
            enable_profiling=False,
            enable_memory_tracking=False,
        )

    def validate_result(self) -> None:
        return None


def _runner(tmp_path: Path) -> VerifyRunner:
    return VerifyRunner(cache_dir=tmp_path / "cache")


def _skip_advisory_checks() -> VerifyConfig:
    return VerifyConfig(
        skip_fresh_input_check=True,
        skip_jitter_check=True,
    )


def test_direct_verify_runner_honors_baseline_comparison_hold(tmp_path: Path) -> None:
    benchmark = _CpuVerificationBenchmark(
        unavailable_reason="Held until the matched hardware calibration is complete.",
    )

    result = _runner(tmp_path).verify_baseline(
        benchmark,
        config=_skip_advisory_checks(),
    )

    assert result.passed is False
    assert result.reason == (
        "COMPARISON_UNAVAILABLE: Held until the matched hardware calibration is complete."
    )
    assert benchmark.setup_calls == 0
    assert benchmark.benchmark_calls == 0


def test_direct_verify_runner_honors_optimized_comparison_hold(tmp_path: Path) -> None:
    runner = _runner(tmp_path)
    config = _skip_advisory_checks()
    assert runner.verify_baseline(_CpuVerificationBenchmark(), config=config).passed
    benchmark = _CpuVerificationBenchmark(
        unavailable_reason="Held until the candidate is calibrated.",
    )

    result = runner.verify_optimized(benchmark, config=config)

    assert result.passed is False
    assert result.reason == "COMPARISON_UNAVAILABLE: Held until the candidate is calibrated."
    assert benchmark.setup_calls == 0
    assert benchmark.benchmark_calls == 0


def test_undeclared_all_zero_outputs_fail_the_discriminating_check(
    tmp_path: Path,
) -> None:
    zeros = torch.zeros((2, 4), dtype=torch.float32)

    result = _runner(tmp_path).compare_perf_outputs(
        zeros,
        zeros.clone(),
        (0.0, 0.0),
        require_discriminating_tolerance=True,
    )

    assert result.passed is False
    assert result.rejection_reason == (
        "Output 'output' is all zero without an explicit expected-zero contract"
    )


@pytest.mark.parametrize("dtype", (torch.int64, torch.bool))
def test_undeclared_all_zero_discrete_outputs_fail_the_discriminating_check(
    tmp_path: Path,
    dtype: torch.dtype,
) -> None:
    zeros = torch.zeros((2, 4), dtype=dtype)

    result = _runner(tmp_path).compare_perf_outputs(
        zeros,
        zeros.clone(),
        (0.0, 0.0),
        require_discriminating_tolerance=True,
    )

    assert result.passed is False
    assert result.rejection_reason == (
        "Output 'output' is all zero without an explicit expected-zero contract"
    )


def test_zero_elements_inside_a_nonzero_output_need_no_declaration(tmp_path: Path) -> None:
    output = {
        "mixed": torch.tensor([0.0, 2.0, 0.0], dtype=torch.float32),
        "live_output": torch.tensor([3.0], dtype=torch.float32),
    }

    result = _runner(tmp_path).compare_perf_outputs(
        output,
        {name: tensor.clone() for name, tensor in output.items()},
        (0.0, 0.0),
        require_discriminating_tolerance=True,
    )

    assert result.passed is True


@pytest.mark.parametrize("dtype", (torch.int64, torch.bool))
def test_declared_zero_discrete_field_passes_primitive_comparison_with_live_sibling(
    tmp_path: Path,
    dtype: torch.dtype,
) -> None:
    expected = {
        "zero_field": torch.zeros((2, 4), dtype=dtype),
        "live_output": torch.tensor([3.0], dtype=torch.float32),
    }

    result = _runner(tmp_path).compare_perf_outputs(
        expected,
        {name: tensor.clone() for name, tensor in expected.items()},
        (0.0, 0.0),
        require_discriminating_tolerance=True,
        expected_zero_outputs=("zero_field",),
    )

    assert result.passed is True


def test_declared_zero_bool_field_rejects_a_true_value(tmp_path: Path) -> None:
    expected = {
        "zero_field": torch.zeros((2, 4), dtype=torch.bool),
        "live_output": torch.tensor([3.0], dtype=torch.float32),
    }
    actual = {name: tensor.clone() for name, tensor in expected.items()}
    actual["zero_field"][-1, -1] = True

    result = _runner(tmp_path).compare_perf_outputs(
        expected,
        actual,
        (0.0, 0.0),
        require_discriminating_tolerance=True,
        expected_zero_outputs=("zero_field",),
    )

    assert result.passed is False
    assert result.rejection_reason == (
        "Expected-zero output 'zero_field' contains nonzero values"
    )


@pytest.mark.parametrize("zero_dtype", (torch.float32, torch.int64, torch.bool))
def test_declared_zero_field_passes_when_sibling_output_proves_liveness(
    tmp_path: Path,
    zero_dtype: torch.dtype,
) -> None:
    runner = _runner(tmp_path)
    baseline = _CpuVerificationBenchmark(
        expected_zero_output=True,
        zero_field_with_live_output=True,
        zero_dtype=zero_dtype,
    )
    optimized = _CpuVerificationBenchmark(
        expected_zero_output=True,
        zero_field_with_live_output=True,
        zero_dtype=zero_dtype,
    )

    result = runner.verify_pair(baseline, optimized)

    assert result.passed is True, result.to_dict()
    assert baseline.setup_calls == 1
    assert optimized.setup_calls == 3
    assert result.details["input_checks"] == {
        "input_values_match": True,
        "fresh_seed_rerun_completed": True,
        "jitter_exercised": True,
    }
    assert result.signature_hash is not None
    cached = runner.cache.get(result.signature_hash)
    assert cached is not None
    assert cached.expected_zero_outputs == ("zero_field",)


@pytest.mark.parametrize("zero_dtype", (torch.float32, torch.int64, torch.bool))
def test_declared_zero_only_output_does_not_prove_measured_work(
    tmp_path: Path,
    zero_dtype: torch.dtype,
) -> None:
    runner = _runner(tmp_path)
    baseline = _CpuVerificationBenchmark(
        zero_output=True,
        expected_zero_output=True,
        zero_dtype=zero_dtype,
    )
    optimized = _CpuVerificationBenchmark(
        zero_output=True,
        expected_zero_output=True,
        zero_dtype=zero_dtype,
    )

    result = runner.verify_pair(baseline, optimized)

    assert result.passed is False
    assert result.reason == "output_mismatch"
    assert result.details == {
        "error": (
            "The measured output must include evidence of work beyond "
            "the expected-zero tensors"
        ),
        "expected_zero_outputs": ["output"],
    }


@pytest.mark.parametrize("zero_dtype", (torch.int64, torch.bool))
def test_undeclared_zero_only_discrete_output_fails_full_admission(
    tmp_path: Path,
    zero_dtype: torch.dtype,
) -> None:
    runner = _runner(tmp_path)
    result = runner.verify_pair(
        _CpuVerificationBenchmark(zero_output=True, zero_dtype=zero_dtype),
        _CpuVerificationBenchmark(zero_output=True, zero_dtype=zero_dtype),
        config=_skip_advisory_checks(),
    )

    assert result.passed is False
    assert result.reason == "output_mismatch"
    assert result.comparison_details is not None
    assert result.comparison_details.rejection_reason == (
        "Output 'output' is all zero without an explicit expected-zero contract"
    )


def test_pair_requires_matching_expected_zero_declarations(tmp_path: Path) -> None:
    runner = _runner(tmp_path)
    config = _skip_advisory_checks()
    baseline = _CpuVerificationBenchmark(
        zero_output=True,
        expected_zero_output=True,
    )
    optimized = _CpuVerificationBenchmark(zero_output=True)

    result = runner.verify_pair(baseline, optimized, config=config)

    assert result.passed is False
    assert result.reason == "output_mismatch"
    assert result.details == {
        "error": "Baseline and optimized expected-zero output declarations differ",
        "baseline_expected_zero_outputs": ["output"],
        "optimized_expected_zero_outputs": [],
    }


def test_expected_zero_contract_requires_exact_zero_values(tmp_path: Path) -> None:
    zeros = torch.zeros((2, 4), dtype=torch.float32)
    nonzero = zeros.clone()
    nonzero[-1, -1] = 1.0

    result = _runner(tmp_path).compare_perf_outputs(
        zeros,
        nonzero,
        (0.0, 1.0),
        require_discriminating_tolerance=True,
        expected_zero_outputs=("output",),
    )

    assert result.passed is False
    assert result.rejection_reason == (
        "Expected-zero output 'output' contains nonzero values"
    )


def test_fresh_seed_execution_failure_fails_closed(tmp_path: Path) -> None:
    runner = _runner(tmp_path)
    assert runner.verify_baseline(_CpuVerificationBenchmark()).passed
    optimized = _CpuVerificationBenchmark(fail_on_setup_call=2)

    result = runner.verify_optimized(optimized)

    assert result.passed is False
    assert result.reason == "fresh_input_fail"
    assert result.details == {
        "error": "Fresh-input rerun failed: intentional fresh-seed setup failure"
    }
    assert optimized.setup_calls == 2
    assert optimized.benchmark_calls == 1


def test_explicit_fresh_seed_skip_preserves_the_declared_unavailable_path(
    tmp_path: Path,
) -> None:
    runner = _runner(tmp_path)
    config = VerifyConfig(
        skip_fresh_input_check=True,
        skip_jitter_check=True,
    )
    assert runner.verify_baseline(_CpuVerificationBenchmark(), config=config).passed
    optimized = _CpuVerificationBenchmark(fail_on_setup_call=2)

    result = runner.verify_optimized(optimized, config=config)

    assert result.passed is True, result.to_dict()
    assert optimized.setup_calls == 1
    assert optimized.benchmark_calls == 1
    assert result.details["input_checks"] == {
        "input_values_match": True,
        "fresh_seed_rerun_completed": False,
        "jitter_exercised": False,
    }
