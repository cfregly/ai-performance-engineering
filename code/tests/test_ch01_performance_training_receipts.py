"""Full-training receipts for the registered Chapter 1 performance pair."""

from __future__ import annotations

import pytest
import torch

from ch01.baseline_performance import get_benchmark as get_performance_baseline
from ch01.baseline_performance_fusion import BaselinePerformanceFusionBenchmark
from ch01.baseline_performance_fusion import get_benchmark as get_performance_fusion_baseline
from ch01.baseline_performance_fp16 import get_benchmark as get_performance_fp16_baseline
from ch01.optimized_performance import OptimizedPerformanceBatchBenchmark
from ch01.optimized_performance import get_benchmark as get_performance_optimized
from ch01.optimized_performance_fusion import OptimizedPerformanceFusionBenchmark
from ch01.optimized_performance_fusion import get_benchmark as get_performance_fusion_optimized
from ch01.optimized_performance_fp16 import get_benchmark as get_performance_fp16_optimized
from core.benchmark.verification import get_signature_equivalence_spec, hash_verification_inputs
from core.benchmark.verify_runner import VerifyRunner


def _small_cpu_benchmark(benchmark_type):
    benchmark = benchmark_type()
    benchmark._device = torch.device("cpu")
    benchmark.batch_size = 2
    benchmark.num_microbatches = 4
    benchmark.fusion = 2
    benchmark.hidden_dim = 8
    return benchmark


def _run_two_timed_iterations(benchmark) -> None:
    benchmark.benchmark_fn()
    for _ in range(2):
        benchmark.prepare_timed_iteration()
        benchmark.benchmark_fn()
    benchmark.capture_verification_payload()


class _LateBackwardOmissionBenchmark(BaselinePerformanceFusionBenchmark):
    """Keep every optimizer step while omitting one final microbatch backward."""

    def benchmark_fn(self) -> None:
        assert self._training_groups is not None
        assert self.optimizer is not None and self.model is not None
        final_iteration = self._prepared_training_iterations == self.get_config().iterations
        final_group_index = len(self._training_groups) - 1
        for group_index, (paired_group, group_size) in enumerate(self._training_groups):
            self.optimizer.zero_grad(set_to_none=True)
            for microbatch_index, (data, target) in enumerate(paired_group):
                logits = self.model(data)
                loss = torch.nn.functional.cross_entropy(logits, target)
                omit_backward = (
                    final_iteration
                    and group_index == final_group_index
                    and microbatch_index == len(paired_group) - 1
                )
                if not omit_backward:
                    (loss / group_size).backward()
            self.optimizer.step()


def _numeric_probe_benchmark(benchmark_type):
    benchmark = benchmark_type()
    benchmark._device = torch.device("cpu")
    benchmark.batch_size = 32
    benchmark.num_microbatches = 128
    benchmark.fusion = 8
    benchmark.hidden_dim = 128
    return benchmark


def test_ch01_fp32_fusion_receipt_matches_all_training_inputs_and_completed_work() -> None:
    baseline = _small_cpu_benchmark(BaselinePerformanceFusionBenchmark)
    optimized = _small_cpu_benchmark(OptimizedPerformanceFusionBenchmark)
    benchmarks = (baseline, optimized)
    try:
        for benchmark in benchmarks:
            torch.manual_seed(42)
            benchmark.setup()
            _run_two_timed_iterations(benchmark)

        baseline_inputs = baseline.get_verify_inputs()
        optimized_inputs = optimized.get_verify_inputs()
        assert set(baseline_inputs) == set(optimized_inputs)
        assert {name for name in baseline_inputs if name.startswith("microbatch_")} == {
            f"microbatch_{index:03d}" for index in range(4)
        }
        assert {name for name in baseline_inputs if name.startswith("target_")} == {
            f"target_{index:03d}" for index in range(4)
        }
        assert len([name for name in baseline_inputs if name.startswith("initial_weight_")]) == 6
        assert hash_verification_inputs(baseline_inputs) == hash_verification_inputs(optimized_inputs)

        baseline_output = baseline.get_verify_output()
        optimized_output = optimized.get_verify_output()
        assert tuple(baseline_output.shape) == (baseline.parameter_count + 4,)
        assert baseline_output[-4:].tolist() == [2.0, 4.0, 8.0, 16.0]
        torch.testing.assert_close(baseline_output, optimized_output, rtol=1e-4, atol=1e-5)
    finally:
        for benchmark in benchmarks:
            if benchmark.model is not None:
                benchmark.teardown()


def test_ch01_fusion_receipt_rejects_a_changed_later_microbatch() -> None:
    baseline = _small_cpu_benchmark(BaselinePerformanceFusionBenchmark)
    optimized = _small_cpu_benchmark(OptimizedPerformanceFusionBenchmark)
    benchmarks = (baseline, optimized)
    try:
        for benchmark in benchmarks:
            torch.manual_seed(42)
            benchmark.setup()
            benchmark.prepare_timed_iteration()
            benchmark.benchmark_fn()
            benchmark.capture_verification_payload()

        baseline_probe = baseline._verify_input.clone()
        with torch.no_grad():
            optimized.microbatches[1].add_(0.25)
        optimized.refresh_verification_inputs()
        optimized.prepare_timed_iteration()
        optimized.benchmark_fn()
        optimized.capture_verification_payload()

        assert torch.equal(baseline_probe, optimized._verify_input)
        baseline_hashes = hash_verification_inputs(baseline.get_verify_inputs())
        optimized_hashes = hash_verification_inputs(optimized.get_verify_inputs())
        assert baseline_hashes["microbatch_000"] == optimized_hashes["microbatch_000"]
        assert baseline_hashes["microbatch_001"] != optimized_hashes["microbatch_001"]
        assert baseline_hashes != optimized_hashes
        assert not torch.allclose(
            baseline.get_verify_output(),
            optimized.get_verify_output(),
            rtol=1e-4,
            atol=1e-5,
        )
    finally:
        for benchmark in benchmarks:
            if benchmark.model is not None:
                benchmark.teardown()


def test_ch01_fusion_receipt_rejects_a_missing_training_update() -> None:
    benchmark = _small_cpu_benchmark(OptimizedPerformanceFusionBenchmark)
    try:
        benchmark.setup()
        benchmark._fused_pairs = benchmark._fused_pairs[:-1]
        benchmark.prepare_timed_iteration()
        benchmark.benchmark_fn()

        with pytest.raises(RuntimeError, match="expected 2 optimizer updates per parameter"):
            benchmark.capture_verification_payload()
    finally:
        if benchmark.model is not None:
            benchmark.teardown()


def test_ch01_fp32_fusion_delta_receipt_rejects_one_late_missing_backward() -> None:
    baseline = _numeric_probe_benchmark(BaselinePerformanceFusionBenchmark)
    optimized = _numeric_probe_benchmark(OptimizedPerformanceFusionBenchmark)
    faulty = _numeric_probe_benchmark(_LateBackwardOmissionBenchmark)
    benchmarks = (baseline, optimized, faulty)
    legacy_final_parameters = {}
    try:
        for benchmark in benchmarks:
            torch.manual_seed(42)
            benchmark.setup()
            for _ in range(benchmark.get_config().iterations):
                benchmark.prepare_timed_iteration()
                benchmark.benchmark_fn()
            legacy_final_parameters[type(benchmark)] = torch.cat(
                [parameter.detach().reshape(-1) for parameter in benchmark.model.parameters()]
            )
            benchmark.capture_verification_payload()

        # The old final-weight comparison admits this one omitted backward.
        assert torch.allclose(
            legacy_final_parameters[_LateBackwardOmissionBenchmark],
            legacy_final_parameters[OptimizedPerformanceFusionBenchmark],
            rtol=1e-4,
            atol=1e-5,
        )

        runner = VerifyRunner(persist_golden=False)
        good = runner.compare_perf_outputs(
            baseline.get_verify_output(),
            optimized.get_verify_output(),
            (1e-4, 1e-5),
            require_discriminating_tolerance=True,
        )
        missing_backward = runner.compare_perf_outputs(
            faulty.get_verify_output(),
            optimized.get_verify_output(),
            (1e-4, 1e-5),
            require_discriminating_tolerance=True,
        )

        assert good.passed, good
        assert not missing_backward.passed
        assert missing_backward.max_diff is not None
        assert missing_backward.max_diff > 1e-3
    finally:
        for benchmark in benchmarks:
            if benchmark.model is not None:
                benchmark.teardown()


def test_ch01_fp16_combined_candidate_is_not_a_matched_precision_comparison() -> None:
    reason = OptimizedPerformanceBatchBenchmark.comparison_unavailable_reason

    assert "FP16" in reason
    assert "FP32" in reason
    assert "performance_fusion" in reason


def test_ch01_registered_performance_selectors_keep_distinct_pre_setup_dispositions() -> None:
    performance_pair = (get_performance_baseline(), get_performance_optimized())
    fusion_pair = (get_performance_fusion_baseline(), get_performance_fusion_optimized())
    precision_pair = (get_performance_fp16_baseline(), get_performance_fp16_optimized())

    performance_reasons = {
        benchmark.comparison_unavailable_reason for benchmark in performance_pair
    }
    assert performance_reasons == {
        OptimizedPerformanceBatchBenchmark.comparison_unavailable_reason
    }
    assert all(benchmark.model is None for benchmark in performance_pair)

    assert all(
        getattr(benchmark, "comparison_unavailable_reason", None) is None
        for benchmark in fusion_pair
    )
    assert all(benchmark.model is None for benchmark in fusion_pair)

    precision_reasons = {
        benchmark.comparison_unavailable_reason for benchmark in precision_pair
    }
    assert len(precision_reasons) == 1
    assert precision_reasons.isdisjoint(performance_reasons)
    assert all(benchmark.model is None for benchmark in precision_pair)


def test_ch01_fp32_fusion_pair_passes_full_cpu_verification() -> None:
    baseline = _small_cpu_benchmark(BaselinePerformanceFusionBenchmark)
    optimized = _small_cpu_benchmark(OptimizedPerformanceFusionBenchmark)

    assert baseline._training_nvtx_label == "baseline_performance_fusion"
    assert get_signature_equivalence_spec(baseline) is None
    assert get_signature_equivalence_spec(optimized) is None
    result = VerifyRunner(persist_golden=False).verify_pair(baseline, optimized)

    assert result.passed, result.to_dict()
    assert result.comparison_details is not None
    assert result.comparison_details.max_diff is None
    assert result.details is not None
    assert result.details["input_checks"] == {
        "input_values_match": True,
        "fresh_seed_rerun_completed": True,
        "jitter_exercised": True,
    }
