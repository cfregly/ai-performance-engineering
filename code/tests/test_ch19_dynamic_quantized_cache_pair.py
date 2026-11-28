"""Equivalence checks for the Chapter 19 dynamic-quantized-cache benchmark pair."""

from __future__ import annotations

import pytest
import torch

import ch19.baseline_dynamic_quantized_cache as cache_module
from ch19.baseline_dynamic_quantized_cache import get_benchmark as get_baseline_benchmark
from ch19.baseline_dynamic_quantized_cache_coalesced import (
    get_benchmark as get_coalesced_baseline_benchmark,
)
from ch19.optimized_dynamic_quantized_cache import get_benchmark as get_optimized_benchmark
from ch19.optimized_dynamic_quantized_cache_coalesced import (
    get_benchmark as get_coalesced_optimized_benchmark,
)
from core.benchmark.verification import hash_verification_inputs
from core.benchmark.verify_runner import VerifyRunner
from tests.protection_test_utils import preserve_rng_state


@pytest.fixture(autouse=True)
def _restore_rng_after_test():
    with preserve_rng_state():
        yield


class _CpuEvent:
    def __init__(self, *, enable_timing):
        pass

    def record(self, stream):
        pass

    def synchronize(self):
        pass

    def elapsed_time(self, other):
        return 1.0


@pytest.fixture
def cpu_cache(monkeypatch):
    monkeypatch.setattr(cache_module, "_CACHE_SHAPE", (2, 3, 8))
    monkeypatch.setattr(cache_module, "_CACHE_ROWS", 6)
    monkeypatch.setattr(cache_module, "_FP4_PACKED_LAST_DIM", 4)
    monkeypatch.setattr(cache_module, "_FP6_PACKED_LAST_DIM", 6)
    monkeypatch.setattr(torch.cuda, "Event", _CpuEvent)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)

    def make(factory):
        benchmark = factory()
        benchmark.device = torch.device("cpu")
        return benchmark

    return make


@pytest.mark.parametrize(
    ("baseline_factory", "optimized_factory"),
    [
        (get_baseline_benchmark, get_optimized_benchmark),
        (get_coalesced_baseline_benchmark, get_coalesced_optimized_benchmark),
    ],
)
def test_cache_verifier_observes_live_inputs_and_jitter(cpu_cache, tmp_path, baseline_factory, optimized_factory):
    result = VerifyRunner(cache_dir=tmp_path).verify_pair(cpu_cache(baseline_factory), cpu_cache(optimized_factory))
    assert result.passed, result.details
    assert result.details["input_checks"] == {
        "input_values_match": True,
        "fresh_seed_rerun_completed": True,
        "jitter_exercised": True,
    }


def test_cache_receipt_distinguishes_same_shape_values_with_equal_output(cpu_cache):
    benchmark = cpu_cache(get_optimized_benchmark)
    try:
        benchmark.setup()
        benchmark.prepare_timed_iteration()
        benchmark.benchmark_fn()
        benchmark.capture_verification_payload()
        first_output = benchmark.get_verify_output()
        inputs = benchmark.get_verify_inputs()
        first_hashes = hash_verification_inputs(inputs)
        inputs["cache"][-1, -1, -1] += 1e-6
        benchmark.capture_verification_payload()
        assert torch.equal(benchmark.get_verify_output(), first_output)
        assert hash_verification_inputs(benchmark.get_verify_inputs()) != first_hashes
    finally:
        benchmark.teardown()


def test_missing_int6_refresh_cannot_reuse_warmup_or_hide_behind_int4(cpu_cache, monkeypatch):
    benchmark = cpu_cache(get_coalesced_optimized_benchmark)
    try:
        benchmark.setup()
        benchmark.benchmark_fn()
        benchmark.capture_verification_payload()
        warm_output = benchmark.get_verify_output()
        adaptive_update = benchmark._adaptive_cache_update

        def omit_int6(bits):
            if bits != 6:
                adaptive_update(bits)

        monkeypatch.setattr(benchmark, "_adaptive_cache_update", omit_int6)
        benchmark.prepare_timed_iteration()
        benchmark.benchmark_fn()
        benchmark.finalize_iteration_metrics()
        assert torch.equal(benchmark.output, warm_output)
        with pytest.raises(RuntimeError, match="INT6 refresh did not copy the full cache"):
            benchmark.capture_verification_payload()
    finally:
        benchmark.teardown()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for dynamic_quantized_cache benchmarks")
@pytest.mark.parametrize("seed", [42, 1042])
def test_dynamic_quantized_cache_pair_outputs_match_within_contract_tolerance(seed: int) -> None:
    baseline = get_baseline_benchmark()
    optimized = get_optimized_benchmark()
    try:
        torch.manual_seed(seed)
        baseline.setup()
        torch.manual_seed(seed)
        optimized.setup()
        baseline.benchmark_fn()
        optimized.benchmark_fn()
        baseline_pair = baseline._timing_pair
        optimized_pair = optimized._timing_pair
        assert baseline_pair is not None
        assert optimized_pair is not None
        assert baseline._pending_timing_pair is baseline_pair
        assert optimized._pending_timing_pair is optimized_pair

        baseline.capture_verification_payload()
        optimized.capture_verification_payload()

        b_out = baseline.get_verify_output()
        o_out = optimized.get_verify_output()
        assert b_out.shape == o_out.shape
        rtol, atol = baseline.get_output_tolerance()
        assert torch.allclose(b_out.detach().cpu(), o_out.detach().cpu(), rtol=rtol, atol=atol)

        baseline.benchmark_fn()
        optimized.benchmark_fn()
        assert baseline._timing_pair is baseline_pair
        assert optimized._timing_pair is optimized_pair
        baseline.finalize_iteration_metrics()
        optimized.finalize_iteration_metrics()
    finally:
        baseline.teardown()
        optimized.teardown()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for dynamic_quantized_cache benchmarks")
@pytest.mark.parametrize("seed", [42, 1042])
def test_dynamic_quantized_cache_coalesced_pair_outputs_match_within_contract_tolerance(seed: int) -> None:
    baseline = get_coalesced_baseline_benchmark()
    optimized = get_coalesced_optimized_benchmark()
    try:
        assert baseline._refresh_schedule_bits == baseline.schedule_bits
        assert optimized._refresh_schedule_bits == [8, 6, 4]
        torch.manual_seed(seed)
        baseline.setup()
        torch.manual_seed(seed)
        optimized.setup()
        baseline.benchmark_fn()
        optimized.benchmark_fn()
        baseline.capture_verification_payload()
        optimized.capture_verification_payload()

        b_out = baseline.get_verify_output()
        o_out = optimized.get_verify_output()
        assert b_out.shape == o_out.shape
        rtol, atol = baseline.get_output_tolerance()
        assert torch.allclose(b_out.detach().cpu(), o_out.detach().cpu(), rtol=rtol, atol=atol)
    finally:
        baseline.teardown()
        optimized.teardown()
