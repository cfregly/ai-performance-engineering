"""Execute both inference phases; verification must retain every phase output."""

from pathlib import Path
import sys

import pytest
import torch
import torch.distributed as dist

from ch04.baseline_disaggregated import BaselineDisaggregatedBenchmark
from ch04.optimized_disaggregated import OptimizedDisaggregatedBenchmark
from core.benchmark.verification import hash_verification_inputs
from core.benchmark.verified_comparison import VerifiedComparisonError, require_matching_python_inputs
from tests.protection_test_utils import preserve_rng_state


PHASES = ("prefill", "decode")
INPUT_NAMES = {
    *PHASES,
    *(f"{phase}.fc{layer}.{kind}" for phase in PHASES for layer in (1, 2) for kind in ("weight", "bias")),
}


@pytest.fixture(autouse=True)
def _restore_rng_after_test(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    with preserve_rng_state():
        yield


def _setup_cpu_benchmark(benchmark, seed: int) -> None:
    benchmark.device = torch.device("cpu")
    benchmark.batch_size = 1
    benchmark.prefill_len = 3
    torch.manual_seed(seed)
    benchmark.setup()


def _run_and_capture(benchmark) -> None:
    benchmark.benchmark_fn()
    benchmark.capture_verification_payload()
    inputs = benchmark.get_verify_inputs()
    assert inputs.keys() == INPUT_NAMES
    benchmark._verification_input_hashes = hash_verification_inputs(inputs)


@pytest.mark.parametrize("seed", [42, 1042])
def test_full_prefill_and_decode_outputs_match_and_refresh(seed):
    benchmarks = [BaselineDisaggregatedBenchmark(), OptimizedDisaggregatedBenchmark()]
    try:
        for benchmark in benchmarks:
            _setup_cpu_benchmark(benchmark, seed)
            _run_and_capture(benchmark)
        baseline, optimized = benchmarks
        assert require_matching_python_inputs(baseline, optimized)["input_values_match"] is True
        assert optimized.get_config().enable_cuda_graph
        assert "fixed-shape CUDA graph replay" in optimized.get_story_metadata()["comparison_reason"]
        for benchmark, same_storage in ((baseline, True), (optimized, False)):
            inputs = benchmark.get_verify_inputs()
            prefill_ptr = inputs["prefill.fc1.weight"].data_ptr()
            decode_ptr = inputs["decode.fc1.weight"].data_ptr()
            assert (prefill_ptr == decode_ptr) == same_storage
        left, right = [benchmark.get_verify_output() for benchmark in benchmarks]
        assert left.shape == right.shape == (1, 4, 256)
        torch.testing.assert_close(left, right, rtol=1e-5, atol=1e-5)
        original = left.clone()
        for benchmark in benchmarks:
            benchmark.prefill_input.add_(1)
            benchmark.benchmark_fn()
            benchmark.capture_verification_payload()
            actual = benchmark.get_verify_output()
            assert not torch.equal(actual[:, :3], original[:, :3])
            torch.testing.assert_close(actual[:, 3:], original[:, 3:], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(
            benchmarks[0].get_verify_output(), benchmarks[1].get_verify_output(),
            rtol=1e-5, atol=1e-5,
        )
    finally:
        for benchmark in benchmarks:
            benchmark.teardown()


@pytest.mark.parametrize("changed_phase", PHASES)
def test_disaggregated_comparison_rejects_masked_weight_change(changed_phase: str) -> None:
    baseline, optimized = BaselineDisaggregatedBenchmark(), OptimizedDisaggregatedBenchmark()
    try:
        for benchmark in (baseline, optimized):
            _setup_cpu_benchmark(benchmark, seed=42)
        with torch.no_grad():
            for model in (baseline.model, optimized.prefill_model, optimized.decode_model):
                model.fc2.weight[:, 0].zero_()
        for benchmark in (baseline, optimized):
            _run_and_capture(benchmark)
        assert require_matching_python_inputs(baseline, optimized)["input_values_match"] is True

        replica = optimized.prefill_model if changed_phase == "prefill" else optimized.decode_model
        with torch.no_grad():
            replica.fc1.weight[0, 0].add_(4)
        for benchmark in (baseline, optimized):
            _run_and_capture(benchmark)

        torch.testing.assert_close(baseline.get_verify_output(), optimized.get_verify_output(), rtol=0.0, atol=0.0)
        with pytest.raises(VerifiedComparisonError) as error:
            require_matching_python_inputs(baseline, optimized)
        assert error.value.code == "input_values_mismatch"
        assert error.value.evidence["mismatched_inputs"] == [f"{changed_phase}.fc1.weight"]
    finally:
        baseline.teardown()
        optimized.teardown()


def test_disaggregated_receipt_keeps_the_consumed_cached_weight() -> None:
    benchmark = OptimizedDisaggregatedBenchmark()
    try:
        _setup_cpu_benchmark(benchmark, seed=42)
        _run_and_capture(benchmark)
        expected_output = benchmark.get_verify_output()
        original_weight = benchmark.prefill_model.fc1.weight.detach()
        replacement = torch.nn.Parameter(torch.zeros_like(original_weight))
        benchmark.prefill_model.fc1.weight = replacement

        _run_and_capture(benchmark)

        receipt = benchmark.get_verify_inputs()["prefill.fc1.weight"]
        assert receipt.data_ptr() == original_weight.data_ptr()
        assert receipt.data_ptr() != replacement.data_ptr()
        torch.testing.assert_close(benchmark.get_verify_output(), expected_output, rtol=0.0, atol=0.0)
    finally:
        benchmark.teardown()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="CPU Gloo is required for DDP wrapping")
def test_disaggregated_ddp_phase_parameters_use_the_unwrapped_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    baseline, optimized = BaselineDisaggregatedBenchmark(), OptimizedDisaggregatedBenchmark()
    group_started = False
    try:
        for benchmark in (baseline, optimized):
            _setup_cpu_benchmark(benchmark, seed=42)
        store = dist.FileStore(str(tmp_path / "disaggregated-cpu-ddp"), 1)
        dist.init_process_group("gloo", store=store, world_size=1, rank=0)
        group_started = True
        baseline.model = torch.nn.parallel.DistributedDataParallel(baseline.model)
        optimized.prefill_model = torch.nn.parallel.DistributedDataParallel(optimized.prefill_model)
        optimized.decode_model = torch.nn.parallel.DistributedDataParallel(optimized.decode_model)
        for benchmark in (baseline, optimized):
            benchmark.is_distributed = True
            _run_and_capture(benchmark)

        assert require_matching_python_inputs(baseline, optimized)["input_values_match"] is True
        torch.testing.assert_close(baseline.get_verify_output(), optimized.get_verify_output(), rtol=1e-5, atol=1e-5)
    finally:
        if group_started:
            dist.destroy_process_group()
        baseline.teardown()
        optimized.teardown()
