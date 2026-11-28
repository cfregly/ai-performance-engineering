"""Exercise storage-backed inputs and delivered output."""

from pathlib import Path

import numpy as np
import pytest
import torch

from ch05.baseline_ai import BaselineAIBenchmark
from ch05.baseline_storage_cpu import BaselineStorageCpuBenchmark
from ch05.optimized_ai import OptimizedAIBenchmark
from ch05.optimized_storage_cpu import OptimizedStorageCpuBenchmark
from core.harness.benchmark_harness import BenchmarkConfig, BenchmarkHarness, BenchmarkMode


@pytest.mark.parametrize("benchmark_type", [BaselineAIBenchmark, OptimizedAIBenchmark])
def test_verification_input_changes_the_storage_batch_consumed_on_rerun(benchmark_type):
    benchmark = benchmark_type()
    benchmark.device = torch.device("cpu")
    benchmark.num_blocks = 3
    benchmark.batch = 4
    benchmark.hidden = 8
    benchmark.setup()
    input_path = Path(benchmark.inputs_path)
    try:
        benchmark.benchmark_fn()
        benchmark.capture_verification_payload()
        before = benchmark.get_verify_output()
        declared = benchmark.get_verify_inputs()["inputs"]
        stored_before = np.load(input_path).copy()
        torch.testing.assert_close(declared, torch.from_numpy(stored_before[-1]))

        with torch.no_grad():
            declared.add_(torch.linspace(-1, 1, declared.numel()).reshape_as(declared))
        stored_after = np.load(input_path)
        np.testing.assert_array_equal(stored_after[:-1], stored_before[:-1])
        torch.testing.assert_close(declared, torch.from_numpy(stored_after[-1]))
        assert not np.array_equal(stored_after[-1], stored_before[-1])

        benchmark.benchmark_fn()
        benchmark.capture_verification_payload()
        after = benchmark.get_verify_output()
        assert not torch.equal(before, after)
        with torch.inference_mode():
            expected = benchmark.block(torch.from_numpy(stored_after[-1])).clone()
        torch.testing.assert_close(after, expected, rtol=0, atol=0)
    finally:
        benchmark.teardown()
    assert not input_path.exists()


def test_storage_pipeline_pair_still_matches_after_changing_the_final_source_batch():
    benchmarks = [BaselineAIBenchmark(), OptimizedAIBenchmark()]
    outputs = []
    try:
        for benchmark in benchmarks:
            torch.manual_seed(42)
            benchmark.device = torch.device("cpu")
            benchmark.num_blocks = 3
            benchmark.batch = 4
            benchmark.hidden = 8
            benchmark.setup()
            benchmark.benchmark_fn()
            benchmark.capture_verification_payload()
            benchmark.get_verify_inputs()["inputs"].mul_(1.1)
            benchmark.benchmark_fn()
            benchmark.capture_verification_payload()
            outputs.append(benchmark.get_verify_output())
        torch.testing.assert_close(outputs[0], outputs[1], rtol=1e-3, atol=1e-3)
    finally:
        for benchmark in benchmarks:
            benchmark.teardown()


@pytest.mark.parametrize("benchmark_type", [BaselineAIBenchmark, OptimizedAIBenchmark])
def test_harness_seed_controls_storage_input_and_model_output(benchmark_type):
    inputs, outputs = [], []
    for seed in (42, 1042):
        torch.manual_seed(seed)
        benchmark = benchmark_type()
        benchmark.device = torch.device("cpu")
        benchmark.num_blocks = 3
        benchmark.batch = 4
        benchmark.hidden = 8
        benchmark.setup()
        try:
            benchmark.benchmark_fn()
            benchmark.capture_verification_payload()
            inputs.append(benchmark.get_verify_inputs()["inputs"].clone())
            outputs.append(benchmark.get_verify_output())
        finally:
            benchmark.teardown()
    assert not torch.equal(inputs[0], inputs[1])
    assert not torch.equal(outputs[0], outputs[1])


@pytest.fixture
def cpu_storage_allocators(monkeypatch):
    allocate = torch.empty

    def cpu_empty(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return allocate(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", cpu_empty)


@pytest.mark.parametrize("benchmark_type", [BaselineStorageCpuBenchmark, OptimizedStorageCpuBenchmark])
@pytest.mark.parametrize("fault", [None, "unwritten_tail", "stale_sum"])
def test_storage_timer_rejects_incomplete_first_sample(monkeypatch, cpu_storage_allocators, benchmark_type, fault):
    copy = torch.Tensor.copy_
    sum_tensor = torch.sum

    class ObservedStorage(benchmark_type):
        def __init__(self):
            super().__init__()
            self.size = 1024
            self.samples = 0

        def prepare_timed_iteration(self):
            super().prepare_timed_iteration()
            self.samples += 1

        def benchmark_fn(self):
            if self.samples != 1 or fault is None:
                return super().benchmark_fn()
            with monkeypatch.context() as context:
                if fault == "unwritten_tail":
                    destination = getattr(self, "_device_buffer", None)
                    if destination is None:
                        destination = self.device_buffer

                    def leave_tail_unwritten(tensor, source, *args, **kwargs):
                        if tensor is destination:
                            return copy(tensor[:-1], source[:-1], *args, **kwargs)
                        return copy(tensor, source, *args, **kwargs)

                    context.setattr(torch.Tensor, "copy_", leave_tail_unwritten)
                else:
                    def leave_old_sum(*args, **kwargs):
                        if kwargs.get("out") is self._output_buffer:
                            return self._output_buffer
                        return sum_tensor(*args, **kwargs)

                    context.setattr(torch, "sum", leave_old_sum)
                return super().benchmark_fn()

    benchmark = ObservedStorage()
    benchmark.device = torch.device("cpu")
    config = BenchmarkConfig(
        device=torch.device("cpu"), iterations=2, warmup=5, adaptive_iterations=False,
        use_subprocess=False, enable_memory_tracking=False, enable_profiling=False,
        detect_setup_precomputation=False, enforce_environment_validation=False, lock_gpu_clocks=False,
        validity_profile="portable",
    )
    result = BenchmarkHarness(mode=BenchmarkMode.CUSTOM, config=config).benchmark(benchmark)

    if fault is None:
        assert result.errors == []
        assert result.timing.iterations == 2
        assert benchmark.samples == 2
    else:
        assert benchmark.samples == 1
        assert result.timing.iterations == 0
        expected = "Timed storage read" if fault == "unwritten_tail" else "Timed storage reduction"
        assert any(expected in error for error in result.errors)


@pytest.mark.parametrize("benchmark_type", [BaselineStorageCpuBenchmark, OptimizedStorageCpuBenchmark])
def test_storage_validation_reads_the_new_values_after_input_perturbation(cpu_storage_allocators, benchmark_type):
    benchmark = benchmark_type()
    benchmark.device = torch.device("cpu")
    benchmark.size = 128
    benchmark.setup()
    try:
        benchmark.prepare_timed_iteration()
        benchmark.benchmark_fn()
        benchmark.capture_verification_payload()
        original = benchmark.get_verify_output()["data"].clone()
        declared_input = benchmark.get_verify_inputs()["data"]
        declared_input.add_(1.0)
        expected = declared_input.clone()

        benchmark.prepare_timed_iteration()
        benchmark.benchmark_fn()
        benchmark.capture_verification_payload()

        output = benchmark.get_verify_output()
        assert not torch.equal(output["data"], original)
        torch.testing.assert_close(output["data"], expected, rtol=0.0, atol=0.0)
        torch.testing.assert_close(output["sum"], expected.sum(dim=0, keepdim=True), rtol=0.0, atol=0.0)
    finally:
        benchmark.teardown()
