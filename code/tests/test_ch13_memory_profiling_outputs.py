from __future__ import annotations

import pytest
import torch

from ch13.baseline_memory_profiling import BaselineMemoryProfilingBenchmark
from ch13.optimized_memory_profiling import OptimizedMemoryProfilingBenchmark
from core.benchmark.verification import hash_verification_inputs
from core.benchmark.verify_runner import VerifyRunner


def test_memory_profiling_verifies_gradients_from_the_measured_backward_pass(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    arms = (BaselineMemoryProfilingBenchmark(), OptimizedMemoryProfilingBenchmark())
    try:
        with torch.random.fork_rng(devices=[]):
            for arm in arms:
                torch.manual_seed(42)
                arm.device = torch.device("cpu")
                arm.batch_size = 2
                arm.hidden_dim = 8
                arm.setup()
                arm.benchmark_fn()
                arm.capture_verification_payload()

        baseline, optimized = arms
        assert hash_verification_inputs(baseline.get_verify_inputs()) == hash_verification_inputs(
            optimized.get_verify_inputs()
        )
        outputs = baseline.get_verify_output()
        checkpointed_outputs = optimized.get_verify_output()
        runner = VerifyRunner()
        assert runner.compare_perf_outputs(
            outputs, checkpointed_outputs, baseline.get_output_tolerance()
        ).passed
        assert set(outputs) == {
            "loss", "predictions", "gradient.fc1.weight", "gradient.fc1.bias",
            "gradient.fc2.weight", "gradient.fc2.bias",
        }

        optimized.model.fc1.weight.grad = None
        with pytest.raises(RuntimeError, match="did not produce a gradient for fc1.weight"):
            optimized.capture_verification_payload()
    finally:
        for arm in arms:
            arm.teardown()
