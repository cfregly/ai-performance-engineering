"""Regression coverage for the Chapter 17 and 18 F2 output policies."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import pytest
import torch

from ch17.baseline_dynamic_routing import BaselineDynamicRoutingBenchmark
from ch17.baseline_inference_full import BaselineInferenceFullBenchmark
from ch17.baseline_routing_static import BaselineRoutingStaticBenchmark
from ch17.optimized_dynamic_routing import OptimizedDynamicRoutingBenchmark
from ch17.optimized_inference_full import OptimizedInferenceFullBenchmark
from ch17.optimized_routing_static import OptimizedRoutingStaticBenchmark
from ch18.baseline_tensor_cores import BaselineTensorCoresBenchmark
from ch18.optimized_tensor_cores import OptimizedTensorCoresBenchmark
from core.benchmark.verify_runner import VerifyConfig
from tests.protection_test_utils import make_runner, preserve_rng_state


def _clone_tree(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, dict):
        return {name: _clone_tree(tensor) for name, tensor in value.items()}
    raise TypeError(f"Unsupported verification value {type(value)}")


def _dynamic_snapshot(benchmark_type: type, seed: int = 42) -> dict[str, Any]:
    random.seed(seed)
    torch.manual_seed(seed)
    benchmark = benchmark_type()
    benchmark.device = torch.device("cpu")
    benchmark.batch_size = 64
    try:
        benchmark.setup()
        benchmark.benchmark_fn()
        benchmark.capture_verification_payload()
        return {
            "inputs": _clone_tree(benchmark.get_verify_inputs()),
            "decisions": benchmark.get_verify_output(),
            "aggregates": benchmark.output.detach().clone(),
            "tolerance": benchmark.get_output_tolerance(),
        }
    finally:
        benchmark.teardown()


def _static_snapshot(benchmark_type: type, seed: int = 42, *, force_zero_ids: bool = False) -> dict[str, Any]:
    torch.manual_seed(seed)
    benchmark = benchmark_type()
    benchmark.device = torch.device("cpu")
    benchmark.batch_size = 2
    benchmark.hidden_dim = 16
    benchmark.num_layers = 3
    benchmark.requests_per_iteration = 7
    benchmark.num_routes = 5
    try:
        benchmark.setup()
        benchmark.prepare_timed_iteration()
        assert torch.all(benchmark.route_ids == -1)
        benchmark.benchmark_fn()
        if force_zero_ids:
            benchmark.route_ids.zero_()
        benchmark.capture_verification_payload()
        return {
            "inputs": _clone_tree(benchmark.get_verify_inputs()),
            "outputs": _clone_tree(benchmark.get_verify_output()),
            "tolerance": benchmark.get_output_tolerance(),
        }
    finally:
        benchmark.teardown()


def _inference_snapshot(benchmark_type: type, seed: int = 42) -> dict[str, Any]:
    torch.manual_seed(seed)
    benchmark = benchmark_type()
    benchmark.device = torch.device("cpu")
    benchmark.batch_size = 2
    benchmark.hidden_dim = 16
    benchmark.num_layers = 4
    benchmark.identity_start_layer = 2
    if isinstance(benchmark, OptimizedInferenceFullBenchmark):
        benchmark.exit_layer = 2
    try:
        benchmark.setup()
        benchmark.benchmark_fn()
        benchmark.capture_verification_payload()
        return {
            "inputs": _clone_tree(benchmark.get_verify_inputs()),
            "output": benchmark.get_verify_output(),
            "tolerance": benchmark.get_output_tolerance(),
        }
    finally:
        benchmark.teardown()


def _tensor_core_snapshot(benchmark_type: type, seed: int = 42) -> dict[str, Any]:
    torch.manual_seed(seed)
    benchmark = benchmark_type()
    benchmark.device = torch.device("cpu")
    benchmark.size = 32
    try:
        benchmark.setup()
        benchmark.benchmark_fn()
        benchmark.capture_verification_payload()
        return {
            "inputs": _clone_tree(benchmark.get_verify_inputs()),
            "output": benchmark.get_verify_output(),
        }
    finally:
        benchmark.teardown()


def _tiny_dynamic_benchmark(benchmark_type: type):
    benchmark = benchmark_type()
    benchmark.device = torch.device("cpu")
    benchmark.batch_size = 64
    return benchmark


def _tiny_static_benchmark(benchmark_type: type):
    benchmark = benchmark_type()
    benchmark.device = torch.device("cpu")
    benchmark.batch_size = 2
    benchmark.hidden_dim = 16
    benchmark.num_layers = 3
    benchmark.requests_per_iteration = 7
    benchmark.num_routes = 5
    return benchmark


def _tiny_inference_benchmark(benchmark_type: type):
    benchmark = benchmark_type()
    benchmark.device = torch.device("cpu")
    benchmark.batch_size = 2
    benchmark.hidden_dim = 16
    benchmark.num_layers = 4
    benchmark.identity_start_layer = 2
    if isinstance(benchmark, OptimizedInferenceFullBenchmark):
        benchmark.exit_layer = 2
    return benchmark


def test_ch17_pairs_pass_strict_real_output_verification(tmp_path: Path) -> None:
    cases = (
        (
            "dynamic",
            _tiny_dynamic_benchmark(BaselineDynamicRoutingBenchmark),
            _tiny_dynamic_benchmark(OptimizedDynamicRoutingBenchmark),
        ),
        (
            "static",
            _tiny_static_benchmark(BaselineRoutingStaticBenchmark),
            _tiny_static_benchmark(OptimizedRoutingStaticBenchmark),
        ),
        (
            "inference",
            _tiny_inference_benchmark(BaselineInferenceFullBenchmark),
            _tiny_inference_benchmark(OptimizedInferenceFullBenchmark),
        ),
    )

    with preserve_rng_state():
        for name, baseline, optimized in cases:
            result = make_runner(tmp_path / name).verify_pair(
                baseline,
                optimized,
                VerifyConfig(),
            )
            assert result.passed, result.reason
            assert result.comparison_details is not None
            assert result.comparison_details.tolerance_used is not None
            assert result.comparison_details.tolerance_used.rtol == 0.0
            assert result.comparison_details.tolerance_used.atol == 0.0
            assert result.details["input_checks"] == {
                "input_values_match": True,
                "fresh_seed_rerun_completed": True,
                "jitter_exercised": True,
            }


def test_dynamic_routing_verifies_each_request_decision_exactly() -> None:
    with preserve_rng_state():
        baseline = _dynamic_snapshot(BaselineDynamicRoutingBenchmark)
        optimized = _dynamic_snapshot(OptimizedDynamicRoutingBenchmark)

    assert baseline["tolerance"] == optimized["tolerance"] == (0.0, 0.0)
    assert baseline["inputs"].keys() == {
        "queue_length_table",
        "active_queue_lengths",
        "request_features",
        "routing_policy",
    }
    for name in baseline["inputs"]:
        torch.testing.assert_close(
            baseline["inputs"][name],
            optimized["inputs"][name],
            rtol=0,
            atol=0,
        )

    decisions = baseline["decisions"]
    torch.testing.assert_close(decisions, optimized["decisions"], rtol=0, atol=0)
    assert decisions.shape == (64,)
    assert set(decisions.tolist()) <= {0, 1, 2}

    expected_aggregates = torch.tensor(
        [
            float(torch.count_nonzero(decisions)),
            float(torch.count_nonzero(decisions == 0)),
            float(torch.count_nonzero(decisions == 2)),
        ]
    )
    torch.testing.assert_close(baseline["aggregates"], expected_aggregates, rtol=0, atol=0)

    different_decisions = decisions.roll(1)
    assert not torch.equal(decisions, different_decisions)
    assert torch.equal(
        torch.bincount(decisions.to(torch.int64), minlength=3),
        torch.bincount(different_decisions.to(torch.int64), minlength=3),
    )
    assert torch.allclose(torch.zeros_like(decisions), decisions, rtol=0.1, atol=10.0)
    assert not torch.equal(torch.zeros_like(decisions), decisions)


def test_static_routing_captures_route_ids_and_model_output_exactly() -> None:
    with preserve_rng_state():
        baseline = _static_snapshot(BaselineRoutingStaticBenchmark)
        optimized = _static_snapshot(OptimizedRoutingStaticBenchmark)

    assert baseline["tolerance"] == optimized["tolerance"] == (0.0, 0.0)
    assert baseline["inputs"].keys() == optimized["inputs"].keys()
    expected_parameters = {
        f"parameter.layers.{layer}.{name}" for layer in range(3) for name in ("weight", "bias")
    } | {"parameter.output.weight", "parameter.output.bias"}
    assert baseline["inputs"].keys() == {"verify_input", "route_scores"} | expected_parameters
    for name in baseline["inputs"]:
        torch.testing.assert_close(
            baseline["inputs"][name],
            optimized["inputs"][name],
            rtol=0,
            atol=0,
        )
    assert baseline["outputs"].keys() == {"route_ids", "model_output"}
    for name in baseline["outputs"]:
        torch.testing.assert_close(
            baseline["outputs"][name],
            optimized["outputs"][name],
            rtol=0,
            atol=0,
        )

    assert baseline["outputs"]["route_ids"].tolist() == [2, 3, 4, 0, 1, 2, 3]
    model_output = baseline["outputs"]["model_output"]
    assert torch.allclose(torch.zeros_like(model_output), model_output, rtol=0.5, atol=5.0)
    assert not torch.equal(torch.zeros_like(model_output), model_output)


@pytest.mark.parametrize("benchmark_type", (
    BaselineRoutingStaticBenchmark,
    OptimizedRoutingStaticBenchmark,
))
def test_static_routing_rejects_a_constant_router(benchmark_type: type) -> None:
    with preserve_rng_state(), pytest.raises(RuntimeError, match="selected a route below the maximum score"):
        _static_snapshot(benchmark_type, force_zero_ids=True)


@pytest.mark.parametrize("seed", (42, 1042))
def test_inference_full_identity_tail_is_exact_on_cpu(seed: int) -> None:
    with preserve_rng_state():
        baseline = _inference_snapshot(BaselineInferenceFullBenchmark, seed)
        optimized = _inference_snapshot(OptimizedInferenceFullBenchmark, seed)

    assert baseline["tolerance"] == optimized["tolerance"] == (0.0, 0.0)
    torch.testing.assert_close(
        baseline["inputs"]["input"],
        optimized["inputs"]["input"],
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(baseline["output"], optimized["output"], rtol=0, atol=0)
    assert torch.allclose(
        torch.zeros_like(baseline["output"]),
        baseline["output"],
        rtol=0.5,
        atol=5.0,
    )
    assert not torch.equal(torch.zeros_like(baseline["output"]), baseline["output"])


def test_tensor_core_pair_stays_unavailable_without_b200_error_calibration() -> None:
    with preserve_rng_state():
        baseline = _tensor_core_snapshot(BaselineTensorCoresBenchmark)
        optimized = _tensor_core_snapshot(OptimizedTensorCoresBenchmark)

    for name in baseline["inputs"]:
        torch.testing.assert_close(
            baseline["inputs"][name],
            optimized["inputs"][name],
            rtol=0,
            atol=0,
        )
    assert not torch.equal(baseline["output"], optimized["output"])
    assert torch.allclose(
        baseline["output"],
        optimized["output"],
        rtol=0.5,
        atol=5.0,
    )

    reference = torch.tensor([-12.0, -9.0, -1.0, 0.5, 11.0])
    selectively_zeroed = reference.clone()
    selectively_zeroed[reference.abs() <= 10.0] = 0.0
    assert not torch.equal(reference, selectively_zeroed)
    assert torch.allclose(selectively_zeroed, reference, rtol=0.5, atol=5.0)

    reason = BaselineTensorCoresBenchmark.comparison_unavailable_reason
    assert reason == OptimizedTensorCoresBenchmark.comparison_unavailable_reason
    assert "matched B200 calibration" in reason
