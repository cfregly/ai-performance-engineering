from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from core.harness.benchmark_harness import BenchmarkConfig, BenchmarkHarness
from labs.block_scaling.baseline_block_scaling import BaselineBlockScalingBenchmark
from labs.block_scaling import block_scaling_benchmarks
from labs.block_scaling.block_scaling_common import BlockScalingConfig
from labs.block_scaling.optimized_block_scaling import OptimizedBlockScalingBenchmark


def test_block_scaling_path_indicator_survives_numeric_metric_resolution(monkeypatch) -> None:
    monkeypatch.delenv("AISP_BLOCK_SCALING_DISABLE_GRAPH", raising=False)
    baseline = BaselineBlockScalingBenchmark()
    optimized = OptimizedBlockScalingBenchmark()
    harness = BenchmarkHarness(
        config=BenchmarkConfig(device=torch.device("cpu"), validity_profile="portable")
    )

    baseline_metrics = baseline.get_custom_metrics()
    optimized_metrics = optimized.get_custom_metrics()

    assert baseline_metrics == {
        "block_scaling.hardware_blockscaled": 0.0,
        "block_scaling.sf_vec_size": float(baseline.config.sf_vec_size),
    }
    assert optimized_metrics == {
        "block_scaling.hardware_blockscaled": 1.0,
        "block_scaling.sf_vec_size": float(optimized.config.sf_vec_size),
        "block_scaling.graph_replay": 0.0,
    }
    assert all(type(value) is float for value in baseline_metrics.values())
    assert all(type(value) is float for value in optimized_metrics.values())

    assert harness._resolve_custom_metrics(baseline) == baseline_metrics
    assert harness._resolve_custom_metrics(optimized) == optimized_metrics

    baseline_story = harness._resolve_story_metadata(baseline)
    optimized_story = harness._resolve_story_metadata(optimized)
    assert baseline_story is not None
    assert optimized_story is not None
    assert baseline_story["block_scaling.path"] == "software_dequant_bf16"
    assert optimized_story["block_scaling.path"] == "hardware_blockscaled_cutlass"
    assert optimized_story["block_scaling.execution_mode"] == "cuda_graph"


@pytest.mark.parametrize("missing_kernel", [False, True])
def test_requested_block_scaling_graph_cannot_time_eager(monkeypatch, missing_kernel: bool) -> None:
    monkeypatch.delenv("AISP_BLOCK_SCALING_DISABLE_GRAPH", raising=False)

    def fail_stream():
        raise RuntimeError("CUDA stream unavailable")

    def reject_eager():
        pytest.fail("Requested CUDA graph must never launch eagerly")

    monkeypatch.setattr(torch.cuda, "Stream", fail_stream)
    problem = SimpleNamespace(compiled_gemm=None if missing_kernel else object(), run_hardware=reject_eager)
    monkeypatch.setattr(block_scaling_benchmarks, "build_problem", lambda *_args, **_kwargs: problem)
    benchmark = OptimizedBlockScalingBenchmark()

    setup_error = "not compiled" if missing_kernel else "CUDA graph capture failed"
    with pytest.raises(RuntimeError, match=setup_error):
        benchmark.setup()
    with pytest.raises(RuntimeError, match="requires a captured CUDA graph"):
        benchmark.benchmark_fn()
    assert not benchmark.last_run_completed


def test_explicit_eager_block_scaling_launch_is_labeled(monkeypatch) -> None:
    monkeypatch.setenv("AISP_BLOCK_SCALING_DISABLE_GRAPH", "1")
    monkeypatch.setenv("AISP_BLOCK_SCALING_SKIP_VERIFY", "1")

    def reject_stream():
        pytest.fail("Explicit eager mode must never try to capture a graph")

    launches = []
    monkeypatch.setattr(torch.cuda, "Stream", reject_stream)
    a = torch.ones((2, 2))
    b = torch.eye(2)
    problem = SimpleNamespace(
        compiled_gemm=object(),
        run_hardware=lambda: launches.append("eager"),
        extract_hardware_output=lambda: (a @ b).unsqueeze(-1),
        baseline_a=a,
        baseline_b=b,
        baseline_sfa=torch.ones_like(a),
        baseline_sfb=torch.ones_like(b),
    )
    monkeypatch.setattr(block_scaling_benchmarks, "build_problem", lambda *_args, **_kwargs: problem)
    benchmark = OptimizedBlockScalingBenchmark()

    benchmark.device = torch.device("cpu")
    benchmark.config = BlockScalingConfig(mnkl=(2, 2, 2, 1))
    benchmark.setup()
    benchmark.benchmark_fn()
    benchmark.capture_verification_payload()

    assert launches == ["eager"]
    assert benchmark.get_verify_inputs()["eager_hardware_launch"].item() == 1
    assert benchmark.get_story_metadata()["block_scaling.execution_mode"] == "eager"
    assert benchmark.get_custom_metrics()["block_scaling.graph_replay"] == 0.0



def test_block_scaling_eager_cannot_qualify_under_the_graph_target(monkeypatch) -> None:
    monkeypatch.delenv("AISP_BLOCK_SCALING_DISABLE_GRAPH", raising=False)
    graph_baseline = BaselineBlockScalingBenchmark()
    graph_candidate = OptimizedBlockScalingBenchmark()
    assert not getattr(graph_baseline, "comparison_unavailable_reason", None)
    assert not getattr(graph_candidate, "comparison_unavailable_reason", None)

    monkeypatch.setenv("AISP_BLOCK_SCALING_DISABLE_GRAPH", "1")
    eager_baseline = BaselineBlockScalingBenchmark()
    eager_candidate = OptimizedBlockScalingBenchmark()
    assert eager_baseline.comparison_unavailable_reason == eager_candidate.comparison_unavailable_reason
    harness = BenchmarkHarness(config=BenchmarkConfig(device=torch.device("cpu")))
    result = harness.verify(eager_baseline, eager_candidate)

    assert not result.passed
    assert "COMPARISON_UNAVAILABLE:" in result.reason
    assert "labs.block_scaling.compare_block_scaling" in result.reason
