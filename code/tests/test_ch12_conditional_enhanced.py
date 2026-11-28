"""Contracts for the enhanced host-dispatch versus conditional-graph pair."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest
import torch

from core.harness.benchmark_harness import BaseBenchmark

CODE_ROOT = Path(__file__).parents[1]
CHAPTER_ROOT = CODE_ROOT / "ch12"


def _source(name: str) -> str:
    return (CHAPTER_ROOT / name).read_text()


def test_enhanced_conditional_wrappers_share_complete_capture_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(BaseBenchmark, "_resolve_device", lambda self: torch.device("cpu"))
    benchmarks = [
        importlib.import_module(
            f"ch12.{arm}_cuda_graphs_conditional_enhanced"
        ).get_benchmark()
        for arm in ("baseline", "optimized")
    ]

    assert benchmarks[0].get_input_signature() == benchmarks[1].get_input_signature()
    assert benchmarks[0]._workload_params == benchmarks[1]._workload_params == {
        "N": 1 << 16,
        "warmup_iterations": 10,
        "timed_iterations": 5000,
        "dtype": "float32",
    }
    assert benchmarks[0].capture_spec == benchmarks[1].capture_spec
    assert benchmarks[0].capture_spec is not None
    assert tuple(spec.name for spec in benchmarks[0].capture_spec.inputs) == ("x",)
    assert tuple(spec.name for spec in benchmarks[0].capture_spec.outputs) == (
        "y",
        "branch_trace",
        "launch_count",
    )
    assert benchmarks[0].capture_spec.outputs[1].shape == (5000,)
    assert benchmarks[0].capture_spec.outputs[1].dtype == "int32"
    assert benchmarks[0].capture_spec.outputs[2].shape == (1,)
    assert benchmarks[0].capture_spec.outputs[2].dtype == "int32"


def test_shared_enhanced_workload_keeps_mixed_input_sensitive_schedule() -> None:
    header = _source("cuda_graphs_conditional_enhanced_workload.cuh")
    assert "constexpr int kElements = 1 << 16;" in header
    assert "constexpr int kWarmupIterations = 10;" in header
    assert "constexpr int kTimedIterations = 5000;" in header
    assert "branch_for(const float* x, int launch)" in header
    assert "branch_trace[launch] = branch;" in header
    assert "expensive_branch_kernel" in header
    assert "cheap_branch_kernel" in header
    assert header.count("y[index] = fmaf") == 2
    assert "++(*launch_index);" in header

    def input_value(index: int) -> float:
        return 0.25 + ((index * 17 + 3) % 257) / 1024.0

    trace = []
    for launch in range(5000):
        sample_index = (launch * 131 + 17) & ((1 << 16) - 1)
        bucket = int(input_value(sample_index) * 1024.0)
        trace.append((bucket + launch) & 1)
    assert 0 < sum(trace) < len(trace)
    assert len(set(trace)) == 2


def test_baseline_enhanced_path_dispatches_the_shared_device_predicate_on_host() -> None:
    source = _source("baseline_cuda_graphs_conditional_enhanced.cu")
    assert "record_predicate_kernel<<<1, 1, 0, stream>>>" in source
    assert "cudaMemcpyDeviceToHost" in source
    assert "cudaStreamSynchronize(stream)" in source
    assert "if (*host_condition != 0)" in source
    assert "expensive_branch_kernel<<<grid, block, 0, stream>>>" in source
    assert "cheap_branch_kernel<<<grid, block, 0, stream>>>" in source
    assert "advance_launch_kernel<<<1, 1, 0, stream>>>" in source
    assert source.count("reset_state(state, host_x, stream);") == 2
    assert source.rindex("reset_state(state, host_x, stream);") < source.index(
        "cudaEventRecord(start, stream)"
    )


def test_optimized_enhanced_path_uses_a_real_if_else_conditional_node() -> None:
    source = _source("optimized_cuda_graphs_conditional_enhanced.cu")
    compact = "".join(source.split())
    assert "#ifCUDA_VERSION>=12080" in compact
    assert "driver_version<12080" in compact
    assert "cudaGraphConditionalHandleCreate" in source
    assert "conditional_params.conditional.type=cudaGraphCondTypeIf;" in compact
    assert "conditional_params.conditional.size=2;" in compact
    assert "conditional_params.conditional.phGraph_out[0]" in source
    assert "conditional_params.conditional.phGraph_out[1]" in source
    assert "&expensive_node,expensive_body" in compact
    assert "&cheap_node,cheap_body" in compact
    assert "&advance_node,graph,&conditional_node,1" in compact
    assert "cudaStreamBeginCapture" not in source
    assert source.count("reset_state(state, host_x, stream);") == 2
    assert source.rindex("reset_state(state, host_x, stream);") < source.index(
        "cudaEventRecord(start, stream)"
    )


@pytest.mark.parametrize(
    "source_name",
    (
        "baseline_cuda_graphs_conditional_enhanced.cu",
        "optimized_cuda_graphs_conditional_enhanced.cu",
    ),
)
def test_enhanced_pair_materializes_exact_outputs_after_timing(
    source_name: str,
) -> None:
    source = _source(source_name)
    timing_end = source.index("cudaEventElapsedTime")
    validation = source.index("validate_branch_trace")
    capture = source.index("if (aisp_capture::enabled())")
    assert timing_end < validation < capture
    assert '"output", "y", "float32"' in source
    assert '"output", "branch_trace", "int32"' in source
    assert '"output", "launch_count", "int32"' in source
    assert "final_launch_count" in source
    repeats = source.index('std::printf("AISP_TIMED_REPEATS: %d\\n", final_launch_count);')
    assert timing_end < repeats < capture


def test_enhanced_make_targets_depend_on_the_shared_workload_header() -> None:
    makefile = _source("Makefile")
    for arm in ("baseline", "optimized"):
        dependency = (
            f"{arm}_cuda_graphs_conditional_enhanced$(SUFFIX) "
            f"{arm}_cuda_graphs_conditional_enhanced_verify$(SUFFIX):"
        )
        assert dependency in makefile
    assert makefile.count("cuda_graphs_conditional_enhanced_workload.cuh") == 2
