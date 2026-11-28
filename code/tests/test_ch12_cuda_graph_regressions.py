"""Host-only source contracts for Chapter 12 CUDA graph lifetime rules.

Actual CUDA compilation and runtime acceptance remain in tests/cuda.
"""

from pathlib import Path

import pytest

from ch12.baseline_cuda_graphs_conditional import (
    CONDITIONAL_ELEMENTS,
    BaselineCudaGraphsConditionalBenchmark,
)
from ch12.optimized_cuda_graphs_conditional import OptimizedCudaGraphsConditionalBenchmark

CODE = Path(__file__).resolve().parents[1]


def source(path: str) -> str:
    return (CODE / path).read_text()


def test_conditional_graph_populates_cuda_owned_if_else_bodies_after_node_creation() -> None:
    text = source("ch12/optimized_graph_conditional_runtime.cu")
    compact = "".join(text.split())

    # An IF node with an ELSE body (conditional.size = 2) needs CUDA 12.8.
    assert "#if CUDA_VERSION >= 12080" in text
    assert "#if CUDA_VERSION >= 12040" not in text
    assert "#if CUDART_VERSION >= 13000" in text
    assert "cudaGraphCondTypeWhile" not in text
    assert "cond_node_params.conditional.type=cudaGraphCondTypeIf;" in compact
    assert "cond_node_params.conditional.size=2;" in compact
    assert ".conditional.phGraph_out=" not in compact
    assert "cudaGraphDestroy(if_body)" not in text

    add_conditional = compact.index("cudaGraphAddNode(&cond_node,graph,")
    get_body = compact.index("cudaGraph_tif_body=cond_node_params.conditional.phGraph_out[0];")
    get_else_body = compact.index(
        "cudaGraph_telse_body=cond_node_params.conditional.phGraph_out[1];"
    )
    populate_body = compact.index(
        "cudaGraphAddKernelNode(&expensive_node,if_body,nullptr,0,&expensive_params)"
    )
    populate_else_body = compact.index(
        "cudaGraphAddKernelNode(&cheap_node,else_body,nullptr,0,&cheap_params)"
    )
    assert add_conditional < get_body < get_else_body < populate_body < populate_else_body


def test_cuda_graph_cache_keys_capture_on_both_tensor_pointers() -> None:
    text = source("ch12/cuda_extensions/cuda_graphs_kernels.cu")
    graph_replay = text.split("void graph_replay", 1)[1].split("PYBIND11_MODULE", 1)[0]
    compact = "".join(graph_replay.split())

    assert "float*data_ptr=nullptr;" in "".join(
        text.split("struct GraphCache", 1)[1].split("};", 1)[0].split()
    )
    assert "float*constdata_ptr=data.data_ptr<float>();" in compact
    assert "constfloat*constinput_ptr=input.data_ptr<float>();" in compact
    assert "(g_graph_cache.data_ptr!=data_ptr)" in compact
    assert "(g_graph_cache.input_ptr!=input_ptr)" in compact
    assert compact.count(">(data_ptr,n);") == 2
    assert ">(input_ptr,data_ptr,n,i);" in compact
    assert "g_graph_cache.data_ptr=data_ptr;" in compact
    assert "g_graph_cache.input_ptr=input_ptr;" in compact


def test_cuda_graph_output_counts_every_iteration_in_both_launch_paths() -> None:
    text = source("ch12/cuda_extensions/cuda_graphs_kernels.cu")
    compact = "".join(text.split())

    assert "data[0]=iteration==0?1.0f:data[0]+1.0f;" in compact
    assert compact.count("if(idx>0&&idx<n)") == 2
    assert "input.data_ptr<float>(),data.data_ptr<float>(),n,i);" in compact
    assert "input_ptr,data_ptr,n,i);" in compact
    assert compact.count('iterations>0&&iterations<=(1<<24)') == 2


@pytest.mark.parametrize(
    "benchmark_type",
    (BaselineCudaGraphsConditionalBenchmark, OptimizedCudaGraphsConditionalBenchmark),
)
def test_conditional_binary_declares_both_full_buffers_and_timed_count(benchmark_type) -> None:
    benchmark = benchmark_type()
    assert "always takes the expensive branch" in benchmark.comparison_unavailable_reason
    initial, = benchmark.capture_spec.inputs
    final, = benchmark.capture_spec.outputs
    assert (initial.name, final.name) == ("initial_values", "final_values")
    assert initial.shape == final.shape == (CONDITIONAL_ELEMENTS,)
    assert benchmark._workload_params["timed_iterations"] == 5000
    metadata = benchmark.get_workload_metadata()
    assert metadata.custom_units_per_iteration == float(CONDITIONAL_ELEMENTS)


def test_conditional_native_binaries_dump_after_timing() -> None:
    for name in ("baseline_cuda_graphs_conditional.cu", "optimized_cuda_graphs_conditional.cu"):
        text = source(f"ch12/{name}")
        assert 'std::printf("TIME_MS: %.9f\\n", ms / iterations_completed)' in text
        assert "--dump-output" in text and "OUTPUT_DUMPED: %zu" in text
        assert "std::fwrite(output.data(), sizeof(float), output.size(), file)" in text
        assert text.index("cudaEventElapsedTime") < text.rindex(
            "write_output_dump(dump_path, h_data)"
        )
        assert "if (idx == 0) ++(*iterations_completed)" in text
        assert "if (iterations_completed != ITERS)" in text
        assert text.index('std::printf("TIME_MS:') < text.index('"output", "final_values"')
