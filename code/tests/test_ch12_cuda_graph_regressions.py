"""Host-only source contracts for Chapter 12 CUDA graph lifetime rules.

Actual CUDA compilation and runtime acceptance remain in tests/cuda.
"""

import shutil
import subprocess
from pathlib import Path

import pytest
import torch

from ch12.baseline_cuda_graphs_conditional import (
    CONDITIONAL_ELEMENTS,
    BaselineCudaGraphsConditionalBenchmark,
)
from ch12.cuda_graphs_verification import require_measured_iteration_count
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


def test_cuda_graph_uses_the_same_order_and_iteration_limit_in_both_launch_paths() -> None:
    text = source("ch12/cuda_extensions/cuda_graphs_kernels.cu")
    separate = text.split("void separate_kernel_launches(", 1)[1].split("void graph_replay(", 1)[0]
    replay = text.split("void graph_replay(", 1)[1].split("PYBIND11_MODULE", 1)[0]
    for path in (separate, replay):
        body = path.split("for (int i = 0; i < iterations; ++i)", 1)[1].split("CHECK_CUDA", 1)[0]
        positions = [body.index(f"kernel_{name}_kernel<<<") for name in ("a", "b", "c")]
        assert body.count("<<<") == 3
        assert positions == sorted(positions)
        assert "iterations > 0 && iterations <= kMaxGraphIterations" in path
    assert "input.data_ptr<float>(), data.data_ptr<float>(), n, i);" in separate
    assert "input_ptr, data_ptr, n, i);" in replay


@pytest.fixture(scope="module")
def graph_stage_driver(tmp_path_factory: pytest.TempPathFactory) -> Path:
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("A host C++ compiler is required")
    folder = tmp_path_factory.mktemp("ch12-graph-stages")
    text = source("ch12/cuda_extensions/cuda_graphs_kernels.cu")
    kernels = text[text.index("constexpr int kMaxGraphIterations") : text.index("static void validate_buffers")]
    driver = folder / "graph_stage_driver.cpp"
    driver.write_text(
        """
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#define __global__
struct Index { int x; };
Index blockIdx{0}, blockDim{4}, threadIdx{0};
"""
        + kernels
        + """
int main(int argc, char** argv) {
    const int omitted = std::stoi(argv[1]);
    const int skip_iteration = std::stoi(argv[2]);
    const bool upper_bound = argc > 3;
    constexpr int length = 4;
    std::array<float, length> input{0.0f, 0.25f, 0.5f, 0.75f};
    std::array<float, length> output;
    output.fill(std::numeric_limits<float>::quiet_NaN());
    const int iterations = upper_bound ? kMaxGraphIterations : 7;
    const int first = upper_bound ? iterations - 1 : 0;
    if (upper_bound) output[0] = static_cast<float>(first);
    for (int i = first; i < iterations; ++i) {
        const bool omit_here = i == skip_iteration || (skip_iteration == -1 && i < iterations - 1);
        if (!omit_here || omitted != 1) {
            for (threadIdx.x = 0; threadIdx.x < length; ++threadIdx.x)
                kernel_a_kernel(input.data(), output.data(), length, i);
        }
        if (!omit_here || (omitted != 2 && omitted != 4)) {
            for (threadIdx.x = 0; threadIdx.x < length; ++threadIdx.x)
                kernel_b_kernel(output.data(), length);
        }
        if (!omit_here || (omitted != 3 && omitted != 4)) {
            for (threadIdx.x = 0; threadIdx.x < length; ++threadIdx.x)
                kernel_c_kernel(output.data(), length);
        }
    }
    for (const auto value : output)
        std::cout << std::setprecision(std::numeric_limits<float>::max_digits10) << value << '\\n';
}
""",
        encoding="utf-8",
    )
    binary = folder / "graph_stage_driver"
    subprocess.run([compiler, "-std=c++17", "-O2", str(driver), "-o", str(binary)], check=True)
    return binary


def _read_graph_stage_output(driver: Path, omitted: int, iteration: int, *args: str) -> torch.Tensor:
    output = subprocess.check_output([str(driver), str(omitted), str(iteration), *args], text=True)
    return torch.tensor([float(value) for value in output.splitlines()], dtype=torch.float32)


def test_graph_stages_preserve_payload_and_exact_count(graph_stage_driver: Path) -> None:
    output = _read_graph_stage_output(graph_stage_driver, 0, 0)
    require_measured_iteration_count(output, 7)
    inputs = torch.tensor([0.25, 0.5, 0.75])
    first_stage = inputs * 1.1 + 0.1
    expected = (first_stage.square() + 1).sqrt().mul(0.1).sin()
    torch.testing.assert_close(output[1:], expected)

    limit = _read_graph_stage_output(graph_stage_driver, 0, 0, "upper_bound")
    require_measured_iteration_count(limit, 1 << 24)
    assert torch.equal(limit[1:], output[1:])


@pytest.mark.parametrize("omitted", [1, 2, 3, 4], ids=["A", "B", "C", "B-and-C"])
@pytest.mark.parametrize("iteration", [0, 3, 6, -1], ids=["first", "middle", "last", "except-last"])
def test_graph_stage_omissions_reject_even_unchanged_payload(
    graph_stage_driver: Path, omitted: int, iteration: int,
) -> None:
    output = _read_graph_stage_output(graph_stage_driver, omitted, iteration)
    if iteration != 6:
        complete = _read_graph_stage_output(graph_stage_driver, 0, 0)
        assert torch.equal(output[1:], complete[1:])
    with pytest.raises(RuntimeError, match="Timed CUDA-graph workload completed"):
        require_measured_iteration_count(output, 7)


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
