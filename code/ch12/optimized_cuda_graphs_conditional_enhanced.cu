// Device-dispatched IF/ELSE workload for the enhanced CUDA Graph comparison.

#include <cuda.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "../core/common/headers/cuda_capture.cuh"
#include "../core/common/headers/cuda_verify.cuh"
#include "../core/common/nvtx_utils.cuh"
#include "cuda_graphs_conditional_enhanced_workload.cuh"

#define CUDA_CHECK(call)                                                     \
  do {                                                                       \
    cudaError_t status = (call);                                             \
    if (status != cudaSuccess) {                                             \
      std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,     \
                    cudaGetErrorString(status));                              \
      std::exit(EXIT_FAILURE);                                               \
    }                                                                        \
  } while (0)

constexpr int kSkippedExitCode = 3;

#if CUDA_VERSION >= 12080

namespace workload = aisp_conditional_enhanced;

struct DeviceState {
    float* x = nullptr;
    float* y = nullptr;
    int* launch_index = nullptr;
    int* branch_trace = nullptr;
};

void reset_state(
    const DeviceState& state,
    const std::vector<float>& input,
    cudaStream_t stream
) {
    const size_t data_bytes = input.size() * sizeof(float);
    CUDA_CHECK(cudaMemcpyAsync(
        state.y, input.data(), data_bytes, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemsetAsync(state.launch_index, 0, sizeof(int), stream));
    CUDA_CHECK(cudaMemsetAsync(
        state.branch_trace,
        0xff,
        workload::kTimedIterations * sizeof(int),
        stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

int main() {
    NVTX_RANGE("main");
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    int driver_version = 0;
    CUDA_CHECK(cudaDriverGetVersion(&driver_version));
    bool is_sm12x = (prop.major == 12);
    bool is_gb10 = (prop.major == 12 && prop.minor == 1);
    bool is_sm10x = (prop.major == 10);

    const bool supports_graphs =
        (prop.major == 7 && prop.minor >= 5) || prop.major >= 8;
    if (!supports_graphs) {
        std::printf("SKIPPED: CUDA Graphs require compute capability 7.5 or newer\n");
        return kSkippedExitCode;
    }
    if (driver_version < 12080) {
        std::printf(
            "SKIPPED: CUDA Graph IF/ELSE nodes require a CUDA 12.8+ driver "
            "(found %d)\n",
            driver_version);
        return kSkippedExitCode;
    }

    std::printf(
        "=== Optimized Conditional Graphs Enhanced (Device IF/ELSE) ===\n");
    std::printf(
        "Architecture: %s (SM %d.%d), driver %d, device %s\n",
        is_gb10 ? "Grace-Blackwell GB10"
                : is_sm12x ? "Blackwell RTX 50 / RTX PRO"
                           : is_sm10x ? "Blackwell B200/B300" : "Other",
        prop.major,
        prop.minor,
        driver_version,
        prop.name);

    const size_t data_bytes = workload::kElements * sizeof(float);
    const size_t trace_bytes = workload::kTimedIterations * sizeof(int);
    std::vector<float> host_x(workload::kElements);
    std::vector<float> host_y(workload::kElements);
    std::vector<int> host_trace(workload::kTimedIterations);
    for (int index = 0; index < workload::kElements; ++index) {
        host_x[index] = workload::input_value(index);
    }

    DeviceState state;
    CUDA_CHECK(cudaMalloc(&state.x, data_bytes));
    CUDA_CHECK(cudaMalloc(&state.y, data_bytes));
    CUDA_CHECK(cudaMalloc(&state.launch_index, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&state.branch_trace, trace_bytes));

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaMemcpyAsync(
        state.x, host_x.data(), data_bytes, cudaMemcpyHostToDevice, stream));
    reset_state(state, host_x, stream);

    const dim3 block(workload::kThreads);
    const dim3 grid(
        (workload::kElements + workload::kThreads - 1) / workload::kThreads);

    cudaGraph_t graph;
    CUDA_CHECK(cudaGraphCreate(&graph, 0));

    cudaGraphConditionalHandle conditional_handle;
    CUDA_CHECK(cudaGraphConditionalHandleCreate(
        &conditional_handle,
        graph,
        0,
        cudaGraphCondAssignDefault));

    cudaGraphNode_t predicate_node;
    cudaKernelNodeParams predicate_params{};
    void* predicate_args[] = {
        &conditional_handle,
        &state.x,
        &state.launch_index,
        &state.branch_trace,
    };
    predicate_params.func =
        reinterpret_cast<void*>(workload::set_conditional_kernel);
    predicate_params.gridDim = dim3(1);
    predicate_params.blockDim = dim3(1);
    predicate_params.kernelParams = predicate_args;
    CUDA_CHECK(cudaGraphAddKernelNode(
        &predicate_node, graph, nullptr, 0, &predicate_params));

    cudaGraphNode_t conditional_node;
    cudaGraphNodeParams conditional_params{};
    conditional_params.type = cudaGraphNodeTypeConditional;
    conditional_params.conditional.handle = conditional_handle;
    conditional_params.conditional.type = cudaGraphCondTypeIf;
    conditional_params.conditional.size = 2;
    cudaGraphNode_t conditional_dependencies[] = {predicate_node};
#if CUDART_VERSION >= 13000
    CUDA_CHECK(cudaGraphAddNode(
        &conditional_node,
        graph,
        conditional_dependencies,
        nullptr,
        1,
        &conditional_params));
#else
    CUDA_CHECK(cudaGraphAddNode(
        &conditional_node,
        graph,
        conditional_dependencies,
        1,
        &conditional_params));
#endif

    cudaGraph_t expensive_body = conditional_params.conditional.phGraph_out[0];
    cudaGraph_t cheap_body = conditional_params.conditional.phGraph_out[1];

    cudaGraphNode_t expensive_node;
    cudaKernelNodeParams expensive_params{};
    int element_count = workload::kElements;
    void* expensive_args[] = {
        &state.x,
        &state.y,
        &state.launch_index,
        &element_count,
    };
    expensive_params.func =
        reinterpret_cast<void*>(workload::expensive_branch_kernel);
    expensive_params.gridDim = grid;
    expensive_params.blockDim = block;
    expensive_params.kernelParams = expensive_args;
    CUDA_CHECK(cudaGraphAddKernelNode(
        &expensive_node, expensive_body, nullptr, 0, &expensive_params));

    cudaGraphNode_t cheap_node;
    cudaKernelNodeParams cheap_params{};
    void* cheap_args[] = {
        &state.x,
        &state.y,
        &state.launch_index,
        &element_count,
    };
    cheap_params.func = reinterpret_cast<void*>(workload::cheap_branch_kernel);
    cheap_params.gridDim = grid;
    cheap_params.blockDim = block;
    cheap_params.kernelParams = cheap_args;
    CUDA_CHECK(cudaGraphAddKernelNode(
        &cheap_node, cheap_body, nullptr, 0, &cheap_params));

    cudaGraphNode_t advance_node;
    cudaKernelNodeParams advance_params{};
    void* advance_args[] = {&state.launch_index};
    advance_params.func =
        reinterpret_cast<void*>(workload::advance_launch_kernel);
    advance_params.gridDim = dim3(1);
    advance_params.blockDim = dim3(1);
    advance_params.kernelParams = advance_args;
    CUDA_CHECK(cudaGraphAddKernelNode(
        &advance_node, graph, &conditional_node, 1, &advance_params));

    cudaGraphExec_t graph_exec;
    CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

    for (int launch = 0; launch < workload::kWarmupIterations; ++launch) {
        NVTX_RANGE("warmup:conditional_graph_launch");
        CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    reset_state(state, host_x, stream);

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start, stream));
    for (int launch = 0; launch < workload::kTimedIterations; ++launch) {
        NVTX_RANGE("compute_graph:conditional_launch");
        CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
    }
    CUDA_CHECK(cudaEventRecord(stop, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    float total_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));
    const float average_ms = total_ms / workload::kTimedIterations;

    int final_launch_count = 0;
    CUDA_CHECK(cudaMemcpy(
        host_y.data(), state.y, data_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(
        host_trace.data(), state.branch_trace, trace_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(
        &final_launch_count,
        state.launch_index,
        sizeof(int),
        cudaMemcpyDeviceToHost));

    int cheap_count = 0;
    int expensive_count = 0;
    if (!workload::validate_branch_trace(
            host_x.data(),
            host_trace.data(),
            final_launch_count,
            &cheap_count,
            &expensive_count)) {
        std::fprintf(stderr, "Branch trace did not match the complete mixed predicate\n");
        return EXIT_FAILURE;
    }

    double checksum = 0.0;
    double input_delta = 0.0;
    for (int index = 0; index < workload::kElements; ++index) {
        if (!std::isfinite(host_y[index])) {
            std::fprintf(stderr, "Non-finite output at index %d\n", index);
            return EXIT_FAILURE;
        }
        checksum += std::abs(static_cast<double>(host_y[index]));
        input_delta += std::abs(
            static_cast<double>(host_y[index]) - host_x[index]);
    }
    if (input_delta == 0.0) {
        std::fprintf(stderr, "Timed launches did not change the input\n");
        return EXIT_FAILURE;
    }

    std::printf(
        "Optimized (CUDA Graph IF/ELSE): %.2f ms (%.6f ms/iter)\n",
        total_ms,
        average_ms);
    std::printf(
        "Branch trace: cheap=%d expensive=%d launches=%d\n",
        cheap_count,
        expensive_count,
        final_launch_count);
    std::printf("AISP_TIMED_REPEATS: %d\n", final_launch_count);

    if (aisp_capture::enabled()) {
        const auto data_shape = std::to_string(workload::kElements);
        const auto trace_shape = std::to_string(workload::kTimedIterations);
        aisp_capture::write_host_tensor(
            "input", "x", "float32", data_shape.c_str(),
            host_x.data(), data_bytes);
        aisp_capture::write_host_tensor(
            "output", "y", "float32", data_shape.c_str(),
            host_y.data(), data_bytes);
        aisp_capture::write_host_tensor(
            "output", "branch_trace", "int32", trace_shape.c_str(),
            host_trace.data(), trace_bytes);
        aisp_capture::write_host_tensor(
            "output", "launch_count", "int32", "1",
            &final_launch_count, sizeof(int));
    }

#ifdef VERIFY
    VERIFY_PRINT_CHECKSUM(static_cast<float>(
        checksum + cheap_count + expensive_count + final_launch_count));
#endif

    CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(state.x));
    CUDA_CHECK(cudaFree(state.y));
    CUDA_CHECK(cudaFree(state.launch_index));
    CUDA_CHECK(cudaFree(state.branch_trace));
    return 0;
}

#else

int main() {
    std::printf(
        "SKIPPED: CUDA Graph IF/ELSE nodes require a CUDA 12.8+ toolkit "
        "(built with CUDA_VERSION %d)\n",
        CUDA_VERSION);
    return kSkippedExitCode;
}

#endif
