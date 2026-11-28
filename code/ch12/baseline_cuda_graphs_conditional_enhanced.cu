// Host-dispatched mixed conditional workload for the enhanced CUDA Graph comparison.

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

namespace workload = aisp_conditional_enhanced;

struct DeviceState {
    float* x = nullptr;
    float* y = nullptr;
    int* condition = nullptr;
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
    CUDA_CHECK(cudaMemsetAsync(state.condition, 0, sizeof(int), stream));
    CUDA_CHECK(cudaMemsetAsync(state.launch_index, 0, sizeof(int), stream));
    CUDA_CHECK(cudaMemsetAsync(
        state.branch_trace,
        0xff,
        workload::kTimedIterations * sizeof(int),
        stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

void host_dispatch_iteration(
    const DeviceState& state,
    dim3 grid,
    dim3 block,
    cudaStream_t stream,
    int* host_condition
) {
    workload::record_predicate_kernel<<<1, 1, 0, stream>>>(
        state.x, state.condition, state.launch_index, state.branch_trace);
    CUDA_CHECK(cudaMemcpyAsync(
        host_condition,
        state.condition,
        sizeof(int),
        cudaMemcpyDeviceToHost,
        stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    if (*host_condition != 0) {
        workload::expensive_branch_kernel<<<grid, block, 0, stream>>>(
            state.x, state.y, state.launch_index, workload::kElements);
    } else {
        workload::cheap_branch_kernel<<<grid, block, 0, stream>>>(
            state.x, state.y, state.launch_index, workload::kElements);
    }
    workload::advance_launch_kernel<<<1, 1, 0, stream>>>(state.launch_index);
}

int main() {
    NVTX_RANGE("main");
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    const bool supports_graphs =
        (prop.major == 7 && prop.minor >= 5) || prop.major >= 8;
    if (!supports_graphs) {
        std::printf("SKIPPED: CUDA Graphs require compute capability 7.5 or newer\n");
        return 3;
    }

    std::printf(
        "=== Baseline Conditional Graphs Enhanced (Host Branch Dispatch) ===\n");
    std::printf("Architecture: %s (SM %d.%d)\n", prop.name, prop.major, prop.minor);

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
    CUDA_CHECK(cudaMalloc(&state.condition, sizeof(int)));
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

    int host_condition = 0;
    for (int launch = 0; launch < workload::kWarmupIterations; ++launch) {
        NVTX_RANGE("warmup:host_branch_dispatch");
        host_dispatch_iteration(state, grid, block, stream, &host_condition);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    reset_state(state, host_x, stream);

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start, stream));
    for (int launch = 0; launch < workload::kTimedIterations; ++launch) {
        NVTX_RANGE("transfer_sync:d2h_branch_dispatch");
        host_dispatch_iteration(state, grid, block, stream, &host_condition);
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
        "Baseline (host branch dispatch): %.2f ms (%.6f ms/iter)\n",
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

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(state.x));
    CUDA_CHECK(cudaFree(state.y));
    CUDA_CHECK(cudaFree(state.condition));
    CUDA_CHECK(cudaFree(state.launch_index));
    CUDA_CHECK(cudaFree(state.branch_trace));
    return 0;
}
