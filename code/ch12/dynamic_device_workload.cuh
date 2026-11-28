#pragma once

#include <cuda_runtime.h>
#include <cstdio>
#include <vector>

#include "../core/common/headers/cuda_capture.cuh"
#include "../core/common/headers/cuda_helpers.cuh"
#include "../core/common/headers/cuda_verify.cuh"
#include "../core/common/nvtx_utils.cuh"

namespace dynamic_device {

inline constexpr int kElements = 262144;
inline constexpr int kSmallSegment = 32;
inline constexpr int kPendingChildLaunches = kElements / kSmallSegment;

__global__ void transform_child(const float* input, float* output, int count) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) {
        return;
    }
    float value = input[index];
    #pragma unroll 4
    for (int step = 0; step < 8; ++step) {
        value = tanhf(fmaf(value, 1.0002f, 0.001f * (step + 1)));
    }
    output[index] = value;
}

template <int Segment, int BlockThreads>
__global__ void launch_children(const float* input, float* output, int* launched) {
    if (threadIdx.x != 0) {
        return;
    }
    for (int offset = 0; offset < kElements; offset += Segment) {
        const int count = min(Segment, kElements - offset);
        const int blocks = (count + BlockThreads - 1) / BlockThreads;
        transform_child<<<blocks, BlockThreads>>>(input + offset, output + offset, count);
        atomicAdd(launched, 1);
    }
}

template <int Segment, int BlockThreads>
int run(const char* label) {
    NVTX_RANGE("main");
    constexpr size_t bytes = kElements * sizeof(float);
    constexpr int expected_launches = (kElements + Segment - 1) / Segment;
    CUDA_CHECK(cudaDeviceSetLimit(cudaLimitDevRuntimePendingLaunchCount, kPendingChildLaunches));

    std::vector<float> input(kElements);
    for (int index = 0; index < kElements; ++index) {
        input[index] = (index % 509 - 254) * (1.0f / 256.0f);
    }
    float* device_input = nullptr;
    float* device_output = nullptr;
    int* device_count = nullptr;
    CUDA_CHECK(cudaMalloc(&device_input, bytes));
    CUDA_CHECK(cudaMalloc(&device_output, bytes));
    CUDA_CHECK(cudaMalloc(&device_count, sizeof(int)));
    CUDA_CHECK(cudaMemcpy(device_input, input.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(device_count, 0, sizeof(int)));
    launch_children<Segment, BlockThreads><<<1, 32>>>(device_input, device_output, device_count);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemset(device_count, 0, sizeof(int)));
    CUDA_CHECK(cudaMemset(device_output, 0xff, bytes));

    cudaEvent_t start{}, stop{};
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    launch_children<Segment, BlockThreads><<<1, 32>>>(device_input, device_output, device_count);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventSynchronize(stop));

    float elapsed_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));
    int launched = 0;
    CUDA_CHECK(cudaMemcpy(&launched, device_count, sizeof(int), cudaMemcpyDeviceToHost));
    if (launched != expected_launches) {
        std::fprintf(stderr, "Expected %d timed child launches, observed %d\n", expected_launches, launched);
        return EXIT_FAILURE;
    }
    std::printf("Device child launches (%s): %d\n", label, launched);
    std::printf("Elapsed_ms: %.9f ms\n", elapsed_ms);

    const std::string shape = std::to_string(kElements);
    std::vector<float> output(kElements);
    CUDA_CHECK(cudaMemcpy(output.data(), device_output, bytes, cudaMemcpyDeviceToHost));
    aisp_capture::write_host_tensor("input", "x", "float32", shape.c_str(), input.data(), bytes);
    aisp_capture::write_host_tensor("output", "y", "float32", shape.c_str(), output.data(), bytes);
#ifdef VERIFY
    float checksum = 0.0f;
    VERIFY_CHECKSUM(output.data(), kElements, &checksum);
    VERIFY_PRINT_CHECKSUM(checksum);
#endif

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(device_input));
    CUDA_CHECK(cudaFree(device_output));
    CUDA_CHECK(cudaFree(device_count));
    return 0;
}

}  // namespace dynamic_device
