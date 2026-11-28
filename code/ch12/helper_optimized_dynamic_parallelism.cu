// optimized_dynamic_parallelism.cu -- device-launched segmented work (optimized).

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include "dynamic_segments_common.cuh"
#include "../core/common/headers/cuda_capture.cuh"
#include "../core/common/headers/cuda_verify.cuh"
#include "../core/common/nvtx_utils.cuh"

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t status = (call);                                            \
        if (status != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n",                      \
                         __FILE__, __LINE__, cudaGetErrorString(status));       \
            std::abort();                                                       \
        }                                                                       \
    } while (0)

__global__ void child_scale_kernel(const float* input, float* output, int length, float scale) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= length) {
        return;
    }
    float v = input[idx];
    v = v * scale + 0.1f;
    output[idx] = tanhf(v);
}

__global__ void parent_launcher(const float* input,
                                float* output,
                                const Segment* segments,
                                int num_segments) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int idx = tid; idx < num_segments; idx += stride) {
        Segment seg = segments[idx];
        constexpr int threads = 128;
        int blocks = (seg.length + threads - 1) / threads;
        child_scale_kernel<<<blocks, threads>>>(
            input + seg.offset, output + seg.offset, seg.length, seg.scale);
    }
}

int main() {
    NVTX_RANGE("main");
    constexpr int kElements = 1 << 22;
    constexpr int kGrid = 128;
    constexpr int kBlock = 128;
    constexpr int kWarmup = 1;
    constexpr int kIters = 10;

    // Allow many in-flight child launches from device
    CUDA_CHECK(cudaDeviceSetLimit(cudaLimitDevRuntimePendingLaunchCount, 8192));

    std::vector<float> h_data(kElements);
    for (int i = 0; i < kElements; ++i) {
        NVTX_RANGE("setup");
        // Match baseline input initialization so baseline/optimized checksums are comparable.
        h_data[i] = std::sin(0.001f * static_cast<float>(i));
    }
    const std::vector<Segment> segments = build_segments(kElements);

    float* d_input = nullptr;
    float* d_output = nullptr;
    Segment* d_segments = nullptr;
    const size_t bytes = h_data.size() * sizeof(float);
    CUDA_CHECK(cudaMalloc(&d_input, bytes));
    CUDA_CHECK(cudaMalloc(&d_output, bytes));
    CUDA_CHECK(cudaMalloc(&d_segments, segments.size() * sizeof(Segment)));
    CUDA_CHECK(cudaMemcpy(d_segments, segments.data(), segments.size() * sizeof(Segment), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(d_input, h_data.data(), bytes, cudaMemcpyHostToDevice));
    auto launch_parent = [&]() {
        parent_launcher<<<kGrid, kBlock>>>(
            d_input, d_output, d_segments, static_cast<int>(segments.size()));
        CUDA_CHECK(cudaGetLastError());
    };

    for (int i = 0; i < kWarmup; ++i) {
        NVTX_RANGE("warmup");
        launch_parent();
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemset(d_output, 0xff, bytes));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    for (int iter = 0; iter < kIters; ++iter) {
        NVTX_RANGE("compute_kernel:parent_launcher");
        launch_parent();
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float elapsed_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));
    std::printf("Dynamic optimized (device launches): %.6f ms\n", elapsed_ms / kIters);
    std::printf("AISP_TIMED_REPEATS: %d\n", kIters);

    const auto capture_shape = std::to_string(kElements);
    if (aisp_capture::enabled()) {
        static_assert(sizeof(Segment) == 12);
        const auto segment_shape = aisp_capture::shape_2d(segments.size(), sizeof(Segment));
        aisp_capture::write_host_tensor("input", "x", "float32", capture_shape.c_str(), h_data.data(), bytes);
        aisp_capture::write_host_tensor("input", "segments", "uint8", segment_shape.c_str(),
                                       segments.data(), segments.size() * sizeof(Segment));
    }
    CUDA_CHECK(cudaMemcpy(h_data.data(), d_output, bytes, cudaMemcpyDeviceToHost));
    aisp_capture::write_host_tensor("output", "y", "float32", capture_shape.c_str(), h_data.data(), bytes);
    double checksum = 0.0;
    for (float v : h_data) {
        NVTX_RANGE("verify");
        checksum += static_cast<double>(v);
    }
    std::printf("Optimized checksum: %.6e\n", checksum);
#ifdef VERIFY
    VERIFY_PRINT_CHECKSUM(static_cast<float>(checksum));
#endif

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_segments));
    CUDA_CHECK(cudaFree(d_output));
    return 0;
}
