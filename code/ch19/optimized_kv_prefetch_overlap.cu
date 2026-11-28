// Chapter 19: Optimized KV prefetch example overlapping memcpy + compute via dual streams.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include "../core/common/headers/cuda_capture.cuh"
#include "../core/common/headers/cuda_helpers.cuh"
#include "../core/common/headers/cuda_verify.cuh"
#include "../core/common/nvtx_utils.cuh"

namespace {
constexpr size_t KV_BYTES = 2ull << 20;

__global__ void forward_kernel(float* kv, int elems) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= elems) return;
    float v = kv[idx];
    kv[idx] = v * 1.0001f + 0.1f;
}

void run_optimized(int iterations) {
    const int elems_per_chunk = KV_BYTES / sizeof(float);

    const size_t elements = static_cast<size_t>(iterations) * elems_per_chunk;
    float* host_in = nullptr;
    float* host_out = nullptr;
    CUDA_CHECK(cudaMallocHost(&host_in, elements * sizeof(float)));
    CUDA_CHECK(cudaMallocHost(&host_out, elements * sizeof(float)));
    for (size_t i = 0; i < elements; ++i) {
        NVTX_RANGE("setup");
        host_in[i] = static_cast<float>((i % 17) * 0.5f);
    }

    constexpr int kStreams = 2;
    cudaStream_t compute_streams[kStreams];
    float* device_slots[kStreams];
    cudaEvent_t done[kStreams];
    for (int i = 0; i < kStreams; ++i) {
        NVTX_RANGE("setup");
        CUDA_CHECK(cudaStreamCreateWithFlags(&compute_streams[i], cudaStreamNonBlocking));
        CUDA_CHECK(cudaMalloc(&device_slots[i], KV_BYTES));
        CUDA_CHECK(cudaEventCreateWithFlags(&done[i], cudaEventDisableTiming));
    }

    auto submit = [&](int count) {
        for (int it = 0; it < count; ++it) {
            NVTX_RANGE("transfer_async:h2d");
            const int stream_id = it % kStreams;
            cudaStream_t st = compute_streams[stream_id];
            float* device_slot = device_slots[stream_id];
            const float* src = host_in + static_cast<size_t>(it) * elems_per_chunk;
            float* dst = host_out + static_cast<size_t>(it) * elems_per_chunk;

            CUDA_CHECK(cudaMemcpyAsync(device_slot, src, KV_BYTES, cudaMemcpyHostToDevice, st));
            forward_kernel<<<(elems_per_chunk + 255) / 256, 256, 0, st>>>(device_slot, elems_per_chunk);
            CUDA_CHECK_LAST_ERROR();
            CUDA_CHECK(cudaMemcpyAsync(dst, device_slot, KV_BYTES, cudaMemcpyDeviceToHost, st));
        }
    };
    submit(2);
    for (auto stream : compute_streams) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    std::memset(host_out, 0xff, elements * sizeof(float));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    for (auto stream : compute_streams) {
        CUDA_CHECK(cudaStreamWaitEvent(stream, start, 0));
    }

    submit(iterations);

    for (int i = 0; i < kStreams; ++i) {
        CUDA_CHECK(cudaEventRecord(done[i], compute_streams[i]));
        CUDA_CHECK(cudaStreamWaitEvent(nullptr, done[i], 0));
    }

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    printf("optimized_kv_prefetch_overlap: %d chunks, %.6f ms\n", iterations, ms);

    if (aisp_capture::enabled()) {
        const auto shape = aisp_capture::shape_2d(iterations, elems_per_chunk);
        aisp_capture::write_host_tensor("input", "x", "float32", shape.c_str(), host_in, elements * sizeof(float));
        aisp_capture::write_host_tensor("output", "y", "float32", shape.c_str(), host_out, elements * sizeof(float));
    }

#ifdef VERIFY
    double checksum = 0.0;
    for (size_t i = 0; i < elements; ++i) {
        checksum += std::abs(host_out[i]);
    }
    VERIFY_PRINT_CHECKSUM(static_cast<float>(checksum));
#endif

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    for (int i = 0; i < kStreams; ++i) {
        NVTX_RANGE("cleanup");
        CUDA_CHECK(cudaEventDestroy(done[i]));
        CUDA_CHECK(cudaStreamDestroy(compute_streams[i]));
        CUDA_CHECK(cudaFree(device_slots[i]));
    }
    CUDA_CHECK(cudaFreeHost(host_in));
    CUDA_CHECK(cudaFreeHost(host_out));
}
}  // namespace

int main() {
    NVTX_RANGE("main");
    run_optimized(16);
    return 0;
}
