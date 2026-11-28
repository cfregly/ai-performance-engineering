#include <cuda_runtime.h>
#include <cstdio>

#include "warp_specialized_two_pipelines_multistream_impl.cuh"

#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 13)

#include <algorithm>
#include <chrono>
#include "streamed_workload.cuh"
#include "../core/common/nvtx_utils.cuh"

int main() {
    NVTX_RANGE("main");
    using namespace ch11;
    constexpr int tiles = 128;
    constexpr int num_streams = 2;
    constexpr int tiles_per_stream = tiles / num_streams;
    constexpr size_t elements = static_cast<size_t>(tiles) * kTileElems;
    constexpr size_t bytes = elements * sizeof(float);
    constexpr size_t shared_bytes = 3 * kPipelineStages * kTileElems * sizeof(float);
    PinnedBatches host(elements);
    float *device_a = nullptr, *device_b = nullptr, *device_c = nullptr;
    CUDA_CHECK(cudaMalloc(&device_a, bytes));
    CUDA_CHECK(cudaMalloc(&device_b, bytes));
    CUDA_CHECK(cudaMalloc(&device_c, bytes));
    cudaStream_t streams[num_streams];
    for (auto& stream : streams) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    }

    auto process_tiles = [&](int count, int slot) {
        const size_t offset = static_cast<size_t>(slot * tiles_per_stream) * kTileElems;
        const size_t transfer_bytes = static_cast<size_t>(count) * kTileElems * sizeof(float);
        const auto stream = streams[slot];
        CUDA_CHECK(cudaMemcpyAsync(device_a + offset, host.a + offset, transfer_bytes, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(device_b + offset, host.b + offset, transfer_bytes, cudaMemcpyHostToDevice, stream));
        {
            NVTX_RANGE("compute_kernel:warp_specialized_kernel_two_pipelines_multistream:smem");
            const dim3 grid(std::min(count, 64));
            const dim3 block(256);
            warp_specialized_kernel_two_pipelines_multistream<<<grid, block, shared_bytes, stream>>>(
                device_a + offset, device_b + offset, device_c + offset, count);
            CUDA_CHECK(cudaGetLastError());
        }
        CUDA_CHECK(cudaMemcpyAsync(host.c + offset, device_c + offset, transfer_bytes, cudaMemcpyDeviceToHost, stream));
    };

    for (int slot = 0; slot < num_streams; ++slot) {
        process_tiles(1, slot);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemset(device_c, 0xff, bytes));
    CUDA_CHECK(cudaDeviceSynchronize());
    host.poison_output();

    const auto start = std::chrono::steady_clock::now();
    for (int slot = 0; slot < num_streams; ++slot) {
        process_tiles(tiles_per_stream, slot);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto stop = std::chrono::steady_clock::now();
    const double elapsed_ms = std::chrono::duration<double, std::milli>(stop - start).count();
    std::printf("TIME_MS: %.9f\n", elapsed_ms);

    for (size_t index = 0; index < elements; ++index) {
        const float expected = host.a[index] + host.b[index];
        if (host.c[index] != expected) {
            std::fprintf(stderr, "Mismatch at element %zu: actual %.9g expected %.9g\n",
                         index, host.c[index], expected);
            return EXIT_FAILURE;
        }
    }
    host.capture(aisp_capture::shape_2d(tiles, kTileElems));

    for (auto stream : streams) {
        CUDA_CHECK(cudaStreamDestroy(stream));
    }
    CUDA_CHECK(cudaFree(device_a));
    CUDA_CHECK(cudaFree(device_b));
    CUDA_CHECK(cudaFree(device_c));
    return 0;
}

#else

int main() {
    std::printf("SKIPPED: The two-pipeline driver requires CUDA 13 or newer.\n");
    return 3;
}

#endif
