#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>

#include "baseline_warp_specialized_two_pipelines_common.cuh"
#include "streamed_workload.cuh"
#include "../core/common/nvtx_utils.cuh"

int main() {
    NVTX_RANGE("main");
    constexpr int num_streams = 2;
    constexpr int batches = 128;
    constexpr int tile_elements = ch11::kBaselineTileElems;
    constexpr size_t tile_bytes = tile_elements * sizeof(float);
    ch11::PinnedBatches host(batches * tile_elements);

    cudaStream_t streams[num_streams];
    float* device_a[num_streams];
    float* device_b[num_streams];
    float* device_c[num_streams];
    for (int slot = 0; slot < num_streams; ++slot) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&streams[slot], cudaStreamNonBlocking));
        CUDA_CHECK(cudaMalloc(&device_a[slot], tile_bytes));
        CUDA_CHECK(cudaMalloc(&device_b[slot], tile_bytes));
        CUDA_CHECK(cudaMalloc(&device_c[slot], tile_bytes));
    }

    auto process_tile = [&](int tile, int slot) {
        const size_t offset = static_cast<size_t>(tile) * tile_elements;
        const auto stream = streams[slot];
        CUDA_CHECK(cudaMemcpyAsync(device_a[slot], host.a + offset, tile_bytes, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(device_b[slot], host.b + offset, tile_bytes, cudaMemcpyHostToDevice, stream));
        ch11::launch_baseline_warp_specialized_two_pipelines(
            device_a[slot], device_b[slot], device_c[slot], 1, stream);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpyAsync(host.c + offset, device_c[slot], tile_bytes, cudaMemcpyDeviceToHost, stream));
    };

    for (int slot = 0; slot < num_streams; ++slot) {
        process_tile(slot * (batches / num_streams), slot);
        CUDA_CHECK(cudaMemsetAsync(device_c[slot], 0xff, tile_bytes, streams[slot]));
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    host.poison_output();

    const auto start = std::chrono::steady_clock::now();
    for (int tile = 0; tile < batches; ++tile) {
        NVTX_RANGE("tile");
        process_tile(tile, tile % num_streams);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto stop = std::chrono::steady_clock::now();
    const double elapsed_ms = std::chrono::duration<double, std::milli>(stop - start).count();
    std::printf("TIME_MS: %.9f\n", elapsed_ms);
    host.capture(aisp_capture::shape_2d(batches, tile_elements));

    for (int slot = 0; slot < num_streams; ++slot) {
        CUDA_CHECK(cudaFree(device_a[slot]));
        CUDA_CHECK(cudaFree(device_b[slot]));
        CUDA_CHECK(cudaFree(device_c[slot]));
        CUDA_CHECK(cudaStreamDestroy(streams[slot]));
    }
    return 0;
}
