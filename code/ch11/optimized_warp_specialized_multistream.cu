// Chapter 11: Book-aligned optimized version overlapping batches across CUDA streams.
#include <cuda_runtime.h>
#include <cstdio>
#include <chrono>
#include "streamed_workload.cuh"
#include "../core/common/nvtx_utils.cuh"

namespace {
constexpr int TILE = 32;
constexpr int TILE_ELEMS = TILE * TILE;
constexpr int THREADS = 96;

__device__ void compute_tile(const float* __restrict__ A,
                             const float* __restrict__ B,
                             float* __restrict__ C,
                             int lane) {
    for (int idx = lane; idx < TILE_ELEMS; idx += warpSize) {
        int row = idx / TILE;
        int col = idx % TILE;
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < TILE; ++k) {
            acc += A[row * TILE + k] * B[k * TILE + col];
        }
        C[idx] = acc;
    }
}

__global__ void simple_warp_specialized_kernel(const float* __restrict__ A,
                                               const float* __restrict__ B,
                                               float* __restrict__ C) {
    extern __shared__ float shared[];
    float* A_tile = shared;
    float* B_tile = shared + TILE_ELEMS;
    float* C_tile = shared + 2 * TILE_ELEMS;

    const int warp_id = threadIdx.x / warpSize;
    const int lane_id = threadIdx.x % warpSize;

    if (warp_id == 0) {
        for (int idx = lane_id; idx < TILE_ELEMS; idx += warpSize) {
            A_tile[idx] = A[idx];
            B_tile[idx] = B[idx];
        }
    }

    __syncthreads();

    if (warp_id == 1) {
        compute_tile(A_tile, B_tile, C_tile, lane_id);
    }

    __syncthreads();

    if (warp_id == 2) {
        for (int idx = lane_id; idx < TILE_ELEMS; idx += warpSize) {
            C[idx] = C_tile[idx];
        }
    }
}

void run_optimized() {
    constexpr int batches = 4096;
    constexpr int num_streams = 16;
    constexpr size_t bytes = TILE_ELEMS * sizeof(float);
    ch11::PinnedBatches host(static_cast<size_t>(batches) * TILE_ELEMS);
    cudaStream_t streams[num_streams];
    float* device_a[num_streams];
    float* device_b[num_streams];
    float* device_c[num_streams];
    for (int slot = 0; slot < num_streams; ++slot) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&streams[slot], cudaStreamNonBlocking));
        CUDA_CHECK(cudaMalloc(&device_a[slot], bytes));
        CUDA_CHECK(cudaMalloc(&device_b[slot], bytes));
        CUDA_CHECK(cudaMalloc(&device_c[slot], bytes));
    }

    auto process_batches = [&](int count) {
        for (int batch = 0; batch < count; ++batch) {
            NVTX_RANGE("batch");
            const int slot = batch % num_streams;
            const auto stream = streams[slot];
            const size_t offset = static_cast<size_t>(batch) * TILE_ELEMS;
            {
                NVTX_RANGE("transfer_async:h2d");
                CUDA_CHECK(cudaMemcpyAsync(device_a[slot], host.a + offset, bytes, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(device_b[slot], host.b + offset, bytes, cudaMemcpyHostToDevice, stream));
            }
            {
                NVTX_RANGE("compute_kernel:warp_specialized");
                simple_warp_specialized_kernel<<<1, THREADS, 3 * bytes, stream>>>(
                    device_a[slot], device_b[slot], device_c[slot]);
                CUDA_CHECK(cudaGetLastError());
            }
            {
                NVTX_RANGE("transfer_async:d2h");
                CUDA_CHECK(cudaMemcpyAsync(host.c + offset, device_c[slot], bytes, cudaMemcpyDeviceToHost, stream));
            }
        }
        CUDA_CHECK(cudaDeviceSynchronize());
    };

    process_batches(num_streams);
    for (int slot = 0; slot < num_streams; ++slot) {
        CUDA_CHECK(cudaMemset(device_c[slot], 0xff, bytes));
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    host.poison_output();
    const auto start = std::chrono::steady_clock::now();
    process_batches(batches);
    const auto stop = std::chrono::steady_clock::now();
    const double elapsed_ms = std::chrono::duration<double, std::milli>(stop - start).count();
    std::printf("TIME_MS: %.9f\n", elapsed_ms);
    host.capture(std::to_string(batches) + "," + aisp_capture::shape_2d(TILE, TILE));

    for (int slot = 0; slot < num_streams; ++slot) {
        CUDA_CHECK(cudaFree(device_a[slot]));
        CUDA_CHECK(cudaFree(device_b[slot]));
        CUDA_CHECK(cudaFree(device_c[slot]));
        CUDA_CHECK(cudaStreamDestroy(streams[slot]));
    }
}
}  // namespace

int main() {
    NVTX_RANGE("step:main");
    run_optimized();
    return 0;
}
