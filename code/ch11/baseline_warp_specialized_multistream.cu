// Chapter 11: Book-aligned baseline that processes warp-specialized batches sequentially on the default stream.
#include <cuda_runtime.h>
#include <cstdio>
#include <chrono>
#include "streamed_workload.cuh"
#include "../core/common/nvtx_utils.cuh"

namespace {
constexpr int TILE = 32;
constexpr int TILE_ELEMS = TILE * TILE;
constexpr int THREADS = 96; // three warps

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

void run_baseline() {
    constexpr int batches = 4096;
    constexpr int warmup_batches = 16;
    constexpr size_t bytes = TILE_ELEMS * sizeof(float);
    ch11::PinnedBatches host(static_cast<size_t>(batches) * TILE_ELEMS);
    float *device_a = nullptr, *device_b = nullptr, *device_c = nullptr;
    CUDA_CHECK(cudaMalloc(&device_a, bytes));
    CUDA_CHECK(cudaMalloc(&device_b, bytes));
    CUDA_CHECK(cudaMalloc(&device_c, bytes));

    auto process_batches = [&](int count) {
        for (int batch = 0; batch < count; ++batch) {
            NVTX_RANGE("batch");
            const size_t offset = static_cast<size_t>(batch) * TILE_ELEMS;
            {
                NVTX_RANGE("transfer_sync:h2d");
                CUDA_CHECK(cudaMemcpy(device_a, host.a + offset, bytes, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(device_b, host.b + offset, bytes, cudaMemcpyHostToDevice));
            }
            {
                NVTX_RANGE("compute_kernel:warp_specialized");
                simple_warp_specialized_kernel<<<1, THREADS, 3 * bytes>>>(device_a, device_b, device_c);
                CUDA_CHECK(cudaGetLastError());
            }
            {
                NVTX_RANGE("transfer_sync:d2h");
                CUDA_CHECK(cudaMemcpy(host.c + offset, device_c, bytes, cudaMemcpyDeviceToHost));
            }
        }
        CUDA_CHECK(cudaDeviceSynchronize());
    };

    process_batches(warmup_batches);
    CUDA_CHECK(cudaMemset(device_c, 0xff, bytes));
    CUDA_CHECK(cudaDeviceSynchronize());
    host.poison_output();
    const auto start = std::chrono::steady_clock::now();
    process_batches(batches);
    const auto stop = std::chrono::steady_clock::now();
    const double elapsed_ms = std::chrono::duration<double, std::milli>(stop - start).count();
    std::printf("TIME_MS: %.9f\n", elapsed_ms);
    host.capture(std::to_string(batches) + "," + aisp_capture::shape_2d(TILE, TILE));

    CUDA_CHECK(cudaFree(device_a));
    CUDA_CHECK(cudaFree(device_b));
    CUDA_CHECK(cudaFree(device_c));
}
}  // namespace

int main() {
    NVTX_RANGE("step:main");
    run_baseline();
    return 0;
}
