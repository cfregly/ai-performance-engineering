// baseline_async_prefetch.cu -- Naive tiled processing without async prefetch (baseline).
// Demonstrates synchronous load-compute pattern with no overlap.

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>

#include "../core/common/headers/cuda_capture.cuh"
#include "../core/common/headers/cuda_verify.cuh"
#include "../core/common/nvtx_utils.cuh"

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                    cudaGetErrorString(err)); \
            exit(EXIT_FAILURE); \
        } \
    } while (0)

constexpr int TILE_SIZE = 4096;  // Larger tiles = more latency to hide

// Light compute function - memory latency becomes visible
// Async prefetch shines when memory latency > compute time
__device__ __forceinline__ float light_compute(float x) {
    // Simple arithmetic that completes quickly, exposing memory stalls
    float y = x * 2.0f + 1.0f;
    y = y * y - x;
    y = y * 0.5f + x * 0.25f;
    return y;
}

// Baseline: Load tile synchronously, then compute
// No overlap between memory and compute phases
__global__ void naive_tiled_kernel(const float* __restrict__ data,
                                   float* __restrict__ out,
                                   int n,
                                   int total_tiles) {
    extern __shared__ float smem[];
    
    // Give each block the same tile sequence as the double-buffered path.
    const int tiles_per_block = (total_tiles + gridDim.x - 1) / gridDim.x;
    const int first_tile = blockIdx.x * tiles_per_block;
    const int last_tile = min(first_tile + tiles_per_block, total_tiles);
    for (int tile = first_tile; tile < last_tile; ++tile) {
        int tile_offset = tile * TILE_SIZE;
        int tile_elems = min(TILE_SIZE, n - tile_offset);
        
        // PHASE 1: Load tile into shared memory (synchronous)
        for (int i = threadIdx.x; i < tile_elems; i += blockDim.x) {
            smem[i] = data[tile_offset + i];
        }
        __syncthreads();  // Must wait for all loads before compute
        
        // PHASE 2: Compute (cannot overlap with next tile's load)
        for (int i = threadIdx.x; i < tile_elems; i += blockDim.x) {
            float v = smem[i];
            v = light_compute(v);
            out[tile_offset + i] = v;
        }
        __syncthreads();  // Must wait for compute before loading next tile
    }
}

int main() {
    NVTX_RANGE("main");
    constexpr int N = 64 * 1024 * 1024;  // 64M elements - larger workload
    constexpr int THREADS = 256;
    const size_t bytes = N * sizeof(float);
    
    float *d_in = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, bytes));
    CUDA_CHECK(cudaMalloc(&d_out, bytes));
    
    std::vector<float> h_in(N);
    for (int i = 0; i < N; ++i) {
        NVTX_RANGE("setup");
        h_in[i] = static_cast<float>(i % 1000) / 1000.0f;
    }
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), bytes, cudaMemcpyHostToDevice));
    
    const int total_tiles = (N + TILE_SIZE - 1) / TILE_SIZE;
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    const int grid = min(total_tiles, prop.multiProcessorCount * 4);
    const size_t shared_bytes = TILE_SIZE * sizeof(float);
    
    // Warmup
    naive_tiled_kernel<<<grid, THREADS, shared_bytes>>>(d_in, d_out, N, total_tiles);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    
    constexpr int iterations = 20;
    if (aisp_capture::enabled()) {
        CUDA_CHECK(cudaMemset(d_out, 0xff, bytes));
    }
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iterations; i++) {
        NVTX_RANGE("compute_kernel:naive_tiled_kernel:smem");
        naive_tiled_kernel<<<grid, THREADS, shared_bytes>>>(d_in, d_out, N, total_tiles);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    
    float ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    float avg_ms = ms / iterations;
    
    std::vector<float> h_out(N);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, bytes, cudaMemcpyDeviceToHost));
    double checksum = 0.0;
    for (int i = 0; i < N; i += 10000) {
        NVTX_RANGE("verify");
        checksum += h_out[i];
    }
    
    printf("Naive tiled processing (baseline): %.3f ms\n", avg_ms);
    printf("TIME_MS: %.9f\n", avg_ms);
    printf("AISP_TIMED_REPEATS: %d\n", iterations);
    if (aisp_capture::enabled()) {
        const std::string shape = std::to_string(N);
        aisp_capture::write_host_tensor("input", "x", "float32", shape.c_str(), h_in.data(), bytes);
        aisp_capture::write_host_tensor("output", "y", "float32", shape.c_str(), h_out.data(), bytes);
    }
    printf("Checksum: %.6f\n", checksum);
#ifdef VERIFY
    float verify_checksum = 0.0f;
    VERIFY_CHECKSUM(h_out.data(), N, &verify_checksum);
    VERIFY_PRINT_CHECKSUM(verify_checksum);
#endif
    
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
    
    return 0;
}
