// baseline_hbm_peak.cu -- Baseline copy kernel.

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

#include "../core/common/headers/cuda_verify.cuh"
#include "native_memory_workload.cuh"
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

// Baseline copy kernel
__global__ void baseline_copy(const float* __restrict__ src, 
                               float* __restrict__ dst, 
                               size_t n) {
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = gridDim.x * blockDim.x;
    
    for (size_t i = tid; i < n; i += stride) {
        dst[i] = src[i];
    }
}

int main() {
    NVTX_RANGE("main");
    const size_t target_bytes = 512ULL * 1024 * 1024;  // 512 MB
    const size_t n = target_bytes / sizeof(float);
    
    float *d_src, *d_dst;
    CUDA_CHECK(cudaMalloc(&d_src, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dst, n * sizeof(float)));
    
    CUDA_CHECK(memory_workload::initialize(d_src, target_bytes / sizeof(float), 0x85ebca6b));
    
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    
    const int iterations = 10;
    const int block_size = 256;
    const int grid_size = static_cast<int>((n + block_size - 1) / block_size);
    const int launch_blocks = grid_size > 4096 ? 4096 : grid_size;
    baseline_copy<<<launch_blocks, block_size>>>(d_src, d_dst, n);
    CUDA_CHECK(cudaDeviceSynchronize());
    if (aisp_capture::enabled()) {
        CUDA_CHECK(cudaMemset(d_dst, 0xff, target_bytes));
    }
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iterations; i++) {
        NVTX_RANGE("compute_kernel:baseline_copy");
        baseline_copy<<<launch_blocks, block_size>>>(d_src, d_dst, n);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaDeviceSynchronize());
    
    float elapsed_ms;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));
    double bytes_transferred = 2.0 * n * sizeof(float) * iterations;
    double bandwidth_tbs = (bytes_transferred / elapsed_ms) / 1e9;
    
    printf("Baseline copy: %.2f ms, %.2f TB/s\n", elapsed_ms / iterations, bandwidth_tbs);
    printf("TIME_MS: %.9f\n", elapsed_ms / iterations);

    std::printf("AISP_TIMED_REPEATS: %d\n", iterations);
    memory_workload::capture_vector("input", "x", d_src, target_bytes / sizeof(float));
    memory_workload::capture_vector("output", "y", d_dst, target_bytes / sizeof(float));

#ifdef VERIFY
    float* h_verify = static_cast<float*>(malloc(n * sizeof(float)));
    if (!h_verify) {
        fprintf(stderr, "Host allocation failed\n");
        return EXIT_FAILURE;
    }
    CUDA_CHECK(cudaMemcpy(h_verify, d_dst, n * sizeof(float), cudaMemcpyDeviceToHost));
    float checksum = 0.0f;
    VERIFY_CHECKSUM(h_verify, static_cast<int>(n), &checksum);
    VERIFY_PRINT_CHECKSUM(checksum);
    free(h_verify);
#endif
    
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_src));
    CUDA_CHECK(cudaFree(d_dst));
    
    return 0;
}


