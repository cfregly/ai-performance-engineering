// baseline_hbm_copy.cu -- Scalar copy kernel (baseline).

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#include "../core/common/headers/cuda_helpers.cuh"
#include "../core/common/headers/cuda_verify.cuh"
#include "native_memory_workload.cuh"
#include "../core/common/nvtx_utils.cuh"

// Baseline: Scalar copy (very inefficient)
__global__ void scalar_copy_kernel(float* dst, const float* src, size_t n) {
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = gridDim.x * blockDim.x;
    
    for (size_t i = tid; i < n; i += stride) {
        dst[i] = src[i];  // 4-byte transactions
    }
}

int main() {
    NVTX_RANGE("main");
    const size_t size_bytes = 256 * 1024 * 1024;  // 256 MB
    const size_t n_floats = size_bytes / sizeof(float);
    
    float* d_src = nullptr;
    float* d_dst = nullptr;
    
    CUDA_CHECK(cudaMalloc(&d_src, size_bytes));
    CUDA_CHECK(cudaMalloc(&d_dst, size_bytes));
    
    // Initialize
    CUDA_CHECK(memory_workload::initialize(d_src, size_bytes / sizeof(float), 0x85ebca6b));
    
    // Benchmark
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    
    const int iterations = 100;
    const int warmup_iterations = 5;
    const int threads = 256;
    const int blocks = static_cast<int>((n_floats + threads - 1) / threads);
    {
        NVTX_RANGE("warmup:scalar_copy_kernel");
        for (int i = 0; i < warmup_iterations; ++i) {
            scalar_copy_kernel<<<blocks, threads>>>(d_dst, d_src, n_floats);
            CUDA_CHECK_LAST_ERROR();
        }
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    if (aisp_capture::enabled()) {
        CUDA_CHECK(cudaMemset(d_dst, 0xff, size_bytes));
    }
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iterations; i++) {
        NVTX_RANGE("compute_kernel:scalar_copy_kernel");
        scalar_copy_kernel<<<blocks, threads>>>(d_dst, d_src, n_floats);
        CUDA_CHECK_LAST_ERROR();
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    
    float ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    float avg_ms = ms / iterations;
    double bw = (size_bytes * 2 / (avg_ms / 1000.0)) / 1e9;
    
    printf("Scalar copy (baseline): %.2f ms, %.2f GB/s\n", avg_ms, bw);
    printf("TIME_MS: %.9f\n", avg_ms);

    std::printf("AISP_TIMED_REPEATS: %d\n", iterations);
    memory_workload::capture_vector("input", "x", d_src, size_bytes / sizeof(float));
    memory_workload::capture_vector("output", "y", d_dst, size_bytes / sizeof(float));

#ifdef VERIFY
    float* h_verify = static_cast<float*>(std::malloc(size_bytes));
    if (!h_verify) {
        std::fprintf(stderr, "Host allocation failed\n");
        return EXIT_FAILURE;
    }
    CUDA_CHECK(cudaMemcpy(h_verify, d_dst, size_bytes, cudaMemcpyDeviceToHost));
    float checksum = 0.0f;
    VERIFY_CHECKSUM(h_verify, static_cast<int>(n_floats), &checksum);
    VERIFY_PRINT_CHECKSUM(checksum);
    std::free(h_verify);
#endif
    
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_src));
    CUDA_CHECK(cudaFree(d_dst));
    
    return 0;
}


