// baseline_gemm.cu - Individual GEMM calls (baseline, unoptimized)
// Demonstrates performance issue: many separate kernel launches

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "../core/common/headers/cuda_verify.cuh"
#include "../core/common/nvtx_utils.cuh"
#include "gemm_batch_workload.cuh"

#define CUDA_CHECK(call)                                                     \
  do {                                                                       \
    cudaError_t status = (call);                                             \
    if (status != cudaSuccess) {                                             \
      std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,     \
                    cudaGetErrorString(status));                             \
      std::exit(EXIT_FAILURE);                                               \
    }                                                                        \
  } while (0)

#define CUBLAS_CHECK(call)                                                   \
  do {                                                                       \
    cublasStatus_t status = (call);                                          \
    if (status != CUBLAS_STATUS_SUCCESS) {                                   \
      std::fprintf(stderr, "cuBLAS error %s:%d: %d\n", __FILE__, __LINE__,   \
                    status);                                                 \
      std::exit(EXIT_FAILURE);                                               \
    }                                                                        \
  } while (0)

int main() {
    NVTX_RANGE("main");
    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH));
    
    // Simulate the workload from profiling: 40 GEMMs with typical NN dimensions
    constexpr int m = gemm_batch::rows;
    constexpr int n = gemm_batch::columns;
    constexpr int k = gemm_batch::inner;
    constexpr int batch_count = gemm_batch::batches;
    
    std::vector<float*> d_A(batch_count), d_B(batch_count), d_C(batch_count);
    
    // Allocate matrices for each GEMM
    for (int i = 0; i < batch_count; ++i) {
        NVTX_RANGE("setup");
        CUDA_CHECK(cudaMalloc(&d_A[i], m * k * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_B[i], k * n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_C[i], m * n * sizeof(float)));
        
        // Initialize with dummy data
        CUDA_CHECK(gemm_batch::initialize(d_A[i], m * k, i * m * k, gemm_batch::a_salt));
        CUDA_CHECK(gemm_batch::initialize(d_B[i], k * n, i * k * n, gemm_batch::b_salt));
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Warmup
    const float alpha = 1.0f, beta = 0.0f;
    for (int i = 0; i < batch_count; ++i) {
        NVTX_RANGE("compute_math:sgemm");
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                 n, m, k, &alpha,
                                 d_B[i], n, d_A[i], k,
                                 &beta, d_C[i], n));
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Benchmark
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    
    if (aisp_capture::enabled()) {
        for (int i = 0; i < batch_count; ++i) {
            CUDA_CHECK(cudaMemsetAsync(d_C[i], 0xff, m * n * sizeof(float)));
        }
    }
    CUDA_CHECK(cudaEventRecord(start));
    for (int iter = 0; iter < gemm_batch::timed_iterations; ++iter) {
        NVTX_RANGE("batch");
        for (int i = 0; i < batch_count; ++i) {
            NVTX_RANGE("compute_math:sgemm");
            CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                     n, m, k, &alpha,
                                     d_B[i], n, d_A[i], k,
                                     &beta, d_C[i], n));
        }
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    
    float time_individual = ms / gemm_batch::timed_iterations;
    float tflops_individual = (2.0f * m * n * k * batch_count) / (time_individual * 1e9);
    
    std::printf("=== Baseline: Individual GEMM Calls ===\n");
    std::printf("Matrix dimensions: M=%d, N=%d, K=%d, Batch=%d\n", m, n, k, batch_count);
    std::printf("Time: %.3f ms\n", time_individual);
    std::printf("Performance: %.2f TFLOPS\n", tflops_individual);
    std::printf("cuBLAS calls: %d per iteration\n", batch_count);

    std::printf("TIME_MS: %.9f\n", time_individual);
    std::printf("AISP_TIMED_REPEATS: %d\n", gemm_batch::timed_iterations);
    gemm_batch::capture_tensor("input", "A", m, k, [&](int batch) { return d_A[batch]; });
    gemm_batch::capture_tensor("input", "B", k, n, [&](int batch) { return d_B[batch]; });
    gemm_batch::capture_tensor("output", "C", m, n, [&](int batch) { return d_C[batch]; });

#ifdef VERIFY
    std::vector<float> h_C(m * n);
    double checksum = 0.0;
    for (int i = 0; i < batch_count; ++i) {
        CUDA_CHECK(cudaMemcpy(h_C.data(), d_C[i], m * n * sizeof(float), cudaMemcpyDeviceToHost));
        for (int j = 0; j < m * n; ++j) {
            checksum += std::abs(h_C[j]);
        }
    }
    VERIFY_PRINT_CHECKSUM(static_cast<float>(checksum));
#endif
    
    // Cleanup
    for (int i = 0; i < batch_count; ++i) {
        NVTX_RANGE("cleanup");
        CUDA_CHECK(cudaFree(d_A[i]));
        CUDA_CHECK(cudaFree(d_B[i]));
        CUDA_CHECK(cudaFree(d_C[i]));
    }
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUBLAS_CHECK(cublasDestroy(handle));
    
    return 0;
}
