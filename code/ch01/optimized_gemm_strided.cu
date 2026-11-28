// optimized_gemm_strided.cu - Strided Batched GEMM (most optimized)
// Best for uniform matrices: contiguous memory layout, single kernel launch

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
    
    constexpr int m = gemm_batch::rows;
    constexpr int n = gemm_batch::columns;
    constexpr int k = gemm_batch::inner;
    constexpr int batch_count = gemm_batch::batches;
    
    // Allocate contiguous memory for all matrices
    float *d_A, *d_B, *d_C;
    size_t stride_A = m * k;
    size_t stride_B = k * n;
    size_t stride_C = m * n;
    
    CUDA_CHECK(cudaMalloc(&d_A, stride_A * batch_count * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_B, stride_B * batch_count * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_C, stride_C * batch_count * sizeof(float)));
    
    CUDA_CHECK(gemm_batch::initialize(d_A, stride_A * batch_count, 0, gemm_batch::a_salt));
    CUDA_CHECK(gemm_batch::initialize(d_B, stride_B * batch_count, 0, gemm_batch::b_salt));
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Warmup
    const float alpha = 1.0f, beta = 0.0f;
    const cublasComputeType_t compute = CUBLAS_COMPUTE_32F_FAST_TF32;
    const cublasGemmAlgo_t algo = CUBLAS_GEMM_DEFAULT_TENSOR_OP;
    CUBLAS_CHECK(cublasGemmStridedBatchedEx(
        handle,
        CUBLAS_OP_N, CUBLAS_OP_N,
        n, m, k,
        &alpha,
        d_B, CUDA_R_32F, n, static_cast<long long>(stride_B),
        d_A, CUDA_R_32F, k, static_cast<long long>(stride_A),
        &beta,
        d_C, CUDA_R_32F, n, static_cast<long long>(stride_C),
        batch_count,
        compute,
        algo));
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Benchmark
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    
    if (aisp_capture::enabled()) {
        CUDA_CHECK(cudaMemsetAsync(d_C, 0xff, stride_C * batch_count * sizeof(float)));
    }
    CUDA_CHECK(cudaEventRecord(start));
    for (int iter = 0; iter < gemm_batch::timed_iterations; ++iter) {
        NVTX_RANGE("compute_math:gemmstridedbatched");
        CUBLAS_CHECK(cublasGemmStridedBatchedEx(
            handle,
            CUBLAS_OP_N, CUBLAS_OP_N,
            n, m, k,
            &alpha,
            d_B, CUDA_R_32F, n, static_cast<long long>(stride_B),
            d_A, CUDA_R_32F, k, static_cast<long long>(stride_A),
            &beta,
            d_C, CUDA_R_32F, n, static_cast<long long>(stride_C),
            batch_count,
            compute,
            algo));
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    
    float time_strided = ms / gemm_batch::timed_iterations;
    float tflops_strided = (2.0f * m * n * k * batch_count) / (time_strided * 1e9);
    
    std::printf("=== Optimized: Strided Batched GEMM (cublasGemmStridedBatchedEx) ===\n");
    std::printf("Matrix dimensions: M=%d, N=%d, K=%d, Batch=%d\n", m, n, k, batch_count);
    std::printf("Time: %.3f ms\n", time_strided);
    std::printf("Performance: %.2f TFLOPS\n", tflops_strided);
    std::printf("cuBLAS calls: 1 per iteration (strided, contiguous memory)\n");

    std::printf("TIME_MS: %.9f\n", time_strided);
    std::printf("AISP_TIMED_REPEATS: %d\n", gemm_batch::timed_iterations);
    gemm_batch::capture_tensor("input", "A", m, k, [&](int batch) { return d_A + batch * stride_A; });
    gemm_batch::capture_tensor("input", "B", k, n, [&](int batch) { return d_B + batch * stride_B; });
    gemm_batch::capture_tensor("output", "C", m, n, [&](int batch) { return d_C + batch * stride_C; });

#ifdef VERIFY
    const size_t total_elements = stride_C * batch_count;
    std::vector<float> h_C(total_elements);
    CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, total_elements * sizeof(float), cudaMemcpyDeviceToHost));
    double checksum = 0.0;
    for (size_t i = 0; i < total_elements; ++i) {
        checksum += std::abs(h_C[i]);
    }
    VERIFY_PRINT_CHECKSUM(static_cast<float>(checksum));
#endif
    
    // Cleanup
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUBLAS_CHECK(cublasDestroy(handle));
    
    return 0;
}
