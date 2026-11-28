// baseline_cublaslt_gemm.cu -- Host-staged GEMM baseline for cuBLASLt comparison.

#include <cuda_runtime.h>

#include <cmath>
#include <iostream>
#include <random>
#include <vector>

#include "../core/common/headers/cuda_verify.cuh"
#include "../core/common/nvtx_utils.cuh"
#include "fp32_gemm_workload.cuh"

#define CUDA_CHECK(call)                                                         \
  do {                                                                           \
    cudaError_t status = (call);                                                 \
    if (status != cudaSuccess) {                                                 \
      std::cerr << "CUDA error " << __FILE__ << ":" << __LINE__ << " "           \
                << cudaGetErrorString(status) << std::endl;                      \
      std::exit(EXIT_FAILURE);                                                   \
    }                                                                            \
  } while (0)
#define CUDA_CHECK_LAST_ERROR()                                                  \
  do {                                                                           \
    cudaError_t status = cudaGetLastError();                                     \
    if (status != cudaSuccess) {                                                 \
      std::cerr << "CUDA error " << __FILE__ << ":" << __LINE__ << " "           \
                << cudaGetErrorString(status) << std::endl;                      \
      std::exit(EXIT_FAILURE);                                                   \
    }                                                                            \
  } while (0)

// Simple GEMM kernel with no tiling (intentionally bandwidth bound).
__global__ void simple_gemm_kernel(const float* __restrict__ A,
                                   const float* __restrict__ B,
                                   float* __restrict__ C,
                                   int M,
                                   int N,
                                   int K) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= N) {
        return;
    }

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        float a = A[row * K + k];
        float b = B[k * N + col];
        sum = fmaf(a, b, sum);
    }
    C[row * N + col] = sum;
}

int main() {
    NVTX_RANGE("main");
    constexpr int M = 1024;
    constexpr int N = 1024;
    constexpr int K = 1024;
    constexpr int kIterations = 5;
    constexpr int kBatchCount = 32;

    const size_t elements_A = static_cast<size_t>(M) * K;
    const size_t elements_B = static_cast<size_t>(K) * N;
    const size_t elements_C = static_cast<size_t>(M) * N;
    const size_t size_A = elements_A * sizeof(float) * kBatchCount;
    const size_t size_B = elements_B * sizeof(float) * kBatchCount;
    const size_t size_C = elements_C * sizeof(float) * kBatchCount;

    float* h_A = nullptr;
    float* h_B = nullptr;
    float* h_C = nullptr;
    CUDA_CHECK(cudaMallocHost(&h_A, size_A));
    CUDA_CHECK(cudaMallocHost(&h_B, size_B));
    CUDA_CHECK(cudaMallocHost(&h_C, size_C));

    fp32_gemm_workload::initialize_inputs(h_A, elements_A * kBatchCount, h_B, elements_B * kBatchCount);

    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, size_A));
    CUDA_CHECK(cudaMalloc(&d_B, size_B));
    CUDA_CHECK(cudaMalloc(&d_C, size_C));

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaMemcpyAsync(d_A, h_A, size_A, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_B, h_B, size_B, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemsetAsync(d_C, 0, size_C, stream));

    dim3 block_size(16, 8);
    dim3 grid_size((N + block_size.x - 1) / block_size.x,
                   (M + block_size.y - 1) / block_size.y);

    // Warm all batch members before timing.
    for (int batch = 0; batch < kBatchCount; ++batch) {
        simple_gemm_kernel<<<grid_size, block_size, 0, stream>>>(
            d_A + batch * elements_A, d_B + batch * elements_B,
            d_C + batch * elements_C, M, N, K);
    }
    CUDA_CHECK_LAST_ERROR();
    CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    if (aisp_capture::enabled()) {
        CUDA_CHECK(cudaMemsetAsync(d_C, 0xff, size_C, stream));
    }
    CUDA_CHECK(cudaEventRecord(start, stream));
    for (int iter = 0; iter < kIterations; ++iter) {
        NVTX_RANGE("batch");
        for (int batch = 0; batch < kBatchCount; ++batch) {
            NVTX_RANGE("compute_kernel:simple_gemm_kernel");
            const size_t a_off = static_cast<size_t>(batch) * elements_A;
            const size_t b_off = static_cast<size_t>(batch) * elements_B;
            const size_t c_off = static_cast<size_t>(batch) * elements_C;
            simple_gemm_kernel<<<grid_size, block_size, 0, stream>>>(
                d_A + a_off,
                d_B + b_off,
                d_C + c_off,
                M,
                N,
                K);
            CUDA_CHECK_LAST_ERROR();
        }
    }
    CUDA_CHECK(cudaEventRecord(stop, stream));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float time_total = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&time_total, start, stop));
    const float time_avg = time_total / static_cast<float>(kIterations * kBatchCount);
    std::cout << "Naive batched GEMM (baseline): " << time_avg << " ms" << std::endl;

    CUDA_CHECK(cudaMemcpyAsync(h_C, d_C, size_C, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::cout << "Checksum sample: " << h_C[0] << std::endl;

    std::printf("TIME_MS: %.9f\n", time_avg);
    std::printf("AISP_TIMED_REPEATS: %d\n", kIterations * kBatchCount);
    fp32_gemm_workload::capture(h_A, h_B, h_C, M, N, K, kBatchCount);

#ifdef VERIFY
    double checksum = 0.0;
    for (size_t i = 0; i < elements_C; ++i) {
        NVTX_RANGE("verify");
        checksum += std::abs(static_cast<double>(h_C[i]));
    }
    VERIFY_PRINT_CHECKSUM(static_cast<float>(checksum));
#endif

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    CUDA_CHECK(cudaFreeHost(h_A));
    CUDA_CHECK(cudaFreeHost(h_B));
    CUDA_CHECK(cudaFreeHost(h_C));

    return 0;
}
