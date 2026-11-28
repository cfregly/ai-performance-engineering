// baseline_matmul.cu -- naive matrix multiplication (Chapter 7 baseline).

#include <cuda_runtime.h>

#include <cstdio>

#include "../core/common/headers/cuda_helpers.cuh"
#include "../core/common/headers/cuda_verify.cuh"
#include "../core/common/headers/cuda_capture.cuh"
#include "../core/common/nvtx_utils.cuh"

constexpr int N = 1024;
constexpr int kIterations = 20;

__global__ void naive_matmul(const float* A, const float* B, float* C, int n) {
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row < n && col < n) {
    float sum = 0.0f;
    for (int k = 0; k < n; ++k) {
      sum += A[row * n + k] * B[k * n + col];
    }
    C[row * n + col] = sum;
  }
}

int main() {
    NVTX_RANGE("main");
  const size_t elements = static_cast<size_t>(N) * N;
  const size_t bytes = elements * sizeof(float);

  float *h_A = nullptr, *h_B = nullptr, *h_C = nullptr;
  CUDA_CHECK(cudaMallocHost(&h_A, bytes));
  CUDA_CHECK(cudaMallocHost(&h_B, bytes));
  CUDA_CHECK(cudaMallocHost(&h_C, bytes));

  for (size_t i = 0; i < elements; ++i) {
      NVTX_RANGE("setup");
    h_A[i] = (static_cast<int>((i * 37 + i / N * 17) % 63) - 31) * (1.0f / 32.0f);
    h_B[i] = (static_cast<int>((i * 23 + i / N * 29) % 61) - 30) * (1.0f / 32.0f);
  }

  float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
  CUDA_CHECK(cudaMalloc(&d_A, bytes));
  CUDA_CHECK(cudaMalloc(&d_B, bytes));
  CUDA_CHECK(cudaMalloc(&d_C, bytes));
  CUDA_CHECK(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice));

  dim3 block(32, 32);
  dim3 grid((N + block.x - 1) / block.x, (N + block.y - 1) / block.y);

  naive_matmul<<<grid, block>>>(d_A, d_B, d_C, N);
  CUDA_CHECK_LAST_ERROR();
  CUDA_CHECK(cudaDeviceSynchronize());

  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));

  if (aisp_capture::enabled()) {
      CUDA_CHECK(cudaMemset(d_C, 0xff, bytes));
  }
  CUDA_CHECK(cudaEventRecord(start));
  for (int iter = 0; iter < kIterations; ++iter) {
      NVTX_RANGE("compute_kernel:naive_matmul");
    naive_matmul<<<grid, block>>>(d_A, d_B, d_C, N);
    CUDA_CHECK_LAST_ERROR();
  }
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));

  float total_ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));
  const float avg_ms = total_ms / kIterations;
  CUDA_CHECK(cudaMemcpy(h_C, d_C, bytes, cudaMemcpyDeviceToHost));

  std::printf("Naive matmul (baseline): %.3f ms\n", avg_ms);
  std::printf("TIME_MS: %.9f\n", avg_ms);
  std::printf("C[0]=%.1f\n", h_C[0]);
  std::printf("AISP_TIMED_REPEATS: %d\n", kIterations);
  if (aisp_capture::enabled()) {
      const std::string capture_shape = aisp_capture::shape_2d(N, N);
      aisp_capture::write_host_tensor("input", "A", "float32", capture_shape.c_str(), h_A, bytes);
      aisp_capture::write_host_tensor("input", "B", "float32", capture_shape.c_str(), h_B, bytes);
      aisp_capture::write_host_tensor("output", "C", "float32", capture_shape.c_str(), h_C, bytes);
  }

#ifdef VERIFY
  float checksum = 0.0f;
  VERIFY_CHECKSUM(h_C, static_cast<int>(elements), &checksum);
  VERIFY_PRINT_CHECKSUM(checksum);
#endif

  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  CUDA_CHECK(cudaFree(d_A));
  CUDA_CHECK(cudaFree(d_B));
  CUDA_CHECK(cudaFree(d_C));
  CUDA_CHECK(cudaFreeHost(h_A));
  CUDA_CHECK(cudaFreeHost(h_B));
  CUDA_CHECK(cudaFreeHost(h_C));
  return 0;
}
