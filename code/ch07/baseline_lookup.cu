// naive_lookup.cu -- naive scattered memory access example.

#include <cuda_runtime.h>
#include <cstdio>

#include "../core/common/headers/cuda_helpers.cuh"
#include "../core/common/headers/cuda_verify.cuh"
#include "../core/common/headers/cuda_capture.cuh"
#include "../core/common/nvtx_utils.cuh"

constexpr int N = 1 << 20;

constexpr int ITERATIONS = 200;
constexpr int RANDOM_STEPS = 64;

__device__ __forceinline__ int advance_lcg(int idx) {
  return (static_cast<unsigned>(idx) * 1664525u + 1013904223u) & (N - 1);
}

__global__ void lookupNaive(const float* table, const int* indices, float* out, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    float val = 0.0f;
    int index = indices[idx];
    #pragma unroll 8
    for (int iter = 0; iter < RANDOM_STEPS; ++iter) {
      val += __ldg(table + index);
      index = advance_lcg(index);
    }
    out[idx] = val;
  }
}

int main() {
    NVTX_RANGE("main");
  float *h_table, *h_out;
  int *h_indices;
  CUDA_CHECK(cudaMallocHost(&h_table, N * sizeof(float)));
  CUDA_CHECK(cudaMallocHost(&h_out, N * sizeof(float)));
  CUDA_CHECK(cudaMallocHost(&h_indices, N * sizeof(int)));

  for (int i = 0; i < N; ++i) {
      NVTX_RANGE("setup");
    h_table[i] = static_cast<float>(i);
    h_indices[i] = (i * 3) % N;
  }

  float *d_table, *d_out;
  int *d_indices;
  CUDA_CHECK(cudaMalloc(&d_table, N * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_indices, N * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(float)));

  CUDA_CHECK(cudaMemcpy(d_table, h_table, N * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_indices, h_indices, N * sizeof(int), cudaMemcpyHostToDevice));

  dim3 block(256);
  dim3 grid((N + block.x - 1) / block.x);
  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));

  {
    NVTX_RANGE("warmup:lookupNaive");
    lookupNaive<<<grid, block>>>(d_table, d_indices, d_out, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
  }
  if (aisp_capture::enabled()) {
      CUDA_CHECK(cudaMemset(d_out, 0xff, N * sizeof(float)));
  }
  CUDA_CHECK(cudaEventRecord(start));
  for (int iter = 0; iter < ITERATIONS; ++iter) {
      NVTX_RANGE("compute_kernel:lookupNaive");
    lookupNaive<<<grid, block>>>(d_table, d_indices, d_out, N);
  }
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));

  float elapsed_ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));
  float avg_ms = elapsed_ms / ITERATIONS;

  CUDA_CHECK(cudaMemcpy(h_out, d_out, N * sizeof(float), cudaMemcpyDeviceToHost));
  printf("out[0]=%.1f\n", h_out[0]);
  printf("TIME_MS: %.9f\n", avg_ms);
  std::printf("AISP_TIMED_REPEATS: %d\n", ITERATIONS);
  if (aisp_capture::enabled()) {
      const std::string shape = std::to_string(N);
      aisp_capture::write_host_tensor("input", "table", "float32", shape.c_str(), h_table, N * sizeof(float));
      aisp_capture::write_host_tensor("input", "indices", "int32", shape.c_str(), h_indices, N * sizeof(int));
      aisp_capture::write_host_tensor("output", "sums", "float32", shape.c_str(), h_out, N * sizeof(float));
  }

#ifdef VERIFY
  float checksum = 0.0f;
  VERIFY_CHECKSUM(h_out, N, &checksum);
  VERIFY_PRINT_CHECKSUM(checksum);
#endif

  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  CUDA_CHECK(cudaFree(d_table));
  CUDA_CHECK(cudaFree(d_indices));
  CUDA_CHECK(cudaFree(d_out));
  CUDA_CHECK(cudaFreeHost(h_table));
  CUDA_CHECK(cudaFreeHost(h_indices));
  CUDA_CHECK(cudaFreeHost(h_out));
  return 0;
}
