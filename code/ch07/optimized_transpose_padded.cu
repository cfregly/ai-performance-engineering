// optimized_transpose_padded.cu -- shared-memory transpose with padding (Chapter 7 optimized).

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <vector>

#include "../core/common/headers/cuda_helpers.cuh"
#include "../core/common/headers/cuda_verify.cuh"
#include "../core/common/headers/cuda_capture.cuh"
#include "../core/common/nvtx_utils.cuh"

constexpr int WIDTH = 4096;
constexpr int TILE_DIM = 64;
constexpr int BLOCK_ROWS = 8;
constexpr int REPEAT = 200;

__global__ void transpose_padded(const float* __restrict__ idata, float* __restrict__ odata, int width) {
  __shared__ float tile[TILE_DIM][TILE_DIM + 1];

  int x = blockIdx.x * TILE_DIM + threadIdx.x;
  int y = blockIdx.y * TILE_DIM + threadIdx.y;

  for (int j = 0; j < TILE_DIM; j += BLOCK_ROWS) {
    if (x < width && (y + j) < width) {
      tile[threadIdx.y + j][threadIdx.x] = idata[(y + j) * width + x];
    }
  }
  __syncthreads();

  x = blockIdx.y * TILE_DIM + threadIdx.x;
  y = blockIdx.x * TILE_DIM + threadIdx.y;

  for (int j = 0; j < TILE_DIM; j += BLOCK_ROWS) {
    if (x < width && (y + j) < width) {
      odata[(y + j) * width + x] = tile[threadIdx.x][threadIdx.y + j];
    }
  }
}

float checksum(const std::vector<float>& data) {
  double acc = 0.0;
  for (float v : data) {
      NVTX_RANGE("verify");
      acc += static_cast<double>(v);
  }
  return static_cast<float>(acc / static_cast<double>(data.size()));
}

int main() {
    NVTX_RANGE("main");
  const size_t bytes = static_cast<size_t>(WIDTH) * WIDTH * sizeof(float);

  std::vector<float> h_in(static_cast<size_t>(WIDTH) * WIDTH);
  std::vector<float> h_out(static_cast<size_t>(WIDTH) * WIDTH, 0.0f);

  for (size_t i = 0; i < h_in.size(); ++i) {
      NVTX_RANGE("setup");
    h_in[i] = static_cast<float>((i % 1024) - 512) / 128.0f;
  }

  float *d_in = nullptr, *d_out = nullptr;
  CUDA_CHECK(cudaMalloc(&d_in, bytes));
  CUDA_CHECK(cudaMalloc(&d_out, bytes));
  CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), bytes, cudaMemcpyHostToDevice));

  dim3 block(TILE_DIM, BLOCK_ROWS);
  dim3 grid((WIDTH + TILE_DIM - 1) / TILE_DIM, (WIDTH + TILE_DIM - 1) / TILE_DIM);

  // Warmup.
  transpose_padded<<<grid, block>>>(d_in, d_out, WIDTH);
  CUDA_CHECK_LAST_ERROR();
  CUDA_CHECK(cudaDeviceSynchronize());

  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));

  if (aisp_capture::enabled()) {
      CUDA_CHECK(cudaMemset(d_out, 0xff, bytes));
  }
  CUDA_CHECK(cudaEventRecord(start));
  for (int i = 0; i < REPEAT; ++i) {
      NVTX_RANGE("compute_kernel:transpose_padded");
    transpose_padded<<<grid, block>>>(d_in, d_out, WIDTH);
  }
  CUDA_CHECK_LAST_ERROR();
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));

  float total_ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));
  const float avg_ms = total_ms / static_cast<float>(REPEAT);
  std::printf("Transpose (padded, optimized): %.3f ms\n", avg_ms);
  std::printf("TIME_MS: %.9f\n", avg_ms);

  CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, bytes, cudaMemcpyDeviceToHost));
  std::printf("Output checksum: %.6f\n", checksum(h_out));
  std::printf("AISP_TIMED_REPEATS: %d\n", REPEAT);
  if (aisp_capture::enabled()) {
      const std::string capture_shape = aisp_capture::shape_2d(WIDTH, WIDTH);
      aisp_capture::write_host_tensor("input", "x", "float32", capture_shape.c_str(), h_in.data(), bytes);
      aisp_capture::write_host_tensor("output", "y", "float32", capture_shape.c_str(), h_out.data(), bytes);
  }

#ifdef VERIFY
  float verify_checksum = 0.0f;
  VERIFY_CHECKSUM(h_out.data(), static_cast<int>(h_out.size()), &verify_checksum);
  VERIFY_PRINT_CHECKSUM(verify_checksum);
#endif

  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  CUDA_CHECK(cudaFree(d_in));
  CUDA_CHECK(cudaFree(d_out));
  return 0;
}
