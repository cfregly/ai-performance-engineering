// baseline_cuda_graphs_conditional_enhanced.cu -- Standard approach (baseline).

#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <vector>
#include "../core/common/headers/cuda_capture.cuh"
#include "../core/common/headers/cuda_verify.cuh"
#include "../core/common/nvtx_utils.cuh"

#define CUDA_CHECK(call)                                                     \
  do {                                                                       \
    cudaError_t status = (call);                                             \
    if (status != cudaSuccess) {                                             \
      std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,     \
                    cudaGetErrorString(status));                              \
      std::exit(EXIT_FAILURE);                                               \
    }                                                                        \
  } while (0)

constexpr int N = 1 << 16;

__global__ void expensive_kernel(float* data, int n, float scale) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float val = data[idx];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            val = sqrtf(val * val + scale) * 0.99f;
        }
        data[idx] = val;
    }
}

__global__ void cheap_kernel(float* data, int n, float scale) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        data[idx] *= scale;
    }
}

__global__ void predicate_kernel(int* condition, float* data, int n, float threshold) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *condition = (data[0] > threshold) ? 1 : 0;
    }
}

int main() {
    NVTX_RANGE("main");
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== Baseline Conditional Graphs Enhanced (Standard Dynamic Dispatch) ===\n");
    std::printf("Architecture: %s (SM %d.%d)\n", prop.name, prop.major, prop.minor);
    
    size_t bytes = N * sizeof(float);
    float *d_data = nullptr;
    
    CUDA_CHECK(cudaMalloc(&d_data, bytes));
    
    std::vector<float> h_data(N);
    for (int i = 0; i < N; ++i) {
        NVTX_RANGE("setup");
        h_data[i] = 1.0f + (i % 100) * 0.01f;
    }
    CUDA_CHECK(cudaMemcpy(d_data, h_data.data(), bytes, cudaMemcpyHostToDevice));
    
    dim3 block(256);
    dim3 grid((N + block.x - 1) / block.x);
    
    constexpr int ITERS = 5000;
    constexpr float THRESHOLD = 0.5f;
    
    int *d_condition = nullptr;
    CUDA_CHECK(cudaMalloc(&d_condition, sizeof(int)));
    
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    
    // The input and expensive transform keep the predicate true.
    // Check that specialization is valid for every measured dispatch.
    bool stayed_on_expensive_path = true;
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < ITERS; ++i) {
        NVTX_RANGE("transfer_sync:d2h");
        predicate_kernel<<<1, 1>>>(d_condition, d_data, N, THRESHOLD);
        
        int h_condition = 0;
        CUDA_CHECK(cudaMemcpy(&h_condition, d_condition, sizeof(int), cudaMemcpyDeviceToHost));
        
        if (h_condition) {
            expensive_kernel<<<grid, block>>>(d_data, N, 1.01f);
        } else {
            stayed_on_expensive_path = false;
            cheap_kernel<<<grid, block>>>(d_data, N, 0.99f);
        }
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaDeviceSynchronize());
    
    if (!stayed_on_expensive_path) {
        std::fprintf(stderr, "Input left the graph specialization\n");
        return EXIT_FAILURE;
    }

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    
    std::printf("Baseline (individual kernel launches): %.2f ms (%.6f ms/iter)\n", ms, ms / ITERS);
    std::printf("Note: Comparing kernel launch overhead vs CUDA graph replay\n");


    if (aisp_capture::enabled()) {
        const auto shape = std::to_string(N);
        aisp_capture::write_host_tensor("input", "x", "float32", shape.c_str(), h_data.data(), bytes);
        aisp_capture::copy_device_tensor_to_host_and_write(
            "output", "y", "float32", shape.c_str(), h_data.data(), d_data, bytes);
    }

#ifdef VERIFY
    CUDA_CHECK(cudaMemcpy(h_data.data(), d_data, bytes, cudaMemcpyDeviceToHost));
    double checksum = 0.0;
    for (float v : h_data) {
        checksum += std::abs(v);
    }
    VERIFY_PRINT_CHECKSUM(static_cast<float>(checksum));
#endif
    
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_condition));
    CUDA_CHECK(cudaFree(d_data));
    
    return 0;
}
