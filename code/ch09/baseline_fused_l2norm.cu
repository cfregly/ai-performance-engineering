// baseline_fused_l2norm.cu -- Naive L2 norm with 4 separate kernels (baseline).

#include <cuda_runtime.h>
#include <iostream>
#include <chrono>

#include "../core/common/headers/cuda_verify.cuh"
#include "../core/common/headers/cuda_capture.cuh"
#include "../core/common/headers/cuda_helpers.cuh"
#include "../core/common/nvtx_utils.cuh"

// Naive implementation: separate kernels (low arithmetic intensity)
__global__ void squareKernel(const float* in, float* out, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        out[i] = in[i] * in[i];
    }
}

__global__ void addKernel(const float* a, const float* b, float* out, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        out[i] = a[i] + b[i];
    }
}

__global__ void sqrtKernel(const float* in, float* out, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        out[i] = sqrtf(in[i]);
    }
}

void naiveL2Norm(const float* a, const float* b, float* out, int N, 
                 float* temp1, float* temp2, float* temp3) {
    dim3 blockSize(256);
    dim3 gridSize((N + blockSize.x - 1) / blockSize.x);
    
    // 4 separate kernel launches
    squareKernel<<<gridSize, blockSize>>>(a, temp1, N);
    squareKernel<<<gridSize, blockSize>>>(b, temp2, N);
    addKernel<<<gridSize, blockSize>>>(temp1, temp2, temp3, N);
    sqrtKernel<<<gridSize, blockSize>>>(temp3, out, N);

}

int main() {
    NVTX_RANGE("main");
    const int N = 1 << 20;  // 1M elements
    const size_t bytes = N * sizeof(float);
    
    float* h_a = (float*)malloc(bytes);
    float* h_b = (float*)malloc(bytes);
    float* h_out = (float*)malloc(bytes);
    
    for (int i = 0; i < N; ++i) {
        NVTX_RANGE("iteration");
        h_a[i] = static_cast<float>(i % 100) / 100.0f;
        h_b[i] = static_cast<float>((i + 50) % 100) / 100.0f;
    }
    
    float* d_a = nullptr;
    float* d_b = nullptr;
    float* d_out = nullptr;
    float* d_temp1 = nullptr;
    float* d_temp2 = nullptr;
    float* d_temp3 = nullptr;
    
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMalloc(&d_out, bytes));
    CUDA_CHECK(cudaMalloc(&d_temp1, bytes));
    CUDA_CHECK(cudaMalloc(&d_temp2, bytes));
    CUDA_CHECK(cudaMalloc(&d_temp3, bytes));
    
    CUDA_CHECK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));
    
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    
    naiveL2Norm(d_a, d_b, d_out, N, d_temp1, d_temp2, d_temp3);
    CUDA_CHECK(cudaDeviceSynchronize());
    if (aisp_capture::enabled()) {
        CUDA_CHECK(cudaMemset(d_out, 0xff, bytes));
    }
    const int iterations = 100;
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iterations; i++) {
        NVTX_RANGE("iteration");
        naiveL2Norm(d_a, d_b, d_out, N, d_temp1, d_temp2, d_temp3);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventSynchronize(stop));
    
    float time_total;
    cudaEventElapsedTime(&time_total, start, stop);
    float time_avg = time_total / iterations;
    
    printf("Naive L2 norm (4 kernels, baseline): %.3f ms\n", time_avg);

    std::printf("TIME_MS: %.9f\n", time_avg);
    std::printf("AISP_TIMED_REPEATS: %d\n", iterations);
    if (aisp_capture::enabled()) {
        const std::string shape = std::to_string(N);
        aisp_capture::write_host_tensor("input", "A", "float32", shape.c_str(), h_a, bytes);
        aisp_capture::write_host_tensor("input", "B", "float32", shape.c_str(), h_b, bytes);
        aisp_capture::copy_device_tensor_to_host_and_write(
            "output", "C", "float32", shape.c_str(), h_out, d_out, bytes);
    }

#ifdef VERIFY
    CUDA_CHECK(cudaMemcpy(h_out, d_out, bytes, cudaMemcpyDeviceToHost));
    double checksum = 0.0;
    for (int i = 0; i < N; ++i) {
        NVTX_RANGE("verify");
        checksum += static_cast<double>(h_out[i]);
    }
    VERIFY_PRINT_CHECKSUM(static_cast<float>(checksum));
#endif
    
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    free(h_a);
    free(h_b);
    free(h_out);
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_out);
    cudaFree(d_temp1);
    cudaFree(d_temp2);
    cudaFree(d_temp3);
    
    return 0;
}
