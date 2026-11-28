// baseline_copy_scalar.cu - Scalar memory copy (Ch7)
//
// WHAT: Naive scalar loads - 1 float (4 bytes) per memory operation.
// Simple memory copy benchmark for comparing scalar vs vectorized.
//
// WHY THIS IS SLOWER:
//   - Each thread issues individual 4-byte loads/stores
//   - High instruction count per byte transferred
//   - Does NOT saturate HBM bandwidth

#include <cuda_runtime.h>
#include <cstdio>

#include "../core/common/headers/cuda_verify.cuh"
#include "native_memory_workload.cuh"
#include "../core/common/nvtx_utils.cuh"

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,   \
                    cudaGetErrorString(err));                                  \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

constexpr int NUM_FLOATS = 64 * 1024 * 1024;  // 64M floats = 256 MB
constexpr int BLOCK_SIZE = 256;

// Scalar copy: 1 float per thread
__global__ void copyScalar(const float* __restrict__ in,
                           float* __restrict__ out,
                           int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = in[idx];  // 4-byte load, 4-byte store
    }
}

int main() {
    NVTX_RANGE("main");
    printf("Baseline: Scalar (4-byte) Copy\n");
    printf("==============================\n");
    
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s (SM %d.%d)\n\n", prop.name, prop.major, prop.minor);
    
    size_t bytes = NUM_FLOATS * sizeof(float);
    printf("Data size: %zu MB\n", bytes / (1024 * 1024));
    printf("Total transfer: %zu MB (1 read + 1 write)\n\n", 2 * bytes / (1024 * 1024));
    
    // Allocate
    float *d_in, *d_out;
    CUDA_CHECK(cudaMalloc(&d_in, bytes));
    CUDA_CHECK(cudaMalloc(&d_out, bytes));
    
    // Initialize
    float* h_data = new float[NUM_FLOATS];
    for (int i = 0; i < NUM_FLOATS; ++i) {
        NVTX_RANGE("setup");
        h_data[i] = (float)i;
    }
    CUDA_CHECK(cudaMemcpy(d_in, h_data, bytes, cudaMemcpyHostToDevice));
    
    // Setup timing
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    
    dim3 block(BLOCK_SIZE);
    dim3 grid((NUM_FLOATS + BLOCK_SIZE - 1) / BLOCK_SIZE);
    
    // Warmup
    for (int i = 0; i < 5; ++i) {
        NVTX_RANGE("warmup");
        copyScalar<<<grid, block>>>(d_in, d_out, NUM_FLOATS);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Benchmark
    const int iterations = 20;
    if (aisp_capture::enabled()) {
        CUDA_CHECK(cudaMemset(d_out, 0xff, bytes));
    }
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iterations; ++i) {
        NVTX_RANGE("compute_kernel:copyScalar");
        copyScalar<<<grid, block>>>(d_in, d_out, NUM_FLOATS);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    
    float ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    ms /= iterations;
    
    // Calculate bandwidth (read + write)
    float bandwidth_gb = (2.0f * bytes) / (ms / 1000.0f) / 1e9f;
    
    printf("Results:\n");
    printf("  Time: %.3f ms\n", ms);
    printf("  Bandwidth: %.1f GB/s\n", bandwidth_gb);
    printf("TIME_MS: %.9f\n", ms);

    std::printf("AISP_TIMED_REPEATS: %d\n", iterations);
    if (aisp_capture::enabled()) {
        const std::string capture_shape = std::to_string(NUM_FLOATS);
        aisp_capture::write_host_tensor("input", "x", "float32", capture_shape.c_str(), h_data, bytes);
        memory_workload::capture_vector("output", "y", d_out, NUM_FLOATS);
    }

#ifdef VERIFY
    float* h_verify = new float[NUM_FLOATS];
    CUDA_CHECK(cudaMemcpy(h_verify, d_out, bytes, cudaMemcpyDeviceToHost));
    float checksum = 0.0f;
    VERIFY_CHECKSUM(h_verify, NUM_FLOATS, &checksum);
    VERIFY_PRINT_CHECKSUM(checksum);
    delete[] h_verify;
#endif
    
    // Cleanup
    delete[] h_data;
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
    
    return 0;
}
