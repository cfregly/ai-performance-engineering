// optimized_hbm_copy.cu -- 256-byte bursts for Blackwell HBM.
// CUDA 13 + Blackwell: Uses Float8 (32-byte aligned) for 256-bit loads

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#include "../core/common/headers/cuda_helpers.cuh"
#include "../core/common/headers/cuda_verify.cuh"
#include "native_memory_workload.cuh"
#include "../core/common/nvtx_utils.cuh"

// CUDA 13 + Blackwell: 32-byte aligned type for 256-bit loads
struct alignas(32) Float8 {
    float elems[8];
};
static_assert(sizeof(Float8) == 32, "Float8 must be 32 bytes");
static_assert(alignof(Float8) == 32, "Float8 must be 32-byte aligned");

// HBM optimized copy - 256-bit loads, 256-byte bursts
__global__ void hbm_copy(Float8* dst, const Float8* src, size_t n) {
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = gridDim.x * blockDim.x;
    
    constexpr int VECTORS_PER_LOOP = 4;  // 128 bytes per iteration
    for (size_t base = tid * VECTORS_PER_LOOP; base < n; base += stride * VECTORS_PER_LOOP) {
        #pragma unroll
        for (int i = 0; i < VECTORS_PER_LOOP; ++i) {
            size_t idx = base + i;
            if (idx >= n) break;
            dst[idx] = src[idx];  // 256-bit load/store
        }
    }
}

int main() {
    NVTX_RANGE("main");
    const size_t size_bytes = 256 * 1024 * 1024;  // 256 MB
    const size_t n_vec8 = size_bytes / sizeof(Float8);
    
    Float8 *d_src, *d_dst;
    CUDA_CHECK(cudaMalloc(&d_src, size_bytes));
    CUDA_CHECK(cudaMalloc(&d_dst, size_bytes));
    CUDA_CHECK(memory_workload::initialize(d_src, size_bytes / sizeof(float), 0x85ebca6b));
    
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // Size the grid to the device. A fixed 256-block grid leaves a ~148-SM GB300 almost
    // empty (~1.7 blocks/SM), so the grid-stride copy never has enough in-flight requests
    // to saturate HBM. Many resident waves per SM expose enough memory-level parallelism.
    int num_sms = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, 0));
    const int threads = 256;
    const int blocks = num_sms * 32;

    const int iterations = 100;
    const int warmup_iterations = 5;
    {
        NVTX_RANGE("warmup:hbm_copy");
        for (int i = 0; i < warmup_iterations; ++i) {
            hbm_copy<<<blocks, threads>>>(d_dst, d_src, n_vec8);
            CUDA_CHECK_LAST_ERROR();
        }
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    if (aisp_capture::enabled()) {
        CUDA_CHECK(cudaMemset(d_dst, 0xff, size_bytes));
    }
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iterations; i++) {
        NVTX_RANGE("compute_kernel:hbm_copy");
        hbm_copy<<<blocks, threads>>>(d_dst, d_src, n_vec8);
        CUDA_CHECK_LAST_ERROR();
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    
    float ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    float avg_ms = ms / iterations;
    double bw_tbs = (size_bytes * 2 / (avg_ms / 1000.0)) / 1e12;
    
    printf("HBM (Float8, 256-byte bursts): %.2f ms, %.2f TB/s\n", avg_ms, bw_tbs);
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
    VERIFY_CHECKSUM(h_verify, static_cast<int>(size_bytes / sizeof(float)), &checksum);
    VERIFY_PRINT_CHECKSUM(checksum);
    std::free(h_verify);
#endif
    
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_src));
    CUDA_CHECK(cudaFree(d_dst));
    
    return 0;
}



