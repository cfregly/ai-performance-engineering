// optimized_pipeline_3stage.cu - Multi-Stream Parallel Execution (Ch10)
//
// WHAT: Use multiple CUDA streams to overlap independent work.
// Different segments can execute in parallel on the GPU.
//
// WHY THIS IS FASTER:
//   - Independent segments execute concurrently
//   - Better GPU utilization
//   - Multiple kernel waves in flight
//
// COMPARE WITH: baseline_pipeline_3stage.cu
//   - Baseline executes sequentially on single stream
//   - No parallelism between segments

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

#include "../core/common/headers/cuda_capture.cuh"
#include "../core/common/headers/cuda_verify.cuh"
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

constexpr int BLOCK_SIZE = 256;
constexpr int NUM_STREAMS = 32;  // Multiple streams for parallelism

//============================================================================
// Same compute kernel as baseline
//============================================================================

__global__ void compute_segment(
    const float* __restrict__ input,
    float* __restrict__ output,
    int offset,
    int size
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < size) {
        float val = input[offset + idx];
        // Same compute work as baseline
        #pragma unroll 4
        for (int i = 0; i < 8; ++i) {
            val = sinf(val) * cosf(val) + tanhf(val * 0.5f);
        }
        output[offset + idx] = val;
    }
}

//============================================================================
// Benchmark
//============================================================================

int main() {
    NVTX_RANGE("main");
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    
    printf("Optimized Multi-Stream Execution\n");
    printf("================================\n");
    printf("Device: %s\n\n", prop.name);
    
    // Problem size - same as baseline
    const int N = 8 * 1024 * 1024;  // 8M elements
    const int NUM_SEGMENTS = 128;
    const int SEGMENT_SIZE = N / NUM_SEGMENTS;
    
    printf("Elements: %d (%.1f MB)\n", N, N * sizeof(float) / 1e6);
    printf("Segments: %d x %d elements\n", NUM_SEGMENTS, SEGMENT_SIZE);
    printf("Streams: %d (parallel execution)\n", NUM_STREAMS);
    printf("Approach: Round-robin segment dispatch to streams\n\n");
    
    // Allocate
    float *d_input, *d_output;
    CUDA_CHECK(cudaMalloc(&d_input, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output, N * sizeof(float)));
    
    // Initialize
    std::vector<float> h_input(N);
    NVTX_RANGE("setup");
    for (int i = 0; i < N; ++i) {
        h_input[i] = 0.5f;
    }
    CUDA_CHECK(cudaMemcpy(d_input, h_input.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    
    // Create streams
    cudaStream_t streams[NUM_STREAMS];
    for (int i = 0; i < NUM_STREAMS; ++i) {
        CUDA_CHECK(cudaStreamCreate(&streams[i]));
    }
    
    dim3 block(BLOCK_SIZE);
    dim3 grid((SEGMENT_SIZE + BLOCK_SIZE - 1) / BLOCK_SIZE);
    
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    
    const int warmup = 3;
    const int iterations = 20;
    
    // Warmup
    NVTX_RANGE("warmup");
    for (int iter = 0; iter < warmup; ++iter) {
        for (int seg = 0; seg < NUM_SEGMENTS; ++seg) {
            int offset = seg * SEGMENT_SIZE;
            int stream_idx = seg % NUM_STREAMS;
            compute_segment<<<grid, block, 0, streams[stream_idx]>>>(
                d_input, d_output, offset, SEGMENT_SIZE);
        }
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    if (aisp_capture::enabled()) {
        CUDA_CHECK(cudaMemset(d_output, 0xff, N * sizeof(float)));
    }
    
    // Benchmark - parallel execution on multiple streams
    NVTX_RANGE("benchmark");
    CUDA_CHECK(cudaEventRecord(start));
    for (int iter = 0; iter < iterations; ++iter) {
        for (int seg = 0; seg < NUM_SEGMENTS; ++seg) {
            int offset = seg * SEGMENT_SIZE;
            int stream_idx = seg % NUM_STREAMS;
            compute_segment<<<grid, block, 0, streams[stream_idx]>>>(
                d_input, d_output, offset, SEGMENT_SIZE);
        }
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    
    float ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    float avg_ms = ms / iterations;
    
    printf("Results:\n");
    printf("  Time: %.3f ms\n", avg_ms);
    printf("AISP_PIPELINE_3STAGE_OPTIMIZED_TIME_MS: %.9f\n", avg_ms);
    printf("AISP_TIMED_REPEATS: %d\n", iterations);
    printf("\nNote: Independent segments execute in parallel across streams.\n");
    printf("Better GPU utilization = faster execution.\n");

    std::vector<float> h_output(N);
    CUDA_CHECK(cudaMemcpy(h_output.data(), d_output, N * sizeof(float), cudaMemcpyDeviceToHost));
    aisp_capture::write_host_tensor(
        "input", "input", "float32", "8388608", h_input.data(), N * sizeof(float));
    aisp_capture::write_host_tensor(
        "output", "output", "float32", "8388608", h_output.data(), N * sizeof(float));
#ifdef VERIFY
    double checksum = 0.0;
    NVTX_RANGE("verify");
    for (float v : h_output) {
        checksum += static_cast<double>(v);
    }
    VERIFY_PRINT_CHECKSUM(static_cast<float>(checksum));
#endif
    
    // Cleanup
    NVTX_RANGE("cleanup");
    for (int i = 0; i < NUM_STREAMS; ++i) {
        CUDA_CHECK(cudaStreamDestroy(streams[i]));
    }
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
    
    return 0;
}
