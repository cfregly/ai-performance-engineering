// Chapter 10: Book-aligned warp-specialized pipeline using cuda::pipeline for loader/compute/storer handoff.
#include <cuda/pipeline>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <numeric>

#include "../core/common/headers/cuda_capture.cuh"
#include "../core/common/headers/cuda_verify.cuh"
#include "../core/common/nvtx_utils.cuh"

namespace cg = cooperative_groups;

namespace {
constexpr int TILE_SIZE = 64;
constexpr int TILE_ELEMS = TILE_SIZE * TILE_SIZE;
constexpr int PIPELINE_STAGES = 2;
constexpr int WARPS_PER_BLOCK = 3;
constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * 32;

#define CUDA_CHECK(call)                                                            \
    do {                                                                            \
        cudaError_t status_ = (call);                                               \
        if (status_ != cudaSuccess) {                                               \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,     \
                         cudaGetErrorString(status_));                              \
            std::exit(EXIT_FAILURE);                                                \
        }                                                                           \
    } while (0)

__device__ void compute_full_tile(const float* __restrict__ A_tile,
                                  const float* __restrict__ B_tile,
                                  float* __restrict__ C_tile,
                                  int lane_id) {
    for (int idx = lane_id; idx < TILE_ELEMS; idx += warpSize) {
        int row = idx / TILE_SIZE;
        int col = idx % TILE_SIZE;
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < TILE_SIZE; ++k) {
            acc += A_tile[row * TILE_SIZE + k] * B_tile[k * TILE_SIZE + col];
        }
        C_tile[idx] = acc;
    }
}

__global__ void optimized_warp_specialized_kernel(const float* __restrict__ A_global,
                                                  const float* __restrict__ B_global,
                                                  float* __restrict__ C_global,
                                                  int num_tiles) {
    cg::thread_block cta = cg::this_thread_block();

    extern __shared__ float shared_mem[];
    float* A_stage_base = shared_mem;
    float* B_stage_base = A_stage_base + PIPELINE_STAGES * TILE_ELEMS;
    float* C_stage_base = B_stage_base + PIPELINE_STAGES * TILE_ELEMS;

    using pipeline_state_t = cuda::pipeline_shared_state<cuda::thread_scope_block, PIPELINE_STAGES>;
    __shared__ alignas(pipeline_state_t) unsigned char state_bytes[sizeof(pipeline_state_t)];
    auto* state = reinterpret_cast<pipeline_state_t*>(state_bytes);
    if (threadIdx.x == 0) {
        new (state) pipeline_state_t();
    }
    const int warp_id = threadIdx.x / warpSize;
    const int lane_id = threadIdx.x % warpSize;
    auto pipe = cuda::make_pipeline(cta, state);

    int stride = gridDim.x;
    for (int stage = 0; stage < PIPELINE_STAGES; ++stage) {
        int tile = blockIdx.x + stage * stride;
        if (tile >= num_tiles) {
            break;
        }
        size_t offset = static_cast<size_t>(tile) * TILE_ELEMS;
        float* stage_a = A_stage_base + stage * TILE_ELEMS;
        float* stage_b = B_stage_base + stage * TILE_ELEMS;

        pipe.producer_acquire();
        cuda::memcpy_async(
            cta,
            stage_a,
            A_global + offset,
            cuda::aligned_size_t<16>(static_cast<size_t>(TILE_ELEMS) * sizeof(float)),
            pipe);
        cuda::memcpy_async(
            cta,
            stage_b,
            B_global + offset,
            cuda::aligned_size_t<16>(static_cast<size_t>(TILE_ELEMS) * sizeof(float)),
            pipe);
        pipe.producer_commit();
    }
    __syncthreads();

    int tile_iter = 0;
    for (int tile = blockIdx.x; tile < num_tiles; tile += stride, ++tile_iter) {
        int stage = tile_iter % PIPELINE_STAGES;
        float* A_tile = A_stage_base + stage * TILE_ELEMS;
        float* B_tile = B_stage_base + stage * TILE_ELEMS;
        float* C_tile = C_stage_base + stage * TILE_ELEMS;
        size_t offset = static_cast<size_t>(tile) * TILE_ELEMS;

        // Block-scope pipeline collectives must remain outside warp-divergent branches.
        pipe.consumer_wait();
        __syncthreads();

        if (warp_id == 1) {
            compute_full_tile(A_tile, B_tile, C_tile, lane_id);
        }

        __syncthreads();

        if (warp_id == 2) {
            for (int idx = lane_id; idx < TILE_ELEMS; idx += warpSize) {
                C_global[offset + idx] = C_tile[idx];
            }
        }

        __syncthreads();
        pipe.consumer_release();
        __syncthreads();

        int next_tile = tile + PIPELINE_STAGES * stride;
        if (next_tile < num_tiles) {
            int next_stage = (tile_iter + PIPELINE_STAGES) % PIPELINE_STAGES;
            float* next_a = A_stage_base + next_stage * TILE_ELEMS;
            float* next_b = B_stage_base + next_stage * TILE_ELEMS;
            size_t next_offset = static_cast<size_t>(next_tile) * TILE_ELEMS;
            pipe.producer_acquire();
            cuda::memcpy_async(
                cta,
                next_a,
                A_global + next_offset,
                cuda::aligned_size_t<16>(static_cast<size_t>(TILE_ELEMS) * sizeof(float)),
                pipe);
            cuda::memcpy_async(
                cta,
                next_b,
                B_global + next_offset,
                cuda::aligned_size_t<16>(static_cast<size_t>(TILE_ELEMS) * sizeof(float)),
                pipe);
            pipe.producer_commit();
        }
        __syncthreads();
    }
}

void run_optimized(int tiles) {
    const size_t bytes = static_cast<size_t>(tiles) * TILE_ELEMS * sizeof(float);
    std::vector<float> h_A(bytes / sizeof(float));
    std::vector<float> h_B(bytes / sizeof(float));
    std::vector<float> h_C(bytes / sizeof(float));
    std::iota(h_A.begin(), h_A.end(), 0.0f);
    std::iota(h_B.begin(), h_B.end(), 1.0f);

    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, bytes));
    CUDA_CHECK(cudaMalloc(&d_B, bytes));
    CUDA_CHECK(cudaMalloc(&d_C, bytes));

    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), bytes, cudaMemcpyHostToDevice));

    dim3 block(THREADS_PER_BLOCK);
    dim3 grid(std::min(tiles, 128));
    size_t shared_bytes = 3 * PIPELINE_STAGES * TILE_ELEMS * sizeof(float);

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaFuncSetAttribute(
        optimized_warp_specialized_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(shared_bytes)));
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    optimized_warp_specialized_kernel<<<grid, block, shared_bytes>>>(d_A, d_B, d_C, tiles);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

    CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, bytes, cudaMemcpyDeviceToHost));

    double checksum = 0.0;
    for (float v : h_C) {
        NVTX_RANGE("verify");
        checksum += v;
    }

    printf("optimized_warp_specialized_pipeline: %d tiles, %.6f ms, checksum %.3f\n",
           tiles, ms, checksum / h_C.size());

    if (aisp_capture::enabled()) {
        const std::string shape = std::to_string(tiles) + "," +
                                  std::to_string(TILE_SIZE) + "," +
                                  std::to_string(TILE_SIZE);
        aisp_capture::write_host_tensor(
            "input", "A", "float32", shape.c_str(), h_A.data(), bytes);
        aisp_capture::write_host_tensor(
            "input", "B", "float32", shape.c_str(), h_B.data(), bytes);
        aisp_capture::write_host_tensor(
            "output", "C", "float32", shape.c_str(), h_C.data(), bytes);
    }

#ifdef VERIFY
    VERIFY_PRINT_CHECKSUM(static_cast<float>(checksum));
#endif

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
}
}  // namespace

int main() {
    NVTX_RANGE("main");
    run_optimized(512);
    return 0;
}
