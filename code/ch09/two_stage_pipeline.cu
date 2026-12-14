#include <assert.h>
#include <cooperative_groups.h>
#include <cuda/pipeline>
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <cstdlib>
#include "../core/common/nvtx_utils.cuh"

namespace cg = cooperative_groups;

constexpr int TILE_ELEMS = 128 * 32;
constexpr int THREADS = 256;

extern "C" __global__
void stage_ab_tiles(const float* __restrict__ globalA,
                    const float* __restrict__ globalB,
                    float* __restrict__ outC,
                    int tile_elems,
                    int num_tiles) {
    assert((tile_elems % (32 * 4)) == 0 && "tile_elems must be multiple of 128 floats");

    if (num_tiles <= 0) {
        return;
    }
    extern __shared__ __align__(32) float smem[];
    float* A0 = smem + 0 * tile_elems;
    float* A1 = smem + 1 * tile_elems;
    float* B0 = smem + 2 * tile_elems;
    float* B1 = smem + 3 * tile_elems;

    cg::thread_block block = cg::this_thread_block();

    constexpr auto scope = cuda::thread_scope_block;
    constexpr int stages = 2;
    // Suppress NVCC warning about dynamic initialization - cuda::pipeline_shared_state
    // is trivially initializable and designed for use with __shared__ memory
    #pragma nv_diag_suppress 20054
    __shared__ cuda::pipeline_shared_state<scope, stages> pstate;
    #pragma nv_diag_default 20054
    auto pipe = cuda::make_pipeline(block, &pstate);

    // Prime stage 0.
    pipe.producer_acquire();
    cuda::memcpy_async(block,
                       A0,
                       globalA,
                       cuda::aligned_size_t<32>(tile_elems * sizeof(float)),
                       pipe);
    cuda::memcpy_async(block,
                       B0,
                       globalB,
                       cuda::aligned_size_t<32>(tile_elems * sizeof(float)),
                       pipe);
    pipe.producer_commit();

    for (int tile = 0; tile < num_tiles; ++tile) {
        float* a_stage = (tile % 2 == 0) ? A0 : A1;
        float* b_stage = (tile % 2 == 0) ? B0 : B1;
        float* a_next = (tile % 2 == 0) ? A1 : A0;
        float* b_next = (tile % 2 == 0) ? B1 : B0;

        // Queue the opposite buffer before waiting on the oldest stage.
        // The last iteration only drains the pipeline.
        if (tile + 1 < num_tiles) {
            pipe.producer_acquire();
            cuda::memcpy_async(block,
                               a_next,
                               globalA + (tile + 1) * tile_elems,
                               cuda::aligned_size_t<32>(tile_elems * sizeof(float)),
                               pipe);
            cuda::memcpy_async(block,
                               b_next,
                               globalB + (tile + 1) * tile_elems,
                               cuda::aligned_size_t<32>(tile_elems * sizeof(float)),
                               pipe);
            pipe.producer_commit();
        }

        pipe.consumer_wait();
        block.sync();  // ensure shared memory is ready

        for (int i = threadIdx.x; i < tile_elems; i += blockDim.x) {
            outC[tile * tile_elems + i] = a_stage[i] + b_stage[i];
        }

        pipe.consumer_release();
    }
}

static void check(cudaError_t err) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
        std::abort();
    }
}

static bool check_pipeline(int tiles) {
    const int elems = tiles * TILE_ELEMS;

    // Exact integer sums distinguish neighboring elements and reused stages.
    std::vector<float> hA(elems), hB(elems), hC(elems);
    for (int i = 0; i < elems; ++i) {
        hA[i] = static_cast<float>(i);
        hB[i] = static_cast<float>(2 * i + 1);
    }

    float *dA = nullptr, *dB = nullptr, *dC = nullptr;
    check(cudaMalloc(&dA, elems * sizeof(float)));
    check(cudaMalloc(&dB, elems * sizeof(float)));
    check(cudaMalloc(&dC, elems * sizeof(float)));

    check(cudaMemcpy(dA, hA.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMemcpy(dB, hB.data(), elems * sizeof(float), cudaMemcpyHostToDevice));

    // Unwritten outputs must fail verification, including the last tile.
    check(cudaMemset(dC, 0xff, elems * sizeof(float)));
    dim3 grid(1);
    dim3 block(THREADS);
    size_t shared_bytes = 4 * TILE_ELEMS * sizeof(float);
    check(cudaFuncSetAttribute(stage_ab_tiles,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(shared_bytes)));
    check(cudaFuncSetAttribute(stage_ab_tiles,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               100));
    stage_ab_tiles<<<grid, block, shared_bytes>>>(dA, dB, dC, TILE_ELEMS, tiles);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());

    check(cudaMemcpy(hC.data(), dC, elems * sizeof(float), cudaMemcpyDeviceToHost));

    check(cudaFree(dA));
    check(cudaFree(dB));
    check(cudaFree(dC));

    NVTX_RANGE("verify");
    for (int i = 0; i < elems; ++i) {
        const float expected = hA[i] + hB[i];
        if (hC[i] != expected) {
            fprintf(stderr, "%d tiles, element %d: expected %g, got %g\n",
                    tiles, i, expected, hC[i]);
            return false;
        }
    }
    printf("%d tiles: verified %d sums\n", tiles, elems);
    return true;
}

int main() {
    NVTX_RANGE("main");
    for (int tiles : {1, 2, 3, 8}) {
        if (!check_pipeline(tiles)) {
            return EXIT_FAILURE;
        }
    }
    return EXIT_SUCCESS;
}
