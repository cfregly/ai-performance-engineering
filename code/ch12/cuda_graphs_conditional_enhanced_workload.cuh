#pragma once

#include <cuda.h>
#include <cuda_runtime.h>

#include <cmath>

namespace aisp_conditional_enhanced {

constexpr int kElements = 1 << 16;
constexpr int kThreads = 256;
constexpr int kWarmupIterations = 10;
constexpr int kTimedIterations = 5000;

__host__ __device__ inline float input_value(int index) {
    return 0.25f + static_cast<float>((index * 17 + 3) % 257) / 1024.0f;
}

__host__ __device__ inline int branch_for(const float* x, int launch) {
    const int sample_index = (launch * 131 + 17) & (kElements - 1);
    const int input_bucket = static_cast<int>(x[sample_index] * 1024.0f);
    return (input_bucket + launch) & 1;
}

__global__ void record_predicate_kernel(
    const float* x,
    int* condition,
    const int* launch_index,
    int* branch_trace
) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const int launch = *launch_index;
        const int branch = branch_for(x, launch);
        *condition = branch;
        branch_trace[launch] = branch;
    }
}

#if CUDA_VERSION >= 12080
__global__ void set_conditional_kernel(
    cudaGraphConditionalHandle handle,
    const float* x,
    const int* launch_index,
    int* branch_trace
) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const int launch = *launch_index;
        const int branch = branch_for(x, launch);
        branch_trace[launch] = branch;
        cudaGraphSetConditional(handle, static_cast<unsigned int>(branch));
    }
}
#endif

__global__ void expensive_branch_kernel(
    const float* x,
    float* y,
    const int* launch_index,
    int n
) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= n) {
        return;
    }

    const int launch = *launch_index;
    const float source = x[index];
    const float launch_term = static_cast<float>(launch + 1) / 8192.0f;
    float work = source + launch_term;
    #pragma unroll
    for (int iteration = 0; iteration < 16; ++iteration) {
        work = sqrtf(
            work * work + 0.125f
            + static_cast<float>(iteration + 1) / 1024.0f
        );
    }
    y[index] = fmaf(work, 1.0f / 1024.0f, y[index]);
}

__global__ void cheap_branch_kernel(
    const float* x,
    float* y,
    const int* launch_index,
    int n
) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= n) {
        return;
    }

    const int launch = *launch_index;
    const float launch_term = static_cast<float>(launch + 1) / 8192.0f;
    y[index] = fmaf(x[index] + launch_term, 1.0f / 1024.0f, y[index]);
}

__global__ void advance_launch_kernel(int* launch_index) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        ++(*launch_index);
    }
}

inline bool validate_branch_trace(
    const float* x,
    const int* branch_trace,
    int launch_count,
    int* cheap_count,
    int* expensive_count
) {
    if (launch_count != kTimedIterations) {
        return false;
    }

    int cheap = 0;
    int expensive = 0;
    for (int launch = 0; launch < kTimedIterations; ++launch) {
        const int expected = branch_for(x, launch);
        if (branch_trace[launch] != expected) {
            return false;
        }
        cheap += expected == 0;
        expensive += expected != 0;
    }
    *cheap_count = cheap;
    *expensive_count = expensive;
    return cheap > 0 && expensive > 0;
}

}  // namespace aisp_conditional_enhanced
