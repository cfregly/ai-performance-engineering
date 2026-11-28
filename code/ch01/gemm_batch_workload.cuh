#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <vector>

#include "../core/common/headers/cuda_capture.cuh"

namespace gemm_batch {

inline constexpr int rows = 32;
inline constexpr int columns = 256;
inline constexpr int inner = 256;
inline constexpr int batches = 40;
inline constexpr int timed_iterations = 100;
inline constexpr uint32_t a_salt = 0x85ebca6b;
inline constexpr uint32_t b_salt = 0xc2b2ae35;

// These distinct dyadic values are exactly representable as TF32.
static __global__ void fill_matrix(float* matrix, int elements, int offset, uint32_t salt) {
    const int element = blockIdx.x * blockDim.x + threadIdx.x;
    if (element < elements) {
        uint32_t value = static_cast<uint32_t>(element + offset) ^ salt;
        value ^= value >> 16;
        value *= 0x7feb352d;
        value ^= value >> 15;
        value *= 0x846ca68b;
        value ^= value >> 16;
        matrix[element] = (static_cast<int>(value % 63) - 31) * (1.0f / 32.0f);
    }
}

inline cudaError_t initialize(float* matrix, int elements, int offset, uint32_t salt) {
    constexpr int threads = 256;
    const int blocks = (elements + threads - 1) / threads;
    fill_matrix<<<blocks, threads>>>(matrix, elements, offset, salt);
    return cudaGetLastError();
}

template <typename MatrixAt>
void capture_tensor(const char* role, const char* name, int rows, int columns, MatrixAt matrix_at) {
    if (!aisp_capture::enabled()) {
        return;
    }
    const size_t stride = static_cast<size_t>(rows) * columns;
    std::vector<float> host(stride * batches);
    for (int batch = 0; batch < batches; ++batch) {
        const cudaError_t status = cudaMemcpy(
            host.data() + batch * stride, matrix_at(batch),
            stride * sizeof(float), cudaMemcpyDeviceToHost);
        if (status != cudaSuccess) {
            std::fprintf(stderr, "Could not read matrix %s[%d]: %s\n", name, batch, cudaGetErrorString(status));
            std::exit(EXIT_FAILURE);
        }
    }
    const auto shape = std::to_string(batches) + "," + aisp_capture::shape_2d(rows, columns);
    aisp_capture::write_host_tensor(role, name, "float32", shape.c_str(), host.data(), host.size() * sizeof(float));
}

}  // namespace gemm_batch
