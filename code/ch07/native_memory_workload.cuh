#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <vector>

#include "../core/common/headers/cuda_capture.cuh"

namespace memory_workload {

static __global__ void fill_pattern(float* buffer, size_t elements, uint32_t salt) {
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < elements; index += stride) {
        uint32_t value = static_cast<uint32_t>(index) ^ salt;
        value ^= value >> 16;
        value *= 0x7feb352d;
        value ^= value >> 15;
        buffer[index] = (static_cast<int>(value % 65521) - 32760) * (1.0f / 128.0f);
    }
}

inline cudaError_t initialize(void* device, size_t elements, uint32_t salt) {
    fill_pattern<<<1024, 256>>>(static_cast<float*>(device), elements, salt);
    return cudaGetLastError();
}

inline void capture_vector(const char* role, const char* name, const void* device, size_t elements) {
    if (!aisp_capture::enabled()) {
        return;
    }
    std::vector<float> host(elements);
    const std::string shape = std::to_string(elements);
    aisp_capture::copy_device_tensor_to_host_and_write(
        role, name, "float32", shape.c_str(), host.data(), device, elements * sizeof(float));
}

}  // namespace memory_workload
