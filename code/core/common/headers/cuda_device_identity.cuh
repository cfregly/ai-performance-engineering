#pragma once

#include <cuda_runtime.h>

namespace aisp_cuda_device {

struct DeviceIdentity {
    int ordinal = -1;
    cudaDeviceProp properties{};
};

inline cudaError_t observe(const void* buffer, int expected_device, DeviceIdentity& identity) {
    cudaPointerAttributes attributes{};
    const auto status = cudaPointerGetAttributes(&attributes, buffer);
    if (status != cudaSuccess) {
        return status;
    }
    if (attributes.type != cudaMemoryTypeDevice || attributes.device != expected_device) {
        return cudaErrorInvalidDevice;
    }
    identity.ordinal = attributes.device;
    return cudaGetDeviceProperties(&identity.properties, identity.ordinal);
}

} // namespace aisp_cuda_device
