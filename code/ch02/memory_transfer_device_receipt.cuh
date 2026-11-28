#pragma once

#include <cuda_runtime.h>

#include <cstdio>

namespace transfer_capture {

struct DeviceIdentity {
  int ordinal = -1;
  cudaDeviceProp properties{};
};

inline cudaError_t observe(const void *buffer, int expected_device,
                           DeviceIdentity &identity) {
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

inline void emit(const char *role, const DeviceIdentity &identity) {
  std::printf("AISP_TRANSFER_DEVICE_V1 role=%s ordinal=%d uuid=", role, identity.ordinal);
  for (int index = 0; index < 16; ++index) {
    if (index == 4 || index == 6 || index == 8 || index == 10) {
      std::putchar('-');
    }
    const auto byte = static_cast<unsigned char>(identity.properties.uuid.bytes[index]);
    std::printf("%02x", static_cast<unsigned>(byte));
  }
  std::printf(" model_hex=");
  for (unsigned char character : identity.properties.name) {
    if (character == '\0') {
      break;
    }
    std::printf("%02x", static_cast<unsigned>(character));
  }
  std::putchar('\n');
}

} // namespace transfer_capture
