#pragma once

#include "../core/common/headers/cuda_device_identity.cuh"

#include <cstdio>

namespace transfer_capture {

using aisp_cuda_device::DeviceIdentity;
using aisp_cuda_device::observe;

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
