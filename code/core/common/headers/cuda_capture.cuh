#pragma once

// Opt-in full-tensor capture for native benchmark executables.
//
// Capture is dormant unless the Python harness sets AISP_CAPTURE_DIR. Callers
// write tensors only after their CUDA-event timing region has completed. The
// Python side validates every declared tensor, byte count, file, and record.

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#ifdef __CUDACC__
#include <cuda_runtime_api.h>
#endif

namespace aisp_capture {

#if defined(VERIFY)
inline constexpr const char* build_mode = "verify";
#elif defined(ENABLE_NVTX_PROFILING)
inline constexpr const char* build_mode = "profile";
#else
inline constexpr const char* build_mode = "perf";
#endif

inline const char* capture_dir() {
    const char* value = std::getenv("AISP_CAPTURE_DIR");
    return value != nullptr && value[0] != '\0' ? value : nullptr;
}

inline bool enabled() {
    return capture_dir() != nullptr;
}

inline std::string indexed_name(const char* base, int index) {
    return std::string(base) + std::to_string(index);
}

inline std::string shape_2d(size_t rows, size_t columns) {
    return std::to_string(rows) + "," + std::to_string(columns);
}

inline bool valid_component(const char* value) {
    if (value == nullptr || value[0] == '\0') {
        return false;
    }
    for (const unsigned char* cursor = reinterpret_cast<const unsigned char*>(value);
         *cursor != '\0'; ++cursor) {
        const bool alpha = (*cursor >= 'a' && *cursor <= 'z') ||
                           (*cursor >= 'A' && *cursor <= 'Z');
        const bool digit = *cursor >= '0' && *cursor <= '9';
        if (!(alpha || digit || *cursor == '_')) {
            return false;
        }
    }
    return true;
}

inline void write_host_tensor(const char* role,
                              const char* name,
                              const char* dtype,
                              const char* shape,
                              const void* data,
                              size_t bytes) {
    const char* directory = capture_dir();
    if (directory == nullptr) {
        return;
    }
    if ((std::strcmp(role, "input") != 0 && std::strcmp(role, "output") != 0) ||
        !valid_component(name) || !valid_component(dtype) || shape == nullptr ||
        shape[0] == '\0' || data == nullptr || bytes == 0) {
        std::fprintf(stderr, "Invalid AISP native capture tensor declaration.\n");
        std::exit(EXIT_FAILURE);
    }

    const std::string filename = std::string(role) + "_" + name + ".bin";
    const std::string path = std::string(directory) + "/" + filename;
    std::FILE* file = std::fopen(path.c_str(), "wb");
    if (file == nullptr) {
        std::fprintf(stderr, "Could not open native capture file %s: %s\n",
                     path.c_str(), std::strerror(errno));
        std::exit(EXIT_FAILURE);
    }
    const size_t written = std::fwrite(data, 1, bytes, file);
    const int close_status = std::fclose(file);
    if (written != bytes || close_status != 0) {
        std::fprintf(stderr,
                     "Could not write complete native capture file %s: "
                     "wrote %zu of %zu bytes.\n",
                     path.c_str(), written, bytes);
        std::exit(EXIT_FAILURE);
    }

    std::printf(
        "AISP_CAPTURE_V1 role=%s name=%s dtype=%s shape=%s bytes=%zu "
        "file=%s phase=post_timing build=%s\n",
        role, name, dtype, shape, bytes, filename.c_str(), build_mode);
    std::fflush(stdout);
}

#ifdef __CUDACC__
inline void copy_device_tensor_to_host_and_write(const char* role,
                                                 const char* name,
                                                 const char* dtype,
                                                 const char* shape,
                                                 void* host_data,
                                                 const void* device_data,
                                                 size_t bytes) {
    if (!enabled()) {
        return;
    }
    if (host_data == nullptr || device_data == nullptr || bytes == 0) {
        std::fprintf(stderr, "Invalid AISP native device capture declaration.\n");
        std::exit(EXIT_FAILURE);
    }
    const cudaError_t copy_status =
        cudaMemcpy(host_data, device_data, bytes, cudaMemcpyDeviceToHost);
    if (copy_status != cudaSuccess) {
        std::fprintf(stderr, "Could not materialize native capture tensor %s: %s\n",
                     name, cudaGetErrorString(copy_status));
        std::exit(EXIT_FAILURE);
    }
    write_host_tensor(role, name, dtype, shape, host_data, bytes);
}
#endif

}  // namespace aisp_capture
