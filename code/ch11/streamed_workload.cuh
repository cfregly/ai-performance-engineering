#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>

#include "../core/common/headers/cuda_capture.cuh"
#include "../core/common/headers/cuda_helpers.cuh"
#include "../core/common/headers/cuda_verify.cuh"

namespace ch11 {

class PinnedBatches {
public:
    explicit PinnedBatches(size_t elements)
        : elements_(elements), bytes_(elements * sizeof(float)) {
        CUDA_CHECK(cudaMallocHost(&a, bytes_));
        CUDA_CHECK(cudaMallocHost(&b, bytes_));
        CUDA_CHECK(cudaMallocHost(&c, bytes_));
        for (size_t index = 0; index < elements_; ++index) {
            const size_t tile = index / 1024;
            a[index] = (static_cast<int>((index * 37 + tile * 17) % 63) - 31) * (1.0f / 32.0f);
            b[index] = (static_cast<int>((index * 23 + tile * 29) % 61) - 30) * (1.0f / 32.0f);
        }
    }

    PinnedBatches(const PinnedBatches&) = delete;
    PinnedBatches& operator=(const PinnedBatches&) = delete;

    ~PinnedBatches() {
        CUDA_CHECK(cudaFreeHost(a));
        CUDA_CHECK(cudaFreeHost(b));
        CUDA_CHECK(cudaFreeHost(c));
    }

    // Capture reads this pinned host buffer. Poison it after warmup so an old
    // device-to-host result cannot satisfy measured-output verification.
    void poison_output() {
        std::fill_n(c, elements_, std::numeric_limits<float>::quiet_NaN());
    }

    void capture(const std::string& shape) const {
        // Reject missing or partial measured delivery before publishing files.
        for (size_t index = 0; index < elements_; ++index) {
            if (!std::isfinite(c[index])) {
                std::fprintf(
                    stderr,
                    "Measured output delivery incomplete at element %zu\n",
                    index);
                std::exit(EXIT_FAILURE);
            }
        }
        aisp_capture::write_host_tensor("input", "A", "float32", shape.c_str(), a, bytes_);
        aisp_capture::write_host_tensor("input", "B", "float32", shape.c_str(), b, bytes_);
        aisp_capture::write_host_tensor("output", "C", "float32", shape.c_str(), c, bytes_);
#ifdef VERIFY
        float checksum = 0.0f;
        VERIFY_CHECKSUM(c, elements_, &checksum);
        VERIFY_PRINT_CHECKSUM(checksum);
#endif
    }

    float* a = nullptr;
    float* b = nullptr;
    float* c = nullptr;

private:
    size_t elements_;
    size_t bytes_;
};

}  // namespace ch11
