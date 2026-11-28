#pragma once

#include "../core/common/headers/cuda_capture.cuh"
#include "../core/common/headers/nvfp4_scale_layout.cuh"

#include <cuda_fp16.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace ch19_fp4 {

inline void capture_operand(const char* operand_name, const char* scales_name,
                            const uint8_t* packed_device, const void* scales_device,
                            int rows, int reduction_dim, bool cublaslt_scale_layout) {
    const int packed_columns = reduction_dim / 2;
    const int scale_columns = reduction_dim / 16;
    const std::string packed_shape = std::to_string(rows) + "," + std::to_string(packed_columns);
    const std::string scale_shape = std::to_string(rows) + "," + std::to_string(scale_columns);
    std::vector<uint8_t> packed(static_cast<size_t>(rows) * packed_columns);
    std::vector<uint8_t> scales(static_cast<size_t>(rows) * scale_columns);
    aisp_capture::copy_device_tensor_to_host_and_write(
        "input", operand_name, "uint8", packed_shape.c_str(),
        packed.data(), packed_device, packed.size());
    if (cublaslt_scale_layout) {
        std::vector<uint8_t> physical_scales(scales.size());
        const auto status = cudaMemcpy(
            physical_scales.data(), scales_device, physical_scales.size(), cudaMemcpyDeviceToHost);
        if (status != cudaSuccess) {
            throw std::runtime_error(cudaGetErrorString(status));
        }
        for (int row = 0; row < rows; ++row) {
            for (int block = 0; block < scale_columns; ++block) {
                scales[static_cast<size_t>(row) * scale_columns + block] =
                    physical_scales[aisp::nvfp4_vec16_scale_offset(row, block, reduction_dim)];
            }
        }
        aisp_capture::write_host_tensor(
            "input", scales_name, "uint8", scale_shape.c_str(), scales.data(), scales.size());
    } else {
        aisp_capture::copy_device_tensor_to_host_and_write(
            "input", scales_name, "uint8", scale_shape.c_str(),
            scales.data(), scales_device, scales.size());
    }
}

inline void capture_workload(int m, int n, int k, const uint8_t* a, const uint8_t* b,
                             const void* scales_a, const void* scales_b,
                             const __half* c, bool cublaslt_scale_layout) {
    if (!aisp_capture::enabled()) {
        return;
    }
    capture_operand("a_packed", "a_block_scales", a, scales_a, m, k, cublaslt_scale_layout);
    capture_operand("b_packed", "b_block_scales", b, scales_b, n, k, cublaslt_scale_layout);
    const std::string shape = std::to_string(n) + "," + std::to_string(m);
    std::vector<__half> output(static_cast<size_t>(n) * m);
    aisp_capture::copy_device_tensor_to_host_and_write(
        "output", "c_column_major", "float16", shape.c_str(),
        output.data(), c, output.size() * sizeof(__half));
}

}  // namespace ch19_fp4
