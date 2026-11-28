#pragma once

#include <cstddef>
#include <random>

#include "../core/common/headers/cuda_capture.cuh"

namespace fp32_gemm_workload {

inline void initialize_inputs(float* a, size_t a_elements, float* b, size_t b_elements) {
    std::mt19937 generator(42);
    std::uniform_int_distribution<int> sample(-31, 31);
    // TF32 represents every input exactly. The FP32 accumulator can represent
    // the sum of up to 1024 of their products in any reduction order.
    for (size_t index = 0; index < a_elements; ++index) {
        a[index] = sample(generator) * (1.0f / 32.0f);
    }
    for (size_t index = 0; index < b_elements; ++index) {
        b[index] = sample(generator) * (1.0f / 32.0f);
    }
}

inline void capture(const float* a, const float* b, const float* c,
                    int m, int n, int k, int batch_count = 1) {
    if (!aisp_capture::enabled()) {
        return;
    }
    const auto batch_shape = batch_count > 1 ? std::to_string(batch_count) + "," : "";
    const auto a_shape = batch_shape + aisp_capture::shape_2d(m, k);
    const auto b_shape = batch_shape + aisp_capture::shape_2d(k, n);
    const auto c_shape = batch_shape + aisp_capture::shape_2d(m, n);
    aisp_capture::write_host_tensor("input", "A", "float32", a_shape.c_str(), a,
                                    static_cast<size_t>(batch_count) * m * k * sizeof(float));
    aisp_capture::write_host_tensor("input", "B", "float32", b_shape.c_str(), b,
                                    static_cast<size_t>(batch_count) * k * n * sizeof(float));
    aisp_capture::write_host_tensor("output", "C", "float32", c_shape.c_str(), c,
                                    static_cast<size_t>(batch_count) * m * n * sizeof(float));
}

}  // namespace fp32_gemm_workload
