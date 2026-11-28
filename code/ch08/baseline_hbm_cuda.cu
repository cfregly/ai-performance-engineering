// Baseline HBM binary.

#include <cuda_runtime.h>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

#include "hbm_common.cuh"
#include "../core/common/headers/cuda_capture.cuh"
#include "../core/common/headers/cuda_helpers.cuh"
#include "../core/common/headers/cuda_verify.cuh"
#include "../core/common/nvtx_utils.cuh"

using namespace ch08;

int main() {
    NVTX_RANGE("main");
    const int rows = 4096;
    const int cols = 2048;
    const size_t col_bytes = static_cast<size_t>(cols) * rows * sizeof(float);

    std::vector<float> host_matrix(rows * cols);
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& value : host_matrix) {
        NVTX_RANGE("setup");
        value = dist(gen);
    }

    std::vector<float> host_col(cols * rows);
    for (int r = 0; r < rows; ++r) {
        NVTX_RANGE("setup");
        for (int c = 0; c < cols; ++c) {
            NVTX_RANGE("setup");
            host_col[c * rows + r] = host_matrix[r * cols + c];
        }
    }

    float* d_col = nullptr;
    float* d_output = nullptr;
    CUDA_CHECK(cudaMalloc(&d_col, col_bytes));
    CUDA_CHECK(cudaMalloc(&d_output, rows * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_col, host_col.data(), col_bytes, cudaMemcpyHostToDevice));

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    for (int i = 0; i < 5; ++i) {
        NVTX_RANGE("iteration");
        launch_hbm_naive(d_col, d_output, rows, cols, 0);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    const int iterations = 30;
    if (aisp_capture::enabled()) {
        CUDA_CHECK(cudaMemset(d_output, 0xff, rows * sizeof(float)));
    }
    cudaEventRecord(start);
    for (int i = 0; i < iterations; ++i) {
        NVTX_RANGE("iteration");
        launch_hbm_naive(d_col, d_output, rows, cols, 0);
    }
    cudaEventRecord(stop);
    CUDA_CHECK(cudaEventSynchronize(stop));

    float total_ms = 0.0f;
    cudaEventElapsedTime(&total_ms, start, stop);
    const float avg_ms = total_ms / iterations;
    std::cout << "Baseline HBM: " << avg_ms << " ms\n";
    std::printf("TIME_MS: %.9f\n", avg_ms);
    std::printf("AISP_TIMED_REPEATS: %d\n", iterations);
    if (aisp_capture::enabled()) {
        const std::string input_shape = aisp_capture::shape_2d(rows, cols);
        const std::string output_shape = std::to_string(rows);
        std::vector<float> output(rows);
        aisp_capture::write_host_tensor("input", "x", "float32", input_shape.c_str(), host_matrix.data(), col_bytes);
        aisp_capture::copy_device_tensor_to_host_and_write(
            "output", "y", "float32", output_shape.c_str(), output.data(), d_output, rows * sizeof(float));
    }

#ifdef VERIFY
    std::vector<float> host_output(rows, 0.0f);
    cudaMemcpy(host_output.data(), d_output, rows * sizeof(float), cudaMemcpyDeviceToHost);
    double checksum = 0.0;
    for (float v : host_output) {
        checksum += std::abs(v);
    }
    VERIFY_PRINT_CHECKSUM(static_cast<float>(checksum));
#endif

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_col);
    cudaFree(d_output);
    return 0;
}
