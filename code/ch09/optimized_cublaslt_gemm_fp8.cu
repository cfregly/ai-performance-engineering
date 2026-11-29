// optimized_cublaslt_gemm_fp8.cu -- FP8 GEMM using cuBLASLt tensor cores
//
// This optimized version uses cuBLASLt with FP8 (E4M3) data types and
// tensor core acceleration for maximum throughput on Blackwell/Hopper.
//
// BOOK REFERENCE (Ch9): FP8 tensor cores provide ~2x throughput over FP16
// and ~4x over FP32 due to reduced precision and increased tensor core density.
//
// Expected speedup: 1.4-1.6x over naive FP8 implementation.

#include <cuda_runtime.h>
#include <cublasLt.h>
#include "../core/common/headers/cublaslt_heuristic.cuh"
#include <cuda_fp8.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include "../core/common/headers/cuda_capture.cuh"
#include "../core/common/headers/cuda_verify.cuh"
#include "../core/common/nvtx_utils.cuh"

#define CUDA_CHECK(call)                                                         \
  do {                                                                           \
    cudaError_t status = (call);                                                 \
    if (status != cudaSuccess) {                                                 \
      std::cerr << "CUDA error " << __FILE__ << ":" << __LINE__ << " "           \
                << cudaGetErrorString(status) << std::endl;                      \
      std::exit(EXIT_FAILURE);                                                   \
    }                                                                            \
  } while (0)

#define CUBLASLT_CHECK(call)                                                     \
  do {                                                                           \
    cublasStatus_t status = (call);                                              \
    if (status != CUBLAS_STATUS_SUCCESS) {                                       \
      std::cerr << "cuBLASLt error " << __FILE__ << ":" << __LINE__ << " "        \
                << status << std::endl;                                          \
      std::exit(EXIT_FAILURE);                                                   \
    }                                                                            \
  } while (0)

int main() {
    NVTX_RANGE("main");
    int compute_major = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&compute_major, cudaDevAttrComputeCapabilityMajor, 0));
    // Matrix dimensions - same as baseline for fair comparison
    constexpr int M = 4096;
    constexpr int N = 4096;
    constexpr int K = 4096;
    constexpr int kIterations = 10;
    constexpr int kBatchCount = 8;

    const size_t elements_A = static_cast<size_t>(M) * K;
    const size_t elements_B = static_cast<size_t>(K) * N;
    const size_t elements_C = static_cast<size_t>(M) * N;
    const size_t size_A_fp8 = elements_A * sizeof(__nv_fp8_e4m3) * kBatchCount;
    const size_t size_B_fp8 = elements_B * sizeof(__nv_fp8_e4m3) * kBatchCount;
    const size_t size_C_fp16 = elements_C * sizeof(__half) * kBatchCount;  // Output in FP16

    // Host allocation with pinned memory
    __nv_fp8_e4m3* h_A = nullptr;
    __nv_fp8_e4m3* h_B = nullptr;
    __half* h_C = nullptr;
    CUDA_CHECK(cudaMallocHost(&h_A, size_A_fp8));
    CUDA_CHECK(cudaMallocHost(&h_B, size_B_fp8));
    CUDA_CHECK(cudaMallocHost(&h_C, size_C_fp16));

    // Initialize with random FP8 values
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dis(-0.5f, 0.5f);
    for (size_t i = 0; i < elements_A * kBatchCount; ++i) {
        NVTX_RANGE("setup");
        h_A[i] = __nv_fp8_e4m3(dis(gen));
    }
    for (size_t i = 0; i < elements_B * kBatchCount; ++i) {
        NVTX_RANGE("setup");
        h_B[i] = __nv_fp8_e4m3(dis(gen));
    }
    for (size_t i = 0; i < elements_C * kBatchCount; ++i) {
        NVTX_RANGE("setup");
        h_C[i] = __half(0.0f);
    }

    // Device allocation
    __nv_fp8_e4m3 *d_A = nullptr, *d_B = nullptr;
    __half *d_C = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, size_A_fp8));
    CUDA_CHECK(cudaMalloc(&d_B, size_B_fp8));
    CUDA_CHECK(cudaMalloc(&d_C, size_C_fp16));

    // Pre-load all data before timing
    CUDA_CHECK(cudaMemcpy(d_A, h_A, size_A_fp8, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, size_B_fp8, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_C, h_C, size_C_fp16, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());

    // Initialize cuBLASLt
    cublasLtHandle_t ltHandle;
    CUBLASLT_CHECK(cublasLtCreate(&ltHandle));

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    // Create operation descriptor for FP8 GEMM
    cublasLtMatmulDesc_t matmulDesc;
    CUBLASLT_CHECK(cublasLtMatmulDescCreate(&matmulDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F));

    // Set transpose options (A and B are not transposed)
    cublasOperation_t transa = CUBLAS_OP_N;
    cublasOperation_t transb = CUBLAS_OP_N;
    CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa)));
    CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(transb)));

    // Create matrix layout descriptors
    // Note: cuBLASLt uses CUDA_R_8F_E4M3 for FP8 E4M3 format
    cublasLtMatrixLayout_t layoutA, layoutB, layoutC;
    CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&layoutA, CUDA_R_8F_E4M3, K, M, K));  // A^T dimensions for col-major
    CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&layoutB, CUDA_R_8F_E4M3, N, K, N));  // B dimensions
    CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&layoutC, CUDA_R_16F, N, M, N));       // Output in FP16
    // Batch all kBatchCount matrices into ONE matmul. A single 4096^3 GEMM underfills the GPU
    // (few output tiles -> poor wave occupancy); batching fills it (same lever as the FP4 lab).
    const int batchCount = kBatchCount;
    const long long strideA = (long long)K * M;   // elements per A matrix (FP8)
    const long long strideB = (long long)N * K;   // elements per B matrix (FP8)
    const long long strideC = (long long)N * M;   // elements per C matrix (FP16)
    CUBLASLT_CHECK(cublasLtMatrixLayoutSetAttribute(layoutA, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batchCount, sizeof(batchCount)));
    CUBLASLT_CHECK(cublasLtMatrixLayoutSetAttribute(layoutB, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batchCount, sizeof(batchCount)));
    CUBLASLT_CHECK(cublasLtMatrixLayoutSetAttribute(layoutC, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batchCount, sizeof(batchCount)));
    CUBLASLT_CHECK(cublasLtMatrixLayoutSetAttribute(layoutA, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strideA, sizeof(strideA)));
    CUBLASLT_CHECK(cublasLtMatrixLayoutSetAttribute(layoutB, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strideB, sizeof(strideB)));
    CUBLASLT_CHECK(cublasLtMatrixLayoutSetAttribute(layoutC, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strideC, sizeof(strideC)));

    // Scaling factors for FP8
    float alpha = 1.0f;
    float beta = 0.0f;

    // Allocate workspace for cuBLASLt
    size_t workspaceSize = 1024 * 1024 * 4;  // 4MB workspace
    void* d_workspace = nullptr;
    CUDA_CHECK(cudaMalloc(&d_workspace, workspaceSize));

    // Create preference for algorithm selection
    cublasLtMatmulPreference_t preference;
    CUBLASLT_CHECK(cublasLtMatmulPreferenceCreate(&preference));
    CUBLASLT_CHECK(cublasLtMatmulPreferenceSetAttribute(preference,
                                                         CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                         &workspaceSize,
                                                         sizeof(workspaceSize)));

    // Query exactly the top-ranked heuristic so every measured process follows the same
    // selection policy without setup-time timing noise.
    constexpr int kRequestedAlgos = 1;
    cublasLtMatmulHeuristicResult_t heuristicResults[kRequestedAlgos] = {};
    int returnedResults = 0;
    const auto heuristicStatus = cublasLtMatmulAlgoGetHeuristic(ltHandle, matmulDesc, layoutA, layoutB, layoutC, layoutC,
                                                   preference, kRequestedAlgos, heuristicResults, &returnedResults);
    if (const int result = aisp::check_rank_zero_heuristic(heuristicStatus, returnedResults, heuristicResults[0],
                                                         "FP8 batched GEMM",
                                                         aisp::datacenter_blackwell_requires_cublaslt_algorithm(compute_major)); result != 0) {
        return result;
    }


    // One batched matmul over all kBatchCount matrices (col-major: operand A = d_B, operand B = d_A;
    // cuBLASLt strides both operands and C per batch). Fills the GPU vs the old per-batch loop.
    auto run_with = [&](const cublasLtMatmulAlgo_t* algo) {
        CUBLASLT_CHECK(cublasLtMatmul(ltHandle, matmulDesc,
                                       &alpha, d_B, layoutB, d_A, layoutA,
                                       &beta, d_C, layoutC, d_C, layoutC,
                                       algo, d_workspace, workspaceSize, stream));
    };

    // The exact rank-0 implementation may still change with the cuBLASLt version or device.
    const cublasLtMatmulAlgo_t* selectedAlgo = &heuristicResults[0].algo;
    std::cout << "FP8 GEMM: using heuristic rank #0 from " << returnedResults
              << " candidate(s)" << std::endl;

    // Warmup
    {
        NVTX_RANGE("compute_math:ltmatmul");
        run_with(selectedAlgo);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    if (aisp_capture::enabled()) {
        CUDA_CHECK(cudaMemsetAsync(d_C, 0xff, size_C_fp16, stream));
    }

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // Timed section: Kernel execution only
    CUDA_CHECK(cudaEventRecord(start, stream));
    for (int iter = 0; iter < kIterations; ++iter) {
        NVTX_RANGE("compute_math:ltmatmul");
        run_with(selectedAlgo);
    }
    CUDA_CHECK(cudaEventRecord(stop, stream));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float total_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));
    const float avg_ms = total_ms / static_cast<float>(kIterations * kBatchCount);
    
    // Calculate TFLOPS
    const double flops = 2.0 * M * N * K * kBatchCount * kIterations;
    const double tflops = flops / (total_ms * 1e9);
    
    std::cout << "cuBLASLt FP8 GEMM (tensor cores): " << avg_ms << " ms" << std::endl;
    std::cout << "Throughput: " << tflops << " TFLOPS" << std::endl;

    if (aisp_capture::enabled()) {
        aisp_capture::write_host_tensor("input", "A", "uint8", "8,4096,4096",
                                        h_A, size_A_fp8);
        aisp_capture::write_host_tensor("input", "B", "uint8", "8,4096,4096",
                                        h_B, size_B_fp8);
        aisp_capture::copy_device_tensor_to_host_and_write(
            "output", "C", "float16", "8,4096,4096",
            h_C, d_C, size_C_fp16);
    }

#ifdef VERIFY
    CUDA_CHECK(cudaMemcpy(h_C, d_C, size_C_fp16, cudaMemcpyDeviceToHost));
    const size_t elements = elements_C * kBatchCount;
    double checksum = 0.0;
    for (size_t i = 0; i < elements; ++i) {
        checksum += std::abs(static_cast<float>(h_C[i]));
    }
    VERIFY_PRINT_CHECKSUM(static_cast<float>(checksum));
#endif

    // Cleanup
    CUBLASLT_CHECK(cublasLtMatmulPreferenceDestroy(preference));
    CUBLASLT_CHECK(cublasLtMatmulDescDestroy(matmulDesc));
    CUBLASLT_CHECK(cublasLtMatrixLayoutDestroy(layoutA));
    CUBLASLT_CHECK(cublasLtMatrixLayoutDestroy(layoutB));
    CUBLASLT_CHECK(cublasLtMatrixLayoutDestroy(layoutC));
    CUBLASLT_CHECK(cublasLtDestroy(ltHandle));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(d_workspace));
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    CUDA_CHECK(cudaFreeHost(h_A));
    CUDA_CHECK(cudaFreeHost(h_B));
    CUDA_CHECK(cudaFreeHost(h_C));

    return 0;
}










