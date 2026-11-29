#pragma once

#include <cublasLt.h>
#include <cstdio>

namespace aisp {

constexpr bool datacenter_blackwell_requires_cublaslt_algorithm(int compute_major) {
    return compute_major == 10;
}

inline int check_rank_zero_heuristic(
    cublasStatus_t status, int count, const cublasLtMatmulHeuristicResult_t& result,
    const char* name, bool algorithm_required
) {
    const char* unavailable_prefix = algorithm_required ? "" : "SKIPPED: ";
    const int unavailable_status = algorithm_required ? 1 : 3;
    if (status == CUBLAS_STATUS_NOT_SUPPORTED ||
        (status == CUBLAS_STATUS_SUCCESS && count == 0)) {
        std::fprintf(stderr, "%sNo cuBLASLt %s algorithm for this device and layout\n", unavailable_prefix, name);
        return unavailable_status;
    }
    if (status != CUBLAS_STATUS_SUCCESS || count != 1) {
        std::fprintf(stderr, "cuBLASLt %s heuristic query failed (status=%d, count=%d)\n", name, int(status), count);
        return 1;
    }
    if (result.state == CUBLAS_STATUS_NOT_SUPPORTED) {
        std::fprintf(stderr, "%scuBLASLt %s rank-zero algorithm is unsupported for this layout\n",
                     unavailable_prefix, name);
        return unavailable_status;
    }
    if (result.state != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "cuBLASLt %s rank-zero algorithm failed validation (status=%d)\n", name, int(result.state));
        return 1;
    }
    return 0;
}

}  // namespace aisp
