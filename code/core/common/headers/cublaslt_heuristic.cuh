#pragma once

#include <cublasLt.h>
#include <cstdio>

namespace aisp {

inline int check_rank_zero_heuristic(
    cublasStatus_t status, int count, const cublasLtMatmulHeuristicResult_t& result, const char* name
) {
    if (status == CUBLAS_STATUS_NOT_SUPPORTED ||
        (status == CUBLAS_STATUS_SUCCESS && count == 0)) {
        std::fprintf(stderr, "SKIPPED: No cuBLASLt %s algorithm for this device and layout\n", name);
        return 3;
    }
    if (status != CUBLAS_STATUS_SUCCESS || count != 1) {
        std::fprintf(stderr, "cuBLASLt %s heuristic query failed (status=%d, count=%d)\n", name, int(status), count);
        return 1;
    }
    if (result.state == CUBLAS_STATUS_NOT_SUPPORTED) {
        std::fprintf(stderr, "SKIPPED: cuBLASLt %s rank-zero algorithm is unsupported for this layout\n", name);
        return 3;
    }
    if (result.state != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "cuBLASLt %s rank-zero algorithm failed validation (status=%d)\n", name, int(result.state));
        return 1;
    }
    return 0;
}

}  // namespace aisp
