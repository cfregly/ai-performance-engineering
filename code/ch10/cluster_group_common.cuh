#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

constexpr int kThreadsPerBlock = 256;
constexpr int kElementsPerThread = 8;
constexpr int kElementsPerBlock = kThreadsPerBlock * kElementsPerThread;
constexpr int kClusterBlocks = 2;  // Producer (sum) + consumer (sum-of-squares)
constexpr int kChunkElements = kElementsPerBlock;  // Both roles read the same chunk
constexpr int kTotalElements = 1 << 24;  // ~16 million elements (~64 MB)
constexpr int kIterations = 200;
constexpr std::uint32_t kReductionInputMaxNumerator = 16;
constexpr int kReductionInputDenominator = 32;

constexpr bool reduction_group_has_exact_fp32_accumulators(std::size_t count) {
    static_assert(std::numeric_limits<float>::radix == 2);
    static_assert((kReductionInputDenominator & (kReductionInputDenominator - 1)) == 0);
    // Each partial sum uses integer units of 1/32 or 1/1024. The
    // larger bound comes from the sum of squares.
    constexpr auto exact_integer_limit = std::uint64_t{1} << std::numeric_limits<float>::digits;
    return count <= exact_integer_limit / (kReductionInputMaxNumerator * kReductionInputMaxNumerator);
}

static_assert(reduction_group_has_exact_fp32_accumulators(kChunkElements));

inline void initialize_input(std::vector<float>& buffer) {
    for (std::size_t i = 0; i < buffer.size(); ++i) {
        // Mix the position to vary the input across chunks. Every numerator
        // is positive, so dropping any span changes its group sum.
        std::uint32_t mixed = static_cast<std::uint32_t>(i);
        mixed ^= mixed >> 16;
        mixed *= 0x7feb352dU;
        mixed ^= mixed >> 15;
        mixed *= 0x846ca68bU;
        mixed ^= mixed >> 16;
        const auto numerator = 1 + mixed % kReductionInputMaxNumerator;
        buffer[i] = static_cast<float>(numerator) / kReductionInputDenominator;
    }
}

inline void compute_reference(
    const std::vector<float>& input,
    std::vector<float>& sums,
    std::vector<float>& squares,
    int chunk_elems = kChunkElements) {
    const std::size_t chunks = (input.size() + chunk_elems - 1) / chunk_elems;
    sums.assign(chunks, 0.0f);
    squares.assign(chunks, 0.0f);
    for (std::size_t chunk = 0; chunk < chunks; ++chunk) {
        const std::size_t base = chunk * chunk_elems;
        const std::size_t limit = std::min(base + static_cast<std::size_t>(chunk_elems), input.size());
        float sum = 0.0f;
        float sq_sum = 0.0f;
        for (std::size_t idx = base; idx < limit; ++idx) {
            const float val = input[idx];
            sum += val;
            sq_sum += val * val;
        }
        sums[chunk] = sum;
        squares[chunk] = sq_sum;
    }
}

inline int num_chunks(int chunk_elems = kChunkElements) {
    return (kTotalElements + chunk_elems - 1) / chunk_elems;
}
