#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

constexpr int kThreadsPerBlock = 256;
constexpr int kElementsPerThread = 8;
constexpr int kElementsPerBlock = kThreadsPerBlock * kElementsPerThread;
constexpr int kClusterBlocks = 2;  // Producer (sum) + consumer (sum-of-squares)
constexpr int kChunkElements = kElementsPerBlock;  // Both roles read the same chunk
constexpr int kTotalElements = 1 << 24;  // ~16 million elements (~64 MB)
constexpr int kIterations = 200;

inline void initialize_input(std::vector<float>& buffer) {
    for (std::size_t i = 0; i < buffer.size(); ++i) {
        // Centered dyadic fractions keep both the sum and sum of squares exact
        // in float32 for every 2,048-element chunk, independent of atomic order.
        const int centered = static_cast<int>(i % 17) - 8;
        buffer[i] = static_cast<float>(centered) * 0.0625f;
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
