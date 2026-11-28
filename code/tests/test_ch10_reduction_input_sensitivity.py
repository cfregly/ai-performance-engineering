"""Sensitivity checks for native atomic and DSMEM reduction captures."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest


CODE_ROOT = Path(__file__).resolve().parents[1]
REDUCTION_SOURCES = (
    "baseline_atomic_reduction.cu",
    "optimized_atomic_reduction.cu",
    "baseline_dsmem_reduction.cu",
    "optimized_dsmem_reduction.cu",
    "optimized_dsmem_reduction_v3.cu",
    "optimized_dsmem_reduction_cluster_atomic.cu",
    "optimized_dsmem_reduction_warp_specialized.cu",
)


@pytest.mark.parametrize("filename", REDUCTION_SOURCES)
def test_reduction_capture_uses_shared_position_dependent_input(filename: str) -> None:
    source = (CODE_ROOT / "ch10" / filename).read_text(encoding="utf-8")

    assert '#include "cluster_group_common.cuh"' in source
    assert "initialize_input(h_input);" in source
    assert "reduction_group_has_exact_fp32_accumulators(elements_per_" in source
    assert "std::accumulate(h_output.begin(), h_output.end(), 0.0)" in source
    assert '"output", "group_sums"' in source or '"output", "cluster_sums"' in source


def test_native_input_rejects_omissions_at_real_reduction_sizes(tmp_path: Path) -> None:
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("A host C++ compiler is required")
    source = tmp_path / "reduction_reference.cpp"
    source.write_text(
        """
#include "ch10/cluster_group_common.cuh"

#include <cassert>
#include <numeric>

static void verify_outputs(const std::vector<float>& input, int group_size) {
    constexpr auto denominator = kReductionInputDenominator;
    std::vector<float> sums, squares;
    compute_reference(input, sums, squares, group_size);

    std::uint64_t total = 0;
    for (std::size_t group = 0; group < sums.size(); ++group) {
        std::uint64_t sum = 0;
        std::uint64_t square_sum = 0;
        float reverse_sum = 0.0f;
        float reverse_square_sum = 0.0f;
        const std::size_t first = group * group_size;
        for (std::size_t i = first + group_size; i > first; --i) {
            const float value = input[i - 1];
            const float scaled = value * denominator;
            const auto numerator = static_cast<std::uint32_t>(scaled);
            assert(scaled == numerator && numerator >= 1 && numerator <= 16);
            sum += numerator;
            square_sum += numerator * numerator;
            reverse_sum += value;
            reverse_square_sum += value * value;
        }
        assert(sums[group] == static_cast<double>(sum) / denominator);
        assert(squares[group] == static_cast<double>(square_sum) / (denominator * denominator));
        assert(sums[group] == reverse_sum);
        assert(squares[group] == reverse_square_sum);
        total += sum;
    }
    assert(std::accumulate(sums.begin(), sums.end(), 0.0) == static_cast<double>(total) / denominator);
    assert(!std::equal(sums.begin(), sums.end(), sums.rbegin()));

    const auto check_omission = [&](std::size_t start, std::size_t count) {
        const std::size_t end = start + count;
        for (std::size_t group = start / group_size; group <= (end - 1) / group_size; ++group) {
            float sum = 0.0f;
            float square_sum = 0.0f;
            const std::size_t first = group * group_size;
            for (std::size_t i = first; i < first + group_size; ++i) {
                if (i < start || i >= end) {
                    sum += input[i];
                    square_sum += input[i] * input[i];
                }
            }
            assert(sum < sums[group]);
            assert(square_sum < squares[group]);
        }
    };
    check_omission(13, 17);
    check_omission(group_size + 113, 34);
    check_omission(input.size() - group_size - 7, 17);
}

int main() {
    constexpr int reduction_group_size = 4096 * 4;
    std::vector<float> input(64 * 1024 * 1024);
    initialize_input(input);
    verify_outputs(input, reduction_group_size);
    input.resize(16 * 1024 * 1024);
    verify_outputs(input, reduction_group_size);
    verify_outputs(input, kChunkElements);
}
""",
        encoding="utf-8",
    )
    binary = tmp_path / "reduction_reference"
    subprocess.run(
        [compiler, "-std=c++17", "-O2", "-I", str(CODE_ROOT), str(source), "-o", str(binary)],
        check=True,
    )
    subprocess.run([str(binary)], check=True)
