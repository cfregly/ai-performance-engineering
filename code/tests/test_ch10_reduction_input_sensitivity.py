"""Sensitivity checks for native atomic and DSMEM reduction captures."""

from __future__ import annotations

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
    assert "h_input(N, 1.0f)" not in source
    assert '"output", "group_sums"' in source or '"output", "cluster_sums"' in source


def _chunk_sum(chunk: int, elements_per_chunk: int = 4096 * 4) -> float:
    pattern = tuple((value - 8) / 16.0 for value in range(17))
    start = (chunk * elements_per_chunk) % len(pattern)
    remainder = elements_per_chunk % len(pattern)
    return sum(pattern[(start + offset) % len(pattern)] for offset in range(remainder))


@pytest.mark.parametrize("chunk_count", (1024, 4096))
def test_position_dependent_sums_reject_reversed_publication(chunk_count: int) -> None:
    expected = tuple(_chunk_sum(chunk) for chunk in range(chunk_count))
    reversed_publication = tuple(reversed(expected))

    assert len(set(expected[:17])) == 17
    assert reversed_publication != expected
    assert any(actual != wanted for actual, wanted in zip(reversed_publication, expected))
    assert all(value * 16.0 == int(value * 16.0) for value in expected)
