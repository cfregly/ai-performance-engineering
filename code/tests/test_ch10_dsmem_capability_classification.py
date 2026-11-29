from __future__ import annotations

from pathlib import Path

CH10_ROOT = Path(__file__).resolve().parents[1] / "ch10"


def test_warp_specialized_dsmem_distinguishes_missing_capability_from_query_error() -> None:
    source = (CH10_ROOT / "optimized_dsmem_reduction_warp_specialized.cu").read_text(
        encoding="utf-8"
    )
    capability_gate = source.split("if (prop.major < 9)", maxsplit=1)[1].split(
        "// Problem size", maxsplit=1
    )[0]
    architecture_missing, capability_gate = capability_gate.split(
        "int cluster_supported = 0", maxsplit=1
    )
    query_failure, unsupported = capability_gate.split("if (!cluster_supported)", maxsplit=1)

    assert "SKIPPED: DSMEM requires SM 9.0+" in architecture_missing
    assert "return 3;" in architecture_missing
    assert "ERROR:" not in architecture_missing

    assert "cudaError_t capability_error" in query_failure
    assert "capability_error != cudaSuccess" in query_failure
    assert "ERROR: Cannot query thread block cluster capability" in query_failure
    assert "return 1;" in query_failure

    assert "SKIPPED: Thread block clusters unsupported" in unsupported
    assert "return 3;" in unsupported
    assert "ERROR:" not in unsupported
