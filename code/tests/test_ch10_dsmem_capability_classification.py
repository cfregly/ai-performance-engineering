from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

CH10_ROOT = Path(__file__).resolve().parents[1] / "ch10"


@pytest.mark.parametrize(
    "source_name",
    (
        "optimized_dsmem_reduction.cu",
        "optimized_dsmem_reduction_cluster_atomic.cu",
        "optimized_dsmem_reduction_v3.cu",
        "optimized_dsmem_reduction_warp_specialized.cu",
    ),
)
def test_registered_dsmem_variants_use_the_shared_capability_gate(
    source_name: str,
) -> None:
    source = (CH10_ROOT / source_name).read_text(encoding="utf-8")

    assert 'require_cluster_launch_support(prop, 0, "DSMEM")' in source
    assert "cudaDeviceGetAttribute" not in source


def test_shared_cluster_gate_distinguishes_absence_from_query_failure(
    tmp_path: Path,
) -> None:
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler required for the cluster capability control")

    (tmp_path / "cuda_runtime.h").write_text(
        """
        #pragma once
        using cudaError_t = int;
        constexpr cudaError_t cudaSuccess = 0;
        constexpr int cudaDevAttrClusterLaunch = 120;
        struct cudaDeviceProp {
            char name[256];
            int major;
            int minor;
        };
        extern int fake_query_error;
        extern int fake_cluster_supported;
        inline cudaError_t cudaDeviceGetAttribute(int* value, int, int) {
            *value = fake_cluster_supported;
            return fake_query_error;
        }
        inline const char* cudaGetErrorString(cudaError_t error) {
            return error == 7 ? "fake query error" : "success";
        }
        """,
        encoding="utf-8",
    )
    probe = tmp_path / "cluster_gate_probe.cpp"
    probe.write_text(
        """
        #include "cluster_group_common.cuh"
        #include <cstdlib>
        #include <cstring>

        int fake_query_error = 0;
        int fake_cluster_supported = 0;

        int main(int argc, char** argv) {
            if (argc != 4) {
                return 99;
            }
            cudaDeviceProp prop{};
            std::strcpy(prop.name, "CPU fake GPU");
            prop.major = std::atoi(argv[1]);
            prop.minor = 0;
            fake_query_error = std::atoi(argv[2]);
            fake_cluster_supported = std::atoi(argv[3]);
            return require_cluster_launch_support(prop, 0, "DSMEM");
        }
        """,
        encoding="utf-8",
    )
    executable = tmp_path / "cluster_gate_probe"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-I",
            str(tmp_path),
            "-I",
            str(CH10_ROOT),
            str(probe),
            "-o",
            str(executable),
        ],
        check=True,
    )

    architecture_missing = subprocess.run(
        [str(executable), "8", "0", "1"],
        capture_output=True,
        text=True,
    )
    assert architecture_missing.returncode == 3
    assert "SKIPPED: DSMEM requires SM 9.0+" in architecture_missing.stderr
    assert "ERROR:" not in architecture_missing.stderr

    query_failure = subprocess.run(
        [str(executable), "10", "7", "1"],
        capture_output=True,
        text=True,
    )
    assert query_failure.returncode == 1
    assert "ERROR: Cannot query thread block cluster capability" in query_failure.stderr
    assert "fake query error" in query_failure.stderr
    assert "SKIPPED:" not in query_failure.stderr

    capability_missing = subprocess.run(
        [str(executable), "10", "0", "0"],
        capture_output=True,
        text=True,
    )
    assert capability_missing.returncode == 3
    assert "SKIPPED: Thread block clusters unsupported" in capability_missing.stderr
    assert "ERROR:" not in capability_missing.stderr

    supported = subprocess.run(
        [str(executable), "10", "0", "1"],
        capture_output=True,
        text=True,
    )
    assert supported.returncode == 0
    assert supported.stderr == ""
