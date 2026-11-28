"""Contracts for B200-first generic examples and explicit GB10 support."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from labs.fullstack_cluster.run_lab_fullstack_cluster import _format_benchmark_header


CODE_ROOT = Path(__file__).resolve().parents[1]


def _read(relative_path: str) -> str:
    return (CODE_ROOT / relative_path).read_text(encoding="utf-8")


def test_cuda_make_fallback_targets_b200_sm100() -> None:
    env = os.environ.copy()
    env.pop("ARCH", None)
    result = subprocess.run(
        [
            "make",
            "--no-print-directory",
            "-B",
            "-n",
            "AUTO_ARCH_DETECTION=0",
            "all",
        ],
        cwd=CODE_ROOT / "ch01",
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "compute_100a" in result.stdout
    assert "_sm100" in result.stdout
    assert "compute_121" not in result.stdout


@pytest.mark.parametrize(
    ("relative_path", "b200_example", "old_gb10_example"),
    [
        (
            "ch02/baseline_memory_transfer_multigpu.cu",
            "make -C ch02 ARCH=sm_100 baseline_memory_transfer_multigpu_sm100",
            "-arch=sm_121",
        ),
        (
            "ch02/optimized_memory_transfer_multigpu.cu",
            "make -C ch02 ARCH=sm_100 optimized_memory_transfer_multigpu_sm100",
            "-arch=sm_121",
        ),
        (
            "ch02/memory_transfer_pcie_demo.cu",
            "make -C ch02 ARCH=sm_100 memory_transfer_pcie_demo_sm100",
            "-arch=sm_121",
        ),
        (
            "ch04/nvshmem_ibgda_microbench.cu",
            "make -C ch04 ARCH=sm_100 nvshmem_ibgda_microbench_sm100",
            "nvshmem_ibgda_microbench ARCH=sm_121",
        ),
    ],
)
def test_generic_native_compile_examples_target_b200(
    relative_path: str,
    b200_example: str,
    old_gb10_example: str,
) -> None:
    source = _read(relative_path)
    assert b200_example in source
    assert old_gb10_example not in source


def test_gb10_coherent_memory_demo_keeps_its_sm121_gate() -> None:
    source = _read("ch02/memory_transfer_zero_copy_demo.cu")
    assert "-arch=sm_121" in source
    assert "bool is_gb10 = (prop.major == 12 && prop.minor == 1);" in source
    assert '"Grace-Blackwell GB10 (SM 12.1); observed SM %d.%d.\\n"' in source


@pytest.mark.parametrize(
    "device_name",
    ["NVIDIA B200", "NVIDIA GB10", "Vendor passthrough test device"],
)
def test_fullstack_heading_preserves_observed_device_name(device_name: str) -> None:
    heading = _format_benchmark_header(device_name, 2048, 3, 1)
    assert heading == f"{device_name} benchmark @ 2048x2048 matmul (it=3, baseline_it=1)"
