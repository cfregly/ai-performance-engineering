"""Real CLI regressions for registered tool workload entrypoints."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

CODE_ROOT = Path(__file__).resolve().parents[1]


def _run_cuda_hidden_tool(tool_name: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": "",
            "PATH": f"{Path(sys.executable).parent}{os.pathsep}{env.get('PATH', '')}",
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": str(CODE_ROOT),
        }
    )
    return subprocess.run(
        [sys.executable, "-m", "cli.aisp", "tools", tool_name],
        cwd=CODE_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize(
    ("tool_name", "expected_diagnostic"),
    [
        ("dtensor-mesh", "CUDA required for ch13 DTensor mesh tool"),
        ("kv-cache-math", "SKIPPED: CUDA required for ch15 KV-cache math tool"),
        ("nvfp4-trtllm", "CUDA required for ch18 NVFP4/TRT-LLM tool"),
    ],
)
def test_registered_tool_reaches_explicit_cuda_gate(
    tool_name: str,
    expected_diagnostic: str,
) -> None:
    """A CUDA-hidden real CLI launch must execute the workload entrypoint."""
    completed = _run_cuda_hidden_tool(tool_name)

    combined_output = completed.stdout + completed.stderr
    assert completed.returncode != 0, combined_output
    assert expected_diagnostic in combined_output


@pytest.mark.parametrize(
    ("tool_name", "expected_diagnostic", "workload_marker"),
    [
        (
            "fp8-calibration-free",
            "SKIPPED: CUDA required for ch19 calibration-free FP8 tool",
            "ch19_fp8_calibration_free_tool:",
        ),
        (
            "fp8-perchannel-bench",
            "SKIPPED: CUDA required for ch13 FP8 per-channel tool",
            "ch13_fp8_perchannel_tool:",
        ),
        (
            "kernel-verification",
            "SKIPPED: CUDA required for ch20 kernel verification tool",
            "ch20_kernel_verification_tool:",
        ),
        (
            "proofwright-verify",
            "SKIPPED: CUDA required for ch20 ProofWright verification tool",
            "ch20_proofwright_verify_tool:",
        ),
    ],
)
def test_registered_tool_reports_cuda_capability_skip_without_work(
    tool_name: str,
    expected_diagnostic: str,
    workload_marker: str,
) -> None:
    """A missing CUDA capability is a structured skip with no workload result."""
    completed = _run_cuda_hidden_tool(tool_name)

    combined_output = completed.stdout + completed.stderr
    assert completed.returncode == 3, combined_output
    assert combined_output.count(expected_diagnostic) == 1
    assert "Traceback" not in combined_output
    assert workload_marker not in combined_output
    assert "ms/iter" not in combined_output
    assert "WARNING: ad-hoc benchmark_main run detected" not in combined_output
    assert "Memory and thread safety analysis is simulated" not in combined_output
    assert "Using custom FP8 implementation" not in combined_output
    assert "using fallback" not in combined_output.lower()
