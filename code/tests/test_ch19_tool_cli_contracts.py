"""Real CLI contracts for the Chapter 19 dynamic-policy tools."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from ch19.dynamic_precision_switching import (
    PrecisionMode,
    quantize_kv_cache_on_memory_pressure,
)


CODE_ROOT = Path(__file__).resolve().parents[1]


def _run_registered_tool(
    tool: str,
    *tool_args: str,
    disable_cuda: bool = False,
) -> subprocess.CompletedProcess[str]:
    command = [sys.executable, "-m", "cli.aisp", "tools", tool]
    if tool_args:
        command.extend(("--", *tool_args))
    env = os.environ.copy()
    if disable_cuda:
        env["CUDA_VISIBLE_DEVICES"] = ""
    return subprocess.run(
        command,
        cwd=CODE_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize(
    ("tool_args", "expected_bits"),
    [
        ((), 8),
        (("--bits", "4"), 4),
    ],
)
def test_dynamic_quantized_cache_cli_preserves_bit_width(
    tool_args: tuple[str, ...],
    expected_bits: int,
) -> None:
    result = _run_registered_tool(
        "ch19-dynamic-quantized-cache",
        *tool_args,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    match = re.search(
        r"(?:['\"]nbits['\"]\s*:|nbits\s*=)\s*(\d+)",
        result.stdout,
    )
    assert match is not None, result.stdout
    assert int(match.group(1)) == expected_bits
    assert f"[demo] {expected_bits}-bit cache emulation" in result.stdout


def test_dynamic_precision_registered_help_is_real_help() -> None:
    result = _run_registered_tool("ch19-dynamic-precision", "--help")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "usage:" in result.stdout.lower()
    assert "Dynamic precision switching demo" in result.stdout
    assert "requires CUDA" not in result.stdout + result.stderr
    assert "Demo complete" not in result.stdout


@pytest.mark.parametrize(
    "command",
    [
        [sys.executable, "-m", "ch19.dynamic_precision_switching"],
        [sys.executable, "-m", "cli.aisp", "tools", "ch19-dynamic-precision"],
    ],
    ids=("module", "registered-tool"),
)
def test_dynamic_precision_no_cuda_fails_with_explicit_skip(
    command: list[str],
) -> None:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    result = subprocess.run(
        command,
        cwd=CODE_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    combined = result.stdout + result.stderr
    assert result.returncode != 0, combined
    assert "SKIPPED: Dynamic precision switching requires CUDA." in combined
    assert "Demo complete" not in combined


def test_memory_pressure_bf16_target_converts_only_above_threshold() -> None:
    cache = torch.tensor([1.25, -0.5], dtype=torch.float32)

    below_threshold = quantize_kv_cache_on_memory_pressure(
        cache,
        memory_util_percent=50.0,
        threshold=80.0,
        target_precision=PrecisionMode.BF16,
    )
    above_threshold = quantize_kv_cache_on_memory_pressure(
        cache,
        memory_util_percent=90.0,
        threshold=80.0,
        target_precision=PrecisionMode.BF16,
    )

    assert below_threshold is cache
    assert above_threshold.dtype == torch.bfloat16
    assert above_threshold.data_ptr() != cache.data_ptr()
    torch.testing.assert_close(above_threshold.float(), cache)
