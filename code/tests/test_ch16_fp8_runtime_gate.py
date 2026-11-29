"""Check FP8 admission against the scales used in the standalone comparison."""

from __future__ import annotations

import sys

import pytest
import torch

from ch16 import test_fp8_quantization_real as demo


def _install_sm12_probe_environment(monkeypatch) -> list[bool]:
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (12, 1))
    allocations = (torch.ones, torch.zeros)
    for allocate in allocations:
        def allocate_cpu(*args, device, allocate=allocate, **kwargs):
            assert device == "cuda"
            return allocate(*args, **kwargs)

        monkeypatch.setattr(torch, allocate.__name__, allocate_cpu)
    synchronized = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: synchronized.append(True))
    return synchronized


@pytest.mark.parametrize(
    "error",
    [
        None,
        "Rowwise scaling is not currently supported on your device",
        "CUBLAS_STATUS_NOT_SUPPORTED when calling cublasLtMatmulAlgoGetHeuristic",
        "unexpected CUDA launch failure",
    ],
)
def test_sm12_fp8_probe_distinguishes_missing_kernel_from_launch_failure(monkeypatch, error):
    synchronized = _install_sm12_probe_environment(monkeypatch)
    observed_bias_modes = []

    def scaled_mm(left, right, scale_left, scale_right, *, bias, out_dtype, use_fast_accum):
        assert left.dtype == right.dtype == torch.float8_e4m3fn
        assert left.stride(1) == right.stride(0) == 1
        assert scale_left.shape == (128, 1)
        assert scale_right.shape == (1, 128)
        assert scale_left.dtype == scale_right.dtype == torch.float32
        assert bias is None or bias.dtype == torch.bfloat16
        assert out_dtype == torch.bfloat16
        assert not use_fast_accum
        observed_bias_modes.append(bias is not None)
        if error:
            raise RuntimeError(error)

    monkeypatch.setattr(torch, "_scaled_mm", scaled_mm)
    if error == "unexpected CUDA launch failure":
        with pytest.raises(RuntimeError, match="unexpected CUDA launch failure"):
            demo.check_fp8_support()
    else:
        assert demo.check_fp8_support() is (error is None)
    assert synchronized == ([True] if error is None else [])
    assert observed_bias_modes == ([True, False] if error is None else [True])


def test_sm12_fp8_probe_rejects_a_missing_no_bias_kernel(monkeypatch) -> None:
    synchronized = _install_sm12_probe_environment(monkeypatch)
    observed_bias_modes = []

    def scaled_mm(left, right, scale_left, scale_right, *, bias, out_dtype, use_fast_accum):
        observed_bias_modes.append(bias is not None)
        if bias is None:
            raise RuntimeError("Rowwise scaling is not currently supported on your device")

    monkeypatch.setattr(torch, "_scaled_mm", scaled_mm)

    assert demo.check_fp8_support() is False
    assert observed_bias_modes == [True, False]
    assert synchronized == []


def test_fp8_cli_returns_structured_capability_skip(monkeypatch, capsys) -> None:
    monkeypatch.setattr(sys, "argv", ["test_fp8_quantization_real"])
    monkeypatch.setattr(demo, "check_fp8_support", lambda: False)

    assert demo.main() == 3
    assert capsys.readouterr().out == f"SKIPPED: {demo._REQUIRED_FP8}\n"
