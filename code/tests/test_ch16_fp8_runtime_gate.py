"""Check FP8 admission against the scales used in the standalone comparison."""

from __future__ import annotations

import pytest
import torch

from ch16 import test_fp8_quantization_real as demo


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

    def scaled_mm(left, right, scale_left, scale_right, *, bias, out_dtype, use_fast_accum):
        assert left.dtype == right.dtype == torch.float8_e4m3fn
        assert left.stride(1) == right.stride(0) == 1
        assert scale_left.shape == (128, 1)
        assert scale_right.shape == (1, 128)
        assert scale_left.dtype == scale_right.dtype == torch.float32
        assert bias.dtype == out_dtype == torch.bfloat16
        assert not use_fast_accum
        if error:
            raise RuntimeError(error)

    monkeypatch.setattr(torch, "_scaled_mm", scaled_mm)
    if error == "unexpected CUDA launch failure":
        with pytest.raises(RuntimeError, match="unexpected CUDA launch failure"):
            demo.check_fp8_support()
    else:
        assert demo.check_fp8_support() is (error is None)
    assert synchronized == ([True] if error is None else [])
