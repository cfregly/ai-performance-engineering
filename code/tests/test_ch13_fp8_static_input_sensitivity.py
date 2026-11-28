"""Verification input binding for the static FP8 benchmark pair."""

from contextlib import contextmanager

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as functional

import ch13.baseline_fp8_static as baseline_module
import ch13.optimized_fp8_static as optimized_module


class _SmallLinear(nn.Module):
    """CPU stand-in for testing wrapper ownership without an FP8 kernel."""

    fp8_max = 448.0

    def __init__(self, in_features: int, out_features: int, device: torch.device) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features, device=device))
        self.bias = nn.Parameter(torch.randn(out_features, device=device))

    @contextmanager
    def calibration_mode(self):
        yield

    def freeze_scales(self) -> None:
        return None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return functional.linear(x, self.weight, self.bias)


@pytest.mark.parametrize(
    ("benchmark_module", "benchmark_cls"),
    (
        (baseline_module, baseline_module.BaselineFP8StaticBenchmark),
        (optimized_module, optimized_module.StaticFP8Benchmark),
    ),
)
def test_verification_input_is_live_fp8_wrapper_storage(
    monkeypatch: pytest.MonkeyPatch,
    benchmark_module,
    benchmark_cls,
) -> None:
    monkeypatch.setattr(benchmark_module, "StaticFP8Linear", _SmallLinear)
    benchmark = benchmark_cls()
    benchmark.device = torch.device("cpu")
    benchmark.batch_size = 2
    benchmark.seq_len = 3
    benchmark.dim = 4
    benchmark.setup()
    try:
        benchmark.benchmark_fn()
        benchmark.capture_verification_payload()
        declared_input = benchmark.get_verify_inputs()["input"]
        original_output = benchmark.get_verify_output().clone()

        assert declared_input.dtype == torch.float32
        assert declared_input.data_ptr() == benchmark.x.data_ptr()

        with torch.no_grad():
            declared_input.add_(0.25)
        benchmark.benchmark_fn()
        benchmark.capture_verification_payload()

        assert not torch.allclose(original_output, benchmark.get_verify_output())
    finally:
        benchmark.teardown()
