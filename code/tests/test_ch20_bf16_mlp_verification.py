"""CPU coverage for the actual Chapter 20 eager MLP comparison."""

from contextlib import nullcontext

import pytest
import torch

from ch20.baseline_bf16_mlp import BaselineBF16MLPBenchmark
from ch20.optimized_bf16_mlp import OptimizedBF16MLPBenchmark
from core.benchmark.quarantine import QuarantineManager
from core.benchmark.verification import hash_verification_inputs
from core.benchmark.verified_comparison import require_matching_python_inputs
from core.benchmark.verify_runner import VerifyConfig, VerifyRunner


def _capture_cpu(benchmark, *, hidden_dim: int, batch_size: int) -> None:
    benchmark.device = torch.device("cpu")
    benchmark.hidden_dim = hidden_dim
    benchmark.batch_size = batch_size
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        benchmark.setup()
    benchmark.prepare_timed_iteration()
    benchmark.benchmark_fn()
    benchmark.capture_verification_payload()


def _runner(tmp_path) -> VerifyRunner:
    return VerifyRunner(
        cache_dir=tmp_path / "golden",
        quarantine_manager=QuarantineManager(cache_dir=tmp_path / "quarantine"),
    )


def test_full_shape_bf16_matches_the_real_fp32_graph(tmp_path) -> None:
    baseline = BaselineBF16MLPBenchmark()
    candidate = OptimizedBF16MLPBenchmark()
    try:
        for arm in (baseline, candidate):
            _capture_cpu(arm, hidden_dim=2048, batch_size=128)
            arm._verification_input_hashes = hash_verification_inputs(arm.get_verify_inputs())
            assert arm.get_config().backend_policy == "fp32_strict"
        assert type(baseline.model) is type(candidate.model)
        inputs = require_matching_python_inputs(baseline, candidate)["input_hashes"]
        assert set(inputs) == {"x"} | {f"parameter.{name}" for name, _ in baseline.model.named_parameters()}
        assert baseline.output.dtype == torch.float32
        assert candidate.output.dtype == torch.bfloat16
        assert not baseline.get_input_signature().precision_flags.bf16
        assert candidate.get_input_signature().precision_flags.bf16
        assert candidate.get_custom_metrics()["ch20.uses_bf16"] == 1.0

        expected = baseline.get_verify_output()
        actual = candidate.get_verify_output()
        assert actual.shape == expected.shape == (128, 2048)
        assert torch.allclose(expected.norm(dim=-1), torch.ones(128), rtol=0.0, atol=1e-5)
        tolerance = baseline.get_output_tolerance()
        assert tolerance == candidate.get_output_tolerance()
        runner = _runner(tmp_path)
        comparison = runner.compare_perf_outputs(expected, actual, tolerance, require_discriminating_tolerance=True)
        assert comparison.passed, comparison
        for invalid in (torch.zeros_like(expected), expected * 0.5):
            assert not runner.compare_perf_outputs(expected, invalid, tolerance, require_discriminating_tolerance=True).passed
    finally:
        baseline.teardown()
        candidate.teardown()


@pytest.mark.parametrize("operand", ["activation", "weight", "bias"])
def test_capture_rejects_changed_preconverted_operands(operand: str) -> None:
    benchmark = OptimizedBF16MLPBenchmark()
    try:
        _capture_cpu(benchmark, hidden_dim=32, batch_size=4)
        with torch.no_grad():
            if operand == "activation":
                benchmark._x_model_dtype[0, 0] += 1
            elif operand == "weight":
                benchmark.model.fc1.weight[0, 0] += 1
            else:
                benchmark.model.fc1.bias[0] += 1
        benchmark.prepare_timed_iteration()
        benchmark.benchmark_fn()
        with pytest.raises(RuntimeError, match="does not match its FP32 source"):
            benchmark.capture_verification_payload()
    finally:
        benchmark.teardown()


def test_verifier_refreshes_the_preconverted_activation_after_jitter(tmp_path) -> None:
    benchmark = OptimizedBF16MLPBenchmark()
    try:
        _capture_cpu(benchmark, hidden_dim=64, batch_size=8)
        passed, reason = _runner(tmp_path)._run_jitter_check(
            benchmark, benchmark.get_input_signature(), VerifyConfig()
        )
        assert passed and reason is None
        assert torch.equal(benchmark._x_model_dtype, benchmark.x.to(torch.bfloat16))
    finally:
        benchmark.teardown()


def test_cuda_without_native_bf16_reports_a_skip(monkeypatch) -> None:
    benchmark = OptimizedBF16MLPBenchmark()
    benchmark.device = torch.device("cuda:1")

    def mock_device(device):
        assert device == benchmark.device
        return nullcontext()

    def unsupported(*, including_emulation: bool) -> bool:
        assert including_emulation is False
        return False

    monkeypatch.setattr(torch.cuda, "device", mock_device)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", unsupported)
    with pytest.raises(RuntimeError, match="^SKIPPED: .*native CUDA BF16 support"):
        benchmark.setup()
