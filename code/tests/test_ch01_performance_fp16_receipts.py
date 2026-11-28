"""CPU verification of the Chapter 1 precision-only training pair."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from ch01.baseline_performance_fp16 import BaselinePerformanceFP16Benchmark
from ch01.optimized_performance_fp16 import OptimizedPerformanceFP16Benchmark
from ch01.performance_fp16_common import CUDA_FP16_ACCURACY_HOLD, CUDA_FP16_REQUIRED
from core.benchmark.verification import hash_verification_inputs
from core.benchmark.verify_runner import VerifyConfig, VerifyRunner


CODE_ROOT = Path(__file__).resolve().parents[1]


class _AllowCPUTrainingControl:
    """Let the test verifier exercise FP32 training for both arms."""

    @property
    def comparison_unavailable_reason(self) -> None:
        assert self.device.type == "cpu"
        return None


class _FP32CPUControlBaseline(_AllowCPUTrainingControl, BaselinePerformanceFP16Benchmark):
    pass


class _FP32CPUControlCandidate(_AllowCPUTrainingControl, OptimizedPerformanceFP16Benchmark):
    def _training_dtype(self) -> torch.dtype:
        return torch.float32


def _small_cpu_benchmark(benchmark_class):
    benchmark = benchmark_class()
    benchmark.device = torch.device("cpu")
    benchmark.batch_size = 2
    benchmark.num_microbatches = 5
    benchmark.fusion = 2
    benchmark.hidden_dim = 16
    benchmark.register_workload_metadata(samples_per_iteration=10.0)
    return benchmark


def _run_and_capture(benchmark) -> None:
    benchmark.prepare_timed_iteration()
    benchmark.benchmark_fn()
    benchmark.capture_verification_payload()


def test_cpu_training_control_checks_full_inputs_and_state_through_the_verifier() -> None:
    baseline = _small_cpu_benchmark(_FP32CPUControlBaseline)
    candidate = _small_cpu_benchmark(_FP32CPUControlCandidate)

    result = VerifyRunner(persist_golden=False).verify_pair(baseline, candidate, VerifyConfig(seed=17))

    assert result.passed, result.to_dict()
    assert result.comparison_details is not None
    assert result.comparison_details.max_diff is None
    assert result.details["input_checks"] == {
        "input_values_match": True,
        "fresh_seed_rerun_completed": True,
        "jitter_exercised": True,
    }


def test_cpu_training_control_verifier_rejects_a_changed_later_microbatch() -> None:
    class ChangedBatch(_FP32CPUControlCandidate):
        def setup(self) -> None:
            super().setup()
            self.microbatches[3].add_(0.25)
            self._refresh_training_input_materialization()

    baseline = _small_cpu_benchmark(_FP32CPUControlBaseline)
    candidate = _small_cpu_benchmark(ChangedBatch)

    result = VerifyRunner(persist_golden=False).verify_pair(baseline, candidate)

    assert not result.passed
    assert "microbatch_003" in json.dumps(result.to_dict())


def test_cpu_training_control_verifier_rejects_a_missing_optimizer_update() -> None:
    class MissingUpdate(_FP32CPUControlCandidate):
        def benchmark_fn(self) -> None:
            groups = self._training_groups
            self._training_groups = groups[:-1]
            try:
                super().benchmark_fn()
            finally:
                self._training_groups = groups

    baseline = _small_cpu_benchmark(_FP32CPUControlBaseline)
    candidate = _small_cpu_benchmark(MissingUpdate)

    result = VerifyRunner(persist_golden=False).verify_pair(baseline, candidate)

    assert not result.passed
    assert "Timed training work was incomplete" in json.dumps(result.to_dict())


def _setup_at_seed(benchmark, *, advance_rng: bool = False) -> None:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        if advance_rng:
            torch.rand(7)
        benchmark.setup()


def test_real_fp16_casts_share_the_same_fp32_logical_inputs() -> None:
    baseline = _small_cpu_benchmark(BaselinePerformanceFP16Benchmark)
    candidate = _small_cpu_benchmark(OptimizedPerformanceFP16Benchmark)
    try:
        for arm in (baseline, candidate):
            _setup_at_seed(arm, advance_rng=True)
            _run_and_capture(arm)
        assert hash_verification_inputs(baseline.get_verify_inputs()) == hash_verification_inputs(candidate.get_verify_inputs())
        assert all(parameter.dtype == torch.float16 for parameter in candidate.model.parameters())
        assert all(data.dtype == torch.float16 for group, _ in candidate._training_groups for data, _ in group)
        assert candidate.get_input_signature().precision_flags.fp16
        assert candidate.get_verify_output().dtype == torch.float32
        assert candidate.get_verify_output()[-4:].tolist() == [1.0, 3.0, 5.0, 10.0]
    finally:
        baseline.teardown()
        candidate.teardown()


@pytest.mark.parametrize("operand", ["activation", "weight"])
def test_receipt_rejects_a_changed_physical_fp16_operand(operand: str) -> None:
    candidate = _small_cpu_benchmark(OptimizedPerformanceFP16Benchmark)
    try:
        _setup_at_seed(candidate)
        with torch.no_grad():
            if operand == "activation":
                candidate._training_groups[1][0][0][0][0, 0] += 1.0
            else:
                candidate._training_initial_parameters[0][1][0, 0] += 1.0
        with pytest.raises(RuntimeError, match="does not match its (logical input|FP32 source)"):
            _run_and_capture(candidate)
    finally:
        candidate.teardown()


def test_precision_setup_preserves_progress_in_the_callers_rng_stream() -> None:
    first = _small_cpu_benchmark(BaselinePerformanceFP16Benchmark)
    advanced = _small_cpu_benchmark(OptimizedPerformanceFP16Benchmark)
    try:
        _setup_at_seed(first)
        _setup_at_seed(advanced, advance_rng=True)
        assert not torch.equal(first.microbatches[0], advanced.microbatches[0])
        assert first.get_config().backend_policy == advanced.get_config().backend_policy == "fp32_strict"
    finally:
        first.teardown()
        advanced.teardown()


@pytest.mark.parametrize(
    ("device", "reason"),
    [("cpu", CUDA_FP16_REQUIRED), ("cuda:0", CUDA_FP16_ACCURACY_HOLD)],
)
def test_precision_pair_holds_before_either_arm_runs(device: str, reason: str) -> None:
    baseline = _small_cpu_benchmark(BaselinePerformanceFP16Benchmark)
    candidate = _small_cpu_benchmark(OptimizedPerformanceFP16Benchmark)
    baseline.device = candidate.device = torch.device(device)

    assert baseline.comparison_unavailable_reason == candidate.comparison_unavailable_reason == reason

    result = VerifyRunner(persist_golden=False).verify_pair(baseline, candidate)

    assert not result.passed
    assert result.comparison_details is None
    assert reason in json.dumps(result.to_dict())
    assert baseline.model is candidate.model is None


def test_cli_verify_reports_unavailable_on_cpu(tmp_path: Path) -> None:
    chapter = tmp_path / "ch01"
    chapter.mkdir()
    for filename in ("baseline_performance_fp16.py", "optimized_performance_fp16.py"):
        shutil.copyfile(CODE_ROOT / "ch01" / filename, chapter / filename)
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "cli.aisp",
            "bench",
            "verify",
            "--targets",
            "ch01:performance_fp16",
            "--bench-root",
            str(tmp_path),
            "--json",
        ],
        cwd=CODE_ROOT,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads(completed.stdout[completed.stdout.index('\n{') :])
    assert report["summary"]["passed"] == 0
    assert report["summary"]["comparison_unavailable"] == 1
    assert report["results"] == [
        {
            "chapter": "ch01",
            "pair": "performance_fp16/performance_fp16",
            "status": "comparison_unavailable",
            "reason": CUDA_FP16_REQUIRED,
        }
    ]
