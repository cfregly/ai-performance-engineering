"""Regression for worker-resolved subprocess workload throughput."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from core.benchmark.models import BenchmarkResult, TimingStats
from core.harness import benchmark_harness as harness_module
from core.harness.benchmark_harness import BaseBenchmark, BenchmarkConfig, BenchmarkHarness


class _SetupResolvedWorkloadBenchmark(BaseBenchmark):
    """Change the measured work only inside the isolated worker's setup."""

    allow_cpu = True

    def __init__(self) -> None:
        super().__init__()
        self.register_workload_metadata(
            requests_per_iteration=500.0,
            bytes_per_iteration=5_000.0,
        )

    def setup(self) -> None:
        self.device = torch.device("cpu")
        self.input = torch.arange(8, dtype=torch.float32)
        self.output = None
        self.register_workload_metadata(
            requests_per_iteration=8.0,
            bytes_per_iteration=80.0,
        )

    def benchmark_fn(self) -> None:
        self.output = self.input + 1.0

    def get_verify_inputs(self):
        return {"input": self.input}

    def get_verify_output(self):
        if self.output is None:
            raise RuntimeError("Timed CPU workload did not produce output")
        return self.output

    def get_input_signature(self):
        return {"elements": 8, "dtype": "float32"}

    def get_output_tolerance(self):
        return (0.0, 0.0)

    def validate_result(self):
        if self.output is None:
            return "Timed CPU workload did not produce output"
        return None


class _SetupClearsDeclaredWorkloadBenchmark(_SetupResolvedWorkloadBenchmark):
    """Clear constructor metadata only in the worker's setup."""

    def setup(self) -> None:
        super().setup()
        self._workload_metadata = None
        self._workload_registered = False


class _TeardownChangesWorkloadBenchmark(_SetupResolvedWorkloadBenchmark):
    def teardown(self) -> None:
        # Mutate the live metadata to exercise a true snapshot before cleanup.
        self._workload_metadata.requests_per_iteration = 32.0
        self._workload_metadata.bytes_per_iteration = 320.0


def _cpu_config(*, use_subprocess: bool) -> BenchmarkConfig:
    return BenchmarkConfig(
        device=torch.device("cpu"),
        iterations=2,
        warmup=5,
        use_subprocess=use_subprocess,
        enable_profiling=False,
        enable_memory_tracking=False,
        enforce_environment_validation=False,
    )


def test_subprocess_uses_worker_resolved_workload_for_throughput() -> None:
    benchmark = _SetupResolvedWorkloadBenchmark()
    config = _cpu_config(use_subprocess=True)
    harness = BenchmarkHarness(config=config)

    result = harness.benchmark(benchmark)

    assert not result.errors, result.errors
    assert result.throughput is not None
    mean_seconds = result.timing.mean_ms / 1_000.0
    assert result.throughput.requests_per_s * mean_seconds == pytest.approx(8.0)
    assert result.throughput.bytes_per_s * mean_seconds == pytest.approx(80.0)
    parent_workload = benchmark.get_workload_metadata()
    assert parent_workload is not None
    assert parent_workload.requests_per_iteration == 500.0
    assert parent_workload.bytes_per_iteration == 5_000.0


def test_thread_mode_keeps_setup_resolved_workload_for_throughput() -> None:
    benchmark = _SetupResolvedWorkloadBenchmark()
    config = _cpu_config(use_subprocess=False)
    harness = BenchmarkHarness(config=config)

    result = harness.benchmark(benchmark)

    assert not result.errors, result.errors
    assert result.throughput is not None
    mean_seconds = result.timing.mean_ms / 1_000.0
    assert result.throughput.requests_per_s * mean_seconds == pytest.approx(8.0)
    assert result.throughput.bytes_per_s * mean_seconds == pytest.approx(80.0)
    parent_workload = benchmark.get_workload_metadata()
    assert parent_workload is not None
    assert parent_workload.requests_per_iteration == 8.0
    assert parent_workload.bytes_per_iteration == 80.0


def test_subprocess_metadata_clear_does_not_revive_parent_workload() -> None:
    benchmark = _SetupClearsDeclaredWorkloadBenchmark()
    config = _cpu_config(use_subprocess=True)
    result = BenchmarkHarness(config=config).benchmark(benchmark)

    assert not result.errors, result.errors
    assert result.throughput is not None
    mean_seconds = result.timing.mean_ms / 1_000.0
    assert result.throughput.requests_per_s * mean_seconds == pytest.approx(1.0)
    assert result.throughput.bytes_per_s is None
    parent_workload = benchmark.get_workload_metadata()
    assert parent_workload is not None
    assert parent_workload.requests_per_iteration == 500.0


@pytest.mark.parametrize("use_subprocess", (False, True))
def test_throughput_uses_workload_before_teardown(use_subprocess: bool) -> None:
    config = _cpu_config(use_subprocess=use_subprocess)
    result = BenchmarkHarness(config=config).benchmark(_TeardownChangesWorkloadBenchmark())

    assert not result.errors, result.errors
    assert result.throughput is not None
    mean_seconds = result.timing.mean_ms / 1_000.0
    assert result.throughput.requests_per_s * mean_seconds == pytest.approx(8.0)
    assert result.throughput.bytes_per_s * mean_seconds == pytest.approx(80.0)


def _protocol_result_json(*, include_throughput: bool) -> str:
    result = BenchmarkResult(
        timing=TimingStats(
            mean_ms=2.0,
            median_ms=2.0,
            std_ms=0.0,
            min_ms=2.0,
            max_ms=2.0,
            iterations=1,
            warmup_iterations=5,
            raw_times_ms=[2.0],
        ),
        device="cpu",
        throughput=None,
    )
    payload = result.model_dump()
    if not include_throughput:
        payload.pop("throughput")
    return json.dumps(payload)


def _run_protocol_fixture(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    include_throughput: bool,
):
    payload_path = tmp_path / "child-result.json"
    payload_path.write_text(
        json.dumps(
            {
                "success": True,
                "result_json": _protocol_result_json(
                    include_throughput=include_throughput,
                ),
            }
        ),
        encoding="utf-8",
    )
    original_popen = subprocess.Popen

    def launch_fixture(_command, **kwargs):
        return original_popen(
            [
                sys.executable,
                "-c",
                "import pathlib,sys; sys.stdin.read(); "
                "print(pathlib.Path(sys.argv[1]).read_text())",
                str(payload_path),
            ],
            **kwargs,
        )

    monkeypatch.setattr(harness_module.subprocess, "Popen", launch_fixture)
    benchmark = _SetupResolvedWorkloadBenchmark()
    config = _cpu_config(use_subprocess=False)
    result = BenchmarkHarness(config=config)._benchmark_with_subprocess(
        benchmark,
        config,
    )
    return result


def test_explicit_worker_null_throughput_stays_null(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    result = _run_protocol_fixture(
        monkeypatch,
        tmp_path,
        include_throughput=True,
    )

    assert not result.errors
    assert result.throughput is None


def test_legacy_missing_worker_throughput_uses_parent_fallback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    result = _run_protocol_fixture(
        monkeypatch,
        tmp_path,
        include_throughput=False,
    )

    assert not result.errors
    assert result.throughput is not None
    mean_seconds = result.timing.mean_ms / 1_000.0
    assert result.throughput.requests_per_s * mean_seconds == pytest.approx(500.0)
    assert result.throughput.bytes_per_s * mean_seconds == pytest.approx(5_000.0)
