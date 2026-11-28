"""Custody tests for opt-in full outputs from native performance binaries."""

from __future__ import annotations

import pickle
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pytest
import torch

from ch09.baseline_micro_tiling_matmul import BaselineMicroTilingMatmulBenchmark
from ch09.optimized_micro_tiling_matmul import OptimizedMicroTilingMatmulBenchmark
from core.benchmark.cuda_binary_benchmark import (
    CudaBinaryBenchmark,
    NativeCaptureSpec,
    NativeTensorCaptureSpec,
)
from core.benchmark.verify_runner import (
    GoldenOutput,
    GoldenOutputCache,
    GoldenOutputCacheError,
    VerifyConfig,
    VerifyRunner,
)
from core.benchmark.verified_comparison import VerifiedComparisonError
from core.harness.benchmark_harness import (
    BenchmarkConfig,
    BenchmarkHarness,
    BenchmarkMode,
    ExecutionMode,
    compare_benchmarks,
)


def _capture_spec() -> NativeCaptureSpec:
    return NativeCaptureSpec(
        inputs=(NativeTensorCaptureSpec("A", "float32", (2, 2)),),
        outputs=(NativeTensorCaptureSpec("C", "float32", (2, 2)),),
    )


def _write_fake_native_binary(path: Path) -> None:
    path.write_text(
        """
from pathlib import Path
import os
import struct
import sys

counter = Path(sys.argv[1])
input_offset = float(sys.argv[2])
changing_output = int(sys.argv[3])
count = int(counter.read_text()) + 1 if counter.exists() else 1
counter.write_text(str(count))
print(f"TIME_MS: {count + 0.25}")
capture_dir = os.environ.get("AISP_CAPTURE_DIR")
if capture_dir:
    directory = Path(capture_dir)
    payloads = {
        ("input", "A"): tuple(input_offset + value for value in (1.0, 2.0, 3.0, 4.0)),
        ("output", "C"): (5.0, 6.0, 7.0, 8.0 + changing_output * count),
    }
    for (role, name), values in payloads.items():
        filename = f"{role}_{name}.bin"
        (directory / filename).write_bytes(struct.pack("<4f", *values))
        print(
            "AISP_CAPTURE_V1 "
            f"role={role} name={name} dtype=float32 shape=2,2 "
            f"bytes=16 file={filename} phase=post_timing build=perf"
        )
""".strip()
    )


def _fake_benchmark(
    tmp_path: Path,
    *,
    input_offset: float = 0.0,
    changing_output: bool = False,
) -> tuple[CudaBinaryBenchmark, Path]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    script = tmp_path / "native_capture.py"
    counter = tmp_path / "count.txt"
    _write_fake_native_binary(script)
    benchmark = CudaBinaryBenchmark(
        chapter_dir=tmp_path,
        binary_name="fake_native_capture",
        friendly_name="Fake native capture",
        iterations=1,
        warmup=0,
        run_args=(str(script), str(counter), str(input_offset), str(int(changing_output))),
        workload_params={"N": 2, "dtype": "float32"},
        capture_spec=_capture_spec(),
    )
    benchmark.exec_path = Path(sys.executable)
    benchmark.device = torch.device("cpu")
    benchmark.get_config = lambda: BenchmarkConfig(device=benchmark.device, warmup=5)
    benchmark.register_workload_metadata(custom_units_per_iteration=16.0, custom_unit_name="FLOPs")
    return benchmark, counter


def test_direct_verification_capture_comes_from_measured_invocation(tmp_path: Path) -> None:
    benchmark, counter = _fake_benchmark(tmp_path)
    benchmark.prepare_timed_iteration()

    benchmark.benchmark_fn()
    benchmark.capture_verification_payload()

    assert counter.read_text() == "1"
    assert torch.equal(
        benchmark.get_verify_inputs()["A"],
        torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
    )
    assert torch.equal(
        benchmark.get_verify_output(),
        torch.tensor([[5.0, 6.0], [7.0, 8.0]]),
    )
    receipt = benchmark.get_native_capture_receipt()
    assert receipt is not None
    assert receipt["provenance"] == "measured_invocation"
    assert receipt["measured_invocation"] is True
    assert receipt["timing_reported_before_capture"] is True
    assert receipt["input_bytes"] == 16
    assert receipt["output_bytes"] == 16
    assert len(receipt["binary_sha256"]) == 64


def test_native_capture_rejects_timing_reported_after_tensors(tmp_path: Path) -> None:
    benchmark, _ = _fake_benchmark(tmp_path)
    script = Path(benchmark.run_args[0])
    timing = 'print(f"TIME_MS: {count + 0.25}")'
    script.write_text(script.read_text().replace(timing + "\n", "") + "\n" + timing + "\n")

    benchmark.prepare_timed_iteration()
    with pytest.raises(RuntimeError, match="Native timing must be reported before capture records"):
        benchmark.benchmark_fn()
    assert benchmark.get_native_capture_receipt() is None


def test_harness_capture_validates_every_timed_sample(tmp_path: Path) -> None:
    benchmark, counter = _fake_benchmark(tmp_path)
    config = BenchmarkConfig(
        device=torch.device("cpu"), iterations=3, warmup=5,
        enforce_environment_validation=False,
    )
    harness = BenchmarkHarness(config=config)
    harness._warmup(benchmark.benchmark_fn, config.warmup, config)

    samples, _ = harness._benchmark_custom(benchmark.benchmark_fn, config)
    benchmark.capture_verification_payload()

    assert counter.read_text() == "8"
    assert samples == [6.25, 7.25, 8.25]
    output = benchmark.get_verify_output()
    hashes, receipt = VerifyRunner.get_measured_native_capture(benchmark, output, samples)
    assert hashes and receipt
    assert receipt["reported_time_ms"] == samples[-1]
    assert receipt["measured_times_ms"] == samples
    with pytest.raises(RuntimeError, match="reported timing samples"):
        VerifyRunner.get_measured_native_capture(benchmark, output, samples[1:])
    with pytest.raises(RuntimeError, match="does not match its capture"):
        VerifyRunner.get_measured_native_capture(benchmark, output + 1, samples)


def test_changing_native_output_rejects_the_timing_run(tmp_path: Path) -> None:
    benchmark, _ = _fake_benchmark(tmp_path, changing_output=True)
    config = BenchmarkConfig(device=torch.device("cpu"), iterations=2, enforce_environment_validation=False)
    harness = BenchmarkHarness(config=config)
    with pytest.raises(RuntimeError, match="changed across timed samples"):
        harness._benchmark_custom(benchmark.benchmark_fn, config)
    assert benchmark.get_native_capture_receipt() is None


def test_standalone_capture_is_labeled_fresh_replay(tmp_path: Path) -> None:
    benchmark, counter = _fake_benchmark(tmp_path)

    benchmark.benchmark_fn()
    with pytest.raises(RuntimeError, match="captured during the timed invocations"):
        benchmark.capture_verification_payload()
    assert counter.read_text() == "1"
    benchmark.replay_for_verification()

    assert counter.read_text() == "2"
    receipt = benchmark.get_native_capture_receipt()
    assert receipt is not None
    assert receipt["provenance"] == "fresh_replay"
    assert receipt["measured_invocation"] is False


def test_capture_cannot_outlive_the_invocation_that_produced_it(tmp_path: Path, monkeypatch) -> None:
    inherited = tmp_path / "parent-capture"
    inherited.mkdir()
    monkeypatch.setenv("AISP_CAPTURE_DIR", str(inherited))
    benchmark, counter = _fake_benchmark(tmp_path)
    benchmark.prepare_timed_iteration()
    benchmark.benchmark_fn()
    assert benchmark.get_native_capture_receipt()["provenance"] == "measured_invocation"

    benchmark.benchmark_fn()
    assert benchmark.get_native_capture_receipt() is None
    assert not list(inherited.iterdir())
    benchmark.replay_for_verification()
    assert benchmark.get_native_capture_receipt()["provenance"] == "fresh_replay"
    assert counter.read_text() == "3"


def test_verify_runner_preserves_provenance_and_requires_exact_input_hashes(
    tmp_path: Path,
    monkeypatch,
) -> None:
    runner = VerifyRunner(cache_dir=tmp_path / "cache")
    config = VerifyConfig()

    baseline, baseline_counter = _fake_benchmark(tmp_path / "baseline")
    monkeypatch.setattr(baseline, "_build_binary", lambda verify_mode=False: baseline.exec_path)
    baseline_result = runner.verify_baseline(baseline, config)
    assert baseline_result.passed
    assert baseline_result.details["native_capture"]["measured_invocation"] is True

    optimized, optimized_counter = _fake_benchmark(tmp_path / "optimized")
    monkeypatch.setattr(optimized, "_build_binary", lambda verify_mode=False: optimized.exec_path)
    optimized_result = runner.verify_optimized(optimized, config)
    assert optimized_result.passed
    assert optimized_result.details["native_capture"]["input_hashes_match"] is True
    assert optimized_result.details["native_capture"]["baseline"]["measured_invocation"] is True
    assert optimized_result.details["native_capture"]["optimized"]["measured_invocation"] is True
    assert optimized_result.details["native_capture"]["jitter_exercised"] is False
    assert optimized_result.details["native_capture"]["fresh_input_exercised"] is False
    assert "native inputs are fixed" in optimized_result.details["warnings"][0]
    assert baseline_counter.read_text() == optimized_counter.read_text() == "1"

    mismatched, _mismatched_counter = _fake_benchmark(
        tmp_path / "mismatched",
        input_offset=1.0,
    )
    monkeypatch.setattr(mismatched, "_build_binary", lambda verify_mode=False: mismatched.exec_path)
    mismatch_result = runner.verify_optimized(mismatched, config)
    assert not mismatch_result.passed
    assert mismatch_result.reason == "signature_mismatch"
    assert "input bytes do not match exactly" in mismatch_result.details["error"]

    another_runner = VerifyRunner(cache_dir=tmp_path / "cache")
    stale_result = another_runner.verify_optimized(optimized, config)
    assert not stale_result.passed
    assert "matching native baseline in this verification session" in stale_result.details["error"]


def test_public_comparison_rejects_different_native_inputs(tmp_path: Path, monkeypatch) -> None:
    baseline, _ = _fake_benchmark(tmp_path / "baseline")
    optimized, _ = _fake_benchmark(tmp_path / "optimized", input_offset=1.0)
    for benchmark in (baseline, optimized):
        monkeypatch.setattr(benchmark, "_build_binary", lambda verify_mode=False: None)
    config = BenchmarkConfig(
        device=torch.device("cpu"),
        iterations=2,
        warmup=5,
        use_subprocess=False,
        execution_mode=ExecutionMode.THREAD,
        enable_profiling=False,
        lock_gpu_clocks=False,
        enforce_environment_validation=False,
        detect_setup_precomputation=False,
    )
    harness = BenchmarkHarness(mode=BenchmarkMode.CUSTOM, config=config)
    with pytest.raises(VerifiedComparisonError, match="native_capture_invalid.*input bytes do not match"):
        compare_benchmarks(baseline, optimized, harness=harness)


@pytest.mark.parametrize("build_flag", ["", "-DENABLE_NVTX_PROFILING"])
def test_native_capture_reads_real_cpp_writer(tmp_path: Path, build_flag: str) -> None:
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler required to exercise the native writer")
    source = tmp_path / "capture.cpp"
    executable = tmp_path / "capture"
    header_dir = Path(__file__).resolve().parents[1] / "core" / "common" / "headers"
    source.write_text(
        """
#include "cuda_capture.cuh"

int main() {
    const float input[] = {1, 2, 3, 4};
    const float output[] = {5, 6, 7, 8};
    std::puts("TIME_MS: 0.25");
    std::puts("AISP_TIMED_REPEATS: 3");
    aisp_capture::write_host_tensor("input", "A", "float32", "2,2", input, sizeof(input));
    aisp_capture::write_host_tensor("output", "C", "float32", "2,2", output, sizeof(output));
}
""",
        encoding="utf-8",
    )
    build_flags = [build_flag] if build_flag else []
    subprocess.run(
        [compiler, "-std=c++17", *build_flags, "-I", str(header_dir), str(source), "-o", str(executable)],
        check=True,
    )
    benchmark, _ = _fake_benchmark(tmp_path)
    benchmark.exec_path = executable
    benchmark.run_args = []
    benchmark._workload_params["timed_iterations"] = 3
    benchmark.prepare_timed_iteration()
    if build_flag:
        with pytest.raises(RuntimeError, match="build='profile', expected 'perf'"):
            benchmark.benchmark_fn()
        assert benchmark.get_native_capture_receipt() is None
        return
    benchmark.benchmark_fn()

    output = benchmark.get_verify_output()
    assert torch.equal(output, torch.tensor([[5.0, 6.0], [7.0, 8.0]]))
    _, receipt = VerifyRunner.get_measured_native_capture(benchmark, output, [0.25])
    assert receipt["measured_times_ms"] == [0.25]
    assert receipt["timed_repeats"] == 3
    benchmark._workload_params["timed_iterations"] = 4
    benchmark.prepare_timed_iteration()
    with pytest.raises(RuntimeError, match="timed repeat count differs"):
        benchmark.benchmark_fn()


def test_golden_cache_loads_legacy_entries_and_rejects_corrupt_receipts(tmp_path: Path) -> None:
    cache = GoldenOutputCache(tmp_path / "cache", cache_salt="compat")
    golden = GoldenOutput(
        signature_hash="legacy",
        signature=None,
        outputs={"output": torch.tensor([1.0])},
        workload_metrics={"requests_per_iteration": 1.0},
        checksum="",
        created_at=datetime.now(),
        seed=42,
    )
    golden.checksum = golden.compute_checksum()
    cache.put(golden)

    path = cache._get_cache_path("legacy")
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    payload.pop("native_input_hashes")
    payload.pop("native_capture_receipt")
    with path.open("wb") as handle:
        pickle.dump(payload, handle)

    loaded = cache.get("legacy")
    assert loaded is not None
    assert loaded.native_input_hashes is None
    assert loaded.native_capture_receipt is None

    payload["native_input_hashes"] = ["corrupt"]
    with path.open("wb") as handle:
        pickle.dump(payload, handle)
    with pytest.raises(GoldenOutputCacheError, match="native_input_hashes"):
        cache.get("legacy")


def test_micro_tiling_metadata_matches_reported_per_gemm_time() -> None:
    baseline = BaselineMicroTilingMatmulBenchmark()
    optimized = OptimizedMicroTilingMatmulBenchmark()

    expected_flops = float(2 * 2048**3)
    expected_bytes = float(3 * 2048**2 * 4)
    for benchmark in (baseline, optimized):
        metadata = benchmark.get_workload_metadata()
        assert metadata is not None
        assert metadata.custom_unit_name == "FLOPs"
        assert metadata.custom_units_per_iteration == expected_flops
        assert metadata.bytes_per_iteration == expected_bytes
        assert benchmark.capture_spec is not None
        assert sum(spec.byte_count for spec in benchmark.capture_spec.inputs) == 33_554_432
        assert sum(spec.byte_count for spec in benchmark.capture_spec.outputs) == 16_777_216

    assert baseline.get_input_signature() == optimized.get_input_signature()
