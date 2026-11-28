"""Custody tests for opt-in full outputs from native performance binaries."""

from __future__ import annotations

import pickle
import sys
from datetime import datetime
from pathlib import Path

import torch

from ch09.baseline_micro_tiling_matmul import BaselineMicroTilingMatmulBenchmark
from ch09.optimized_micro_tiling_matmul import OptimizedMicroTilingMatmulBenchmark
from core.benchmark.cuda_binary_benchmark import (
    CudaBinaryBenchmark,
    NativeCaptureSpec,
    NativeTensorCaptureSpec,
)
from core.benchmark.verification import verification_input_seed
from core.harness.benchmark_harness import BenchmarkConfig, BenchmarkHarness
from core.benchmark.verify_runner import (
    GoldenOutput,
    GoldenOutputCache,
    VerifyConfig,
    VerifyRunner,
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
count = int(counter.read_text()) + 1 if counter.exists() else 1
counter.write_text(str(count))
print(f"TIME_MS: {count + 0.25}")
capture_dir = os.environ.get("AISP_CAPTURE_DIR")
if capture_dir:
    directory = Path(capture_dir)
    payloads = {
        ("input", "A"): tuple(input_offset + value for value in (1.0, 2.0, 3.0, 4.0)),
        ("output", "C"): (5.0, 6.0, 7.0, 8.0),
    }
    for (role, name), values in payloads.items():
        filename = f"{role}_{name}.bin"
        (directory / filename).write_bytes(struct.pack("<4f", *values))
        print(
            "AISP_CAPTURE_V1 "
            f"role={role} name={name} dtype=float32 shape=2,2 "
            f"bytes=16 file={filename} phase=post_timing"
        )
""".strip()
    )


def _fake_benchmark(
    tmp_path: Path,
    *,
    input_offset: float = 0.0,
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
        run_args=(str(script), str(counter), str(input_offset)),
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
    benchmark._capture_direct_verification_invocation = True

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
    assert receipt["input_bytes"] == 16
    assert receipt["output_bytes"] == 16
    assert len(receipt["binary_sha256"]) == 64


def test_setup_detects_direct_verification_context(tmp_path: Path, monkeypatch) -> None:
    benchmark, _counter = _fake_benchmark(tmp_path)
    monkeypatch.setattr(benchmark, "_build_binary", lambda verify_mode=False: benchmark.exec_path)

    token = verification_input_seed.set(42)
    try:
        benchmark.setup()
    finally:
        verification_input_seed.reset(token)

    assert benchmark._capture_direct_verification_invocation is True


def test_harness_capture_uses_its_last_timed_sample(tmp_path: Path) -> None:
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
    hashes, receipt = VerifyRunner(cache_dir=tmp_path / "cache").get_measured_native_capture(benchmark)
    assert hashes and receipt
    assert receipt["reported_time_ms"] == samples[-1]


def test_standalone_capture_is_labeled_fresh_replay(tmp_path: Path) -> None:
    benchmark, counter = _fake_benchmark(tmp_path)

    benchmark.benchmark_fn()
    benchmark.capture_verification_payload()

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
    benchmark.prepare_final_timed_iteration()
    benchmark.benchmark_fn()
    assert benchmark.get_native_capture_receipt()["provenance"] == "measured_invocation"

    benchmark.benchmark_fn()
    assert benchmark.get_native_capture_receipt() is None
    assert not list(inherited.iterdir())
    benchmark.capture_verification_payload()
    assert benchmark.get_native_capture_receipt()["provenance"] == "fresh_replay"
    assert counter.read_text() == "3"


def test_verify_runner_preserves_provenance_and_requires_exact_input_hashes(
    tmp_path: Path,
    monkeypatch,
) -> None:
    runner = VerifyRunner(cache_dir=tmp_path / "cache")
    config = VerifyConfig(skip_jitter_check=True, skip_fresh_input_check=True)

    baseline, _baseline_counter = _fake_benchmark(tmp_path / "baseline")
    monkeypatch.setattr(baseline, "_build_binary", lambda verify_mode=False: baseline.exec_path)
    baseline_result = runner.verify_baseline(baseline, config)
    assert baseline_result.passed
    assert baseline_result.details["native_capture"]["measured_invocation"] is True

    optimized, _optimized_counter = _fake_benchmark(tmp_path / "optimized")
    monkeypatch.setattr(optimized, "_build_binary", lambda verify_mode=False: optimized.exec_path)
    optimized_result = runner.verify_optimized(optimized, config)
    assert optimized_result.passed
    assert optimized_result.details["native_capture"]["input_hashes_match"] is True
    assert optimized_result.details["native_capture"]["baseline"]["measured_invocation"] is True
    assert optimized_result.details["native_capture"]["optimized"]["measured_invocation"] is True

    mismatched, _mismatched_counter = _fake_benchmark(
        tmp_path / "mismatched",
        input_offset=1.0,
    )
    monkeypatch.setattr(mismatched, "_build_binary", lambda verify_mode=False: mismatched.exec_path)
    mismatch_result = runner.verify_optimized(mismatched, config)
    assert not mismatch_result.passed
    assert mismatch_result.reason == "signature_mismatch"
    assert "input bytes do not match exactly" in mismatch_result.details["error"]


def test_golden_cache_loads_legacy_entries_without_native_receipts(tmp_path: Path) -> None:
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
