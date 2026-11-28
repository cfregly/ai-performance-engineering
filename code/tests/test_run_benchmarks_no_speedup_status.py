from pathlib import Path
from textwrap import dedent

import pytest
import torch

from core.benchmark.expectations import COMPARISON_VERIFICATION_VERSION
from core.benchmark.skip_reason import extract_benchmark_skip_reason
from core.harness.benchmark_harness import BenchmarkConfig, BenchmarkHarness, ExecutionMode
from core.harness.run_benchmarks import (
    _collect_all_skipped_optimization_reason,
    _format_failed_no_speedup,
    _should_fail_no_speedup,
    _update_best_measured_speedup,
    _update_best_measured_memory_savings,
    check_hardware_limitation,
    generate_markdown_report,
)
from tests.comparison_fixtures import comparison_receipts
from core.utils.chapter_compare_template import load_benchmark


@pytest.mark.parametrize("message, expected", [
    ("Kernel failed after a skipped workspace allocation", None),
    ("RuntimeError: Kernel failed after log entry SKIPPED: previous test", None),
    ("Benchmark execution failed: setup crashed\nTraceback: Traceback (most recent call last):\n"
     "RuntimeError: SKIPPED: previous optional device probe", None),
    ("Benchmark execution failed: setup crashed\nTraceback: Triton is missing required TMA", None),
    ("SKIPPED: missing peer access\nTraceback: raise RuntimeError('FAIL FAST: setup failed')", "missing peer access"),
    ("SKIPPED: earlier device probe\nFAIL FAST: measured delivery failed", None),
    ("CUDA Pipeline API unavailable after benchmark setup", None),
    ("SKIPPED: CUDA Pipeline API unavailable for this device", "CUDA Pipeline API unavailable for this device"),
    ("No suitable algorithm found for NVFP4 GEMM", None),
    ("FP4 not supported at all on this system", None),
    ("WARNING: SKIPPED: optional setup probe", None),
    ("capture_verification_payload() failed: FAIL FAST: paged_attn verification buffers are not initialized", None),
    ("Subprocess exited with code -11\nStderr: WARNING: SKIPPED: optional probe\nSegmentation fault", None),
    ("Subprocess exited with code 1\nTriton version is missing TMA while reporting the crash", None),
    ("SKIPPED: device capability is missing", "device capability is missing"),
    ("[rank1]: RuntimeError: SKIPPED: missing peer access", "missing peer access"),
    ("Benchmark execution failed: RuntimeError: SKIPPED: helper requires a supported device", "helper requires a supported device"),
])
def test_hardware_skip_requires_a_canonical_marker(message: str, expected: str | None) -> None:
    assert extract_benchmark_skip_reason([message]) == expected
    assert check_hardware_limitation(message) == expected


def test_hardware_skip_fallback_checks_related_worker_errors() -> None:
    first_error = "Triton version is missing required TMA features"
    assert check_hardware_limitation(first_error) is not None
    assert check_hardware_limitation(first_error, related_errors=["FAIL FAST: measured delivery failed"]) is None


@pytest.mark.parametrize("action", ["crash", "nested_skip", "conflicting_skip", "genuine_skip"])
def test_isolated_worker_skip_requires_a_successfully_transported_capability_result(tmp_path, action):
    path = tmp_path / "worker.py"
    path.write_text(dedent(f"""
        import os
        import sys
        import torch
        from core.harness.benchmark_harness import BaseBenchmark

        class WorkerBenchmark(BaseBenchmark):
            allow_cpu = True

            def __init__(self):
                super().__init__()
                self.device = torch.device("cpu")

            def setup(self):
                pass

            def benchmark_fn(self):
                if {action!r} == "genuine_skip":
                    raise RuntimeError("SKIPPED: required device feature is absent")
                if {action!r} == "nested_skip":
                    try:
                        raise RuntimeError("SKIPPED: optional setup probe")
                    except RuntimeError as probe:
                        raise RuntimeError("measurement failed") from probe
                if {action!r} == "conflicting_skip":
                    raise RuntimeError("SKIPPED: earlier device probe\\nFAIL FAST: measurement failed")
                print("WARNING: SKIPPED: optional setup probe", file=sys.stderr, flush=True)
                print("SKIPPED: copied from an earlier optional probe", file=sys.stderr, flush=True)
                os._exit(7)

        def get_benchmark():
            return WorkerBenchmark()
    """))
    benchmark = load_benchmark(path)
    assert benchmark is not None
    config = BenchmarkConfig(
        device=torch.device("cpu"),
        use_subprocess=True,
        execution_mode=ExecutionMode.SUBPROCESS,
        warmup=5,
        iterations=1,
        adaptive_iterations=False,
        enable_profiling=False,
        enable_memory_tracking=False,
        enforce_environment_validation=False,
        lock_gpu_clocks=False,
        detect_setup_precomputation=False,
    )
    harness = BenchmarkHarness(config=config)
    if action == "genuine_skip":
        with pytest.raises(RuntimeError, match="SKIPPED: required device feature is absent"):
            harness.benchmark(benchmark)
    else:
        result = harness.benchmark(benchmark)
        expected = "Subprocess exited with code 7" if action == "crash" else "measurement failed"
        assert any(expected in error for error in result.errors)
        assert check_hardware_limitation("\n".join(result.errors)) is None


def test_should_fail_no_speedup_only_for_speed_goal_below_threshold() -> None:
    assert _should_fail_no_speedup({"optimization_goal": "speed", "best_speedup": 1.04}) is True
    assert _should_fail_no_speedup({"optimization_goal": "speed", "best_speedup": 1.05}) is False
    assert _should_fail_no_speedup({"optimization_goal": "memory", "best_speedup": 1.00}) is False
    assert _should_fail_no_speedup({"optimization_goal": "comparison", "best_speedup": 1.00}) is False
    assert _should_fail_no_speedup({"optimization_goal": "tradeoff", "best_speedup": 0.98}) is False


def test_slow_candidates_keep_their_measured_ratio_in_failure_message() -> None:
    result = {
        "baseline_time_ms": 12.0,
        "best_speedup": 1.0,
        "optimizations": [
            {**comparison_receipts(), "status": "succeeded", "time_ms": 24.0, "speedup": 0.5},
            {**comparison_receipts(), "status": "succeeded", "time_ms": 16.0, "speedup": 0.75},
            {"status": "failed_verification", "speedup": 20.0},
            {"status": "succeeded", "speedup": float("nan")},
            {"status": "succeeded", "time_ms": 1.0, "speedup": 12.0, "comparison_verified": True,
             "comparison_verification_version": COMPARISON_VERIFICATION_VERSION},
        ],
    }
    assert _update_best_measured_speedup(result) == 0.75
    assert _should_fail_no_speedup(result)
    assert _format_failed_no_speedup(result) == (
        "Best speedup 0.75x below required 1.05x threshold for speed-goal benchmark"
    )
    result["optimizations"].append({**comparison_receipts(), "status": "succeeded", "time_ms": 10.0, "speedup": 1.2})
    assert _update_best_measured_speedup(result) == 1.2
    assert not _should_fail_no_speedup(result)


def test_memory_summary_keeps_negative_savings_from_successful_candidates() -> None:
    result = {
        "baseline_time_ms": 10.0,
        "baseline_memory_mb": 100.0,
        "best_memory_savings_pct": 0.0,
        "optimizations": [
            {**comparison_receipts(), "status": "succeeded", "time_ms": 5.0, "speedup": 2.0, "memory_mb": 120.0},
            {**comparison_receipts(), "status": "succeeded", "time_ms": 5.0, "speedup": 2.0, "memory_mb": 100.35},
            {**comparison_receipts(), "status": "failed_verification", "time_ms": 5.0, "speedup": 2.0, "memory_mb": 1.0},
        ],
    }
    assert _update_best_measured_memory_savings(result) == pytest.approx(-0.35)
    assert result["best_memory_savings_pct"] == pytest.approx(-0.35)
    result["optimizations"].append({**comparison_receipts(), "status": "succeeded", "time_ms": 5.0, "speedup": 2.0, "memory_mb": 88.0})
    assert _update_best_measured_memory_savings(result) == 12.0
    assert _update_best_measured_memory_savings({"optimizations": []}) is None


def test_generate_markdown_report_surfaces_failed_no_speedup(tmp_path: Path) -> None:
    bench_root = tmp_path / "bench"
    chapter_dir = bench_root / "ch01"
    chapter_dir.mkdir(parents=True)
    (chapter_dir / "baseline_example.py").write_text("def baseline():\n    return 1\n", encoding="utf-8")
    (chapter_dir / "optimized_example.py").write_text("def optimized():\n    return 1\n", encoding="utf-8")

    benchmark = {
        "example": "flat_speed",
        "type": "python",
        "baseline_file": "baseline_example.py",
        "baseline_time_ms": 10.0,
        "best_speedup": 1.02,
        "optimization_goal": "speed",
        "minimum_required_speedup": 1.03,
        "status": "failed_no_speedup",
        "error": _format_failed_no_speedup(
            {
                "best_speedup": 1.02,
                "optimization_goal": "speed",
                "minimum_required_speedup": 1.03,
            }
        ),
        "optimizations": [
            {
                "file": "optimized_example.py",
                "status": "succeeded",
                "time_ms": 9.8,
                "speedup": 1.02,
            }
        ],
    }
    results = [
        {
            "chapter": "ch01",
            "status": "completed",
            "benchmarks": [benchmark],
            "summary": {
                "total_benchmarks": 1,
                "successful": 0,
                "failed": 1,
                "failed_error": 0,
                "failed_verification": 0,
                "failed_regression": 0,
                "failed_no_speedup": 1,
                "failed_generic": 0,
                "failed_other": 0,
                "skipped_hardware": 0,
                "skipped_distributed": 0,
                "total_skipped": 0,
                "total_speedups": 0,
                "average_speedup": 1.02,
                "max_speedup": 1.02,
                "min_speedup": 1.02,
                "informational": 0,
            },
        }
    ]

    output_md = tmp_path / "benchmark_test_results.md"
    generate_markdown_report(results, output_md, bench_root=bench_root)

    report_text = output_md.read_text(encoding="utf-8")
    assert "No speedup (below required speed-goal contract): 1" in report_text
    assert "No speedup: Best speedup 1.02x below required 1.03x threshold for speed-goal benchmark" in report_text


def test_collect_all_skipped_optimization_reason_normalizes_skip_prefixes() -> None:
    reason = _collect_all_skipped_optimization_reason(
        [
            {
                "status": "skipped",
                "skip_reason": "experimental sliding-window kernels are unstable",
            },
            {
                "status": "skipped",
                "error": "HARDWARE/SOFTWARE LIMITATION: experimental sliding-window kernels are unstable",
            },
        ]
    )
    assert reason == "experimental sliding-window kernels are unstable"


def test_collect_all_skipped_optimization_reason_rejects_mixed_statuses() -> None:
    reason = _collect_all_skipped_optimization_reason(
        [
            {"status": "skipped", "skip_reason": "unsupported stack"},
            {"status": "succeeded", "speedup": 1.01},
        ]
    )
    assert reason is None
