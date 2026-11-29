from __future__ import annotations

from types import SimpleNamespace

import pytest

from core.utils import chapter_compare_template as compare
from core.utils.chapter_compare_template import _parse_compare_cli_args


def test_parse_compare_cli_args_non_compare_invocation_returns_defaults() -> None:
    args = _parse_compare_cli_args(["--validity-profile", "portable"], argv0="pytest")
    assert args.validity_profile is None
    assert args.allow_foreign_gpu_processes is False
    assert args.profile == "none"
    assert args.examples is None


def test_parse_compare_cli_args_absent() -> None:
    args = _parse_compare_cli_args([], argv0="compare.py")
    assert args.validity_profile is None
    assert args.allow_foreign_gpu_processes is False
    assert args.profile == "none"
    assert args.examples is None


def test_parse_compare_cli_args_with_validity_and_profile_and_examples() -> None:
    args = _parse_compare_cli_args(
        [
            "--validity-profile",
            "portable",
            "--allow-foreign-gpu-processes",
            "--profile",
            "minimal",
            "--examples",
            "gemm",
            "--examples",
            "attention,decode",
        ],
        argv0="compare.py",
    )
    assert args.validity_profile == "portable"
    assert args.allow_foreign_gpu_processes is True
    assert args.profile == "minimal"
    assert args.examples == ["gemm", "attention", "decode"]


def test_parse_compare_cli_args_equals_token() -> None:
    args = _parse_compare_cli_args(["--validity-profile=strict"], argv0="compare.py")
    assert args.validity_profile == "strict"


def test_parse_compare_cli_args_unknown_flag_fails_fast() -> None:
    with pytest.raises(SystemExit):
        _parse_compare_cli_args(["--unknown-flag"], argv0="compare.py")


def test_parse_compare_cli_args_help_exits() -> None:
    with pytest.raises(SystemExit):
        _parse_compare_cli_args(["--help"], argv0="compare.py")


@pytest.mark.parametrize("verified", [False, True])
@pytest.mark.parametrize("optimized_ms", [2.0, 8.0])
def test_chapter_comparison_requires_a_verified_ratio(monkeypatch, tmp_path, capsys, verified, optimized_ms) -> None:
    baseline = tmp_path / "baseline_example.py"
    optimized = tmp_path / "optimized_example_variant.py"
    monkeypatch.setattr(compare.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(compare.torch.cuda, "init", lambda: None)
    monkeypatch.setattr(compare.torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(compare.torch, "zeros", lambda *args, **kwargs: None)
    monkeypatch.setattr(compare, "_parse_compare_cli_args", compare._CompareCliArgs)
    monkeypatch.setattr(compare, "discover_benchmarks", lambda _: [(baseline, [optimized], "example")])
    monkeypatch.setattr(compare, "load_benchmark", lambda path: path)
    logged = []
    monkeypatch.setattr(compare.logger, "info", lambda message, *_args: logged.append(message))

    class Harness:
        def __init__(self, *, mode, config):
            assert config.seed == 42
            assert config.capture_input_hashes is True

        def benchmark_with_manifest(self, path):
            elapsed = 4.0 if path == baseline else optimized_ms
            throughput = SimpleNamespace(tokens_per_s=100 / elapsed, requests_per_s=10 / elapsed)
            result = SimpleNamespace(errors=[], timing=SimpleNamespace(mean_ms=elapsed), memory=None, throughput=throughput)
            return SimpleNamespace(result=result)

    def verify_pair(actual_baseline, actual_optimized, baseline_run, optimized_run):
        assert actual_baseline == baseline and actual_optimized == optimized
        assert baseline_run.result.timing.mean_ms == 4.0
        assert optimized_run.result.timing.mean_ms == optimized_ms
        if not verified:
            raise compare.VerifiedComparisonError("output_mismatch", "Measured output differs")
        return {"speedup": 4.0 / optimized_ms}

    monkeypatch.setattr(compare, "BenchmarkHarness", Harness)
    monkeypatch.setattr(compare, "compare_verified_benchmark_runs", verify_pair)
    metrics = compare.profile_template("ch09", tmp_path)["metrics"]
    expected = 4.0 / optimized_ms if verified else None
    assert metrics["example_variant_optimized_time"] == (optimized_ms if verified else None)
    assert metrics["example_variant_speedup"] == expected
    assert metrics["speedup"] == metrics["average_speedup"] == expected
    assert metrics.get("example_baseline_tokens_per_s") == (25.0 if verified else None)
    assert metrics.get("tokens_per_s") == (max(25.0, 100 / optimized_ms) if verified else None)
    assert metrics.get("requests_per_s") == (max(2.5, 10 / optimized_ms) if verified else None)
    output = capsys.readouterr().out
    assert any("baseline_example.py" in message for message in logged) is verified
    assert ("Summary of verified comparisons" in output) is verified
    if expected is not None:
        assert any(f"Average speedup: {expected:.2f}x" in message for message in logged)


def test_chapter_speedup_average_counts_each_verified_technique_once() -> None:
    metrics = {
        "example_default_speedup": 2.0,
        "example_other_speedup": 1.0,
        "example_best_speedup": 2.0,
    }

    for _ in range(2):
        result = compare.create_standard_metrics("ch06", metrics)
        assert result["speedup"] == 2.0
        assert result["average_speedup"] == 1.5
