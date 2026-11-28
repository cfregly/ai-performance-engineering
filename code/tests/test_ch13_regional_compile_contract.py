from __future__ import annotations

import inspect
from pathlib import Path

import pytest
import torch

import ch13.baseline_regional_compile as baseline_module
import ch13.optimized_regional_compile as optimized_module
from ch14.baseline_regional_triton import BaselineRegionalTritonBenchmark
from ch14.optimized_regional_triton import OptimizedRegionalTritonBenchmark
from core.benchmark.verification import hash_verification_inputs, verification_input_seed
from core.benchmark.verified_comparison import VerifiedComparisonError, require_matching_python_inputs
from core.benchmark.verify_runner import VerifyConfig, VerifyRunner


REGIONAL_PAIRS = (
    (baseline_module.BaselineFullGraphCompileBenchmark, optimized_module.OptimizedRegionalCompileBenchmark),
    (BaselineRegionalTritonBenchmark, OptimizedRegionalTritonBenchmark),
)


@pytest.fixture
def cpu_regional_compiler(monkeypatch: pytest.MonkeyPatch) -> None:
    cpu_compile = torch.compile
    monkeypatch.setattr(
        torch, "compile", lambda target, **kwargs: cpu_compile(target, **{**kwargs, "backend": "aot_eager"})
    )


def _small_benchmark(benchmark_type):
    benchmark = benchmark_type()
    benchmark.device = torch.device("cpu")
    benchmark.hidden = 16
    benchmark.num_heads = 4
    benchmark.mlp_hidden = 32
    benchmark.batch_size = 2
    benchmark.sequence_schedule = [4, 8]
    return benchmark


def _setup_verification_benchmark(benchmark_type, seed: int):
    benchmark = _small_benchmark(benchmark_type)
    benchmark.sequence_schedule = [4, 8, 12, 16]
    torch.manual_seed(seed)
    token = verification_input_seed.set(seed)
    try:
        benchmark.setup()
    finally:
        verification_input_seed.reset(token)
    return benchmark


def _setup_normal_benchmark(benchmark_type, seed: int):
    benchmark = _small_benchmark(benchmark_type)
    benchmark.sequence_schedule = [4, 8, 12, 16]
    torch.manual_seed(seed)
    benchmark.setup()
    return benchmark


def _run_normal_iterations(benchmark, *, warmup: int, iterations: int) -> None:
    for _ in range(warmup):
        benchmark.benchmark_fn()
    for _ in range(iterations):
        benchmark.prepare_timed_iteration()
        benchmark.benchmark_fn()
        benchmark.finalize_iteration_metrics()


def _assert_measured_inputs(benchmark) -> None:
    assert benchmark.model is not None
    expected = {f"input_{length}": benchmark.inputs[length] for length in benchmark.sequence_schedule}
    expected.update({
        f"model.{name}": tensor
        for name, tensor in benchmark.model.state_dict(keep_vars=True).items()
    })
    actual = benchmark.get_verify_inputs()
    sequence_lengths = actual.pop("sequence_lengths")
    expected_order = (
        benchmark._verify_sequence_lengths if benchmark._verify_all_shapes else benchmark._measured_sequence_lengths
    )
    assert sequence_lengths.tolist() == expected_order
    assert actual.keys() == expected.keys()
    for name, tensor in expected.items():
        assert actual[name] is tensor, name


def test_regional_compile_matches_compiler_flags_and_changes_only_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[object, dict[str, object]]] = []

    def record_compile(target, **kwargs):
        calls.append((target, kwargs))
        return target

    monkeypatch.setattr(torch, "compile", record_compile)
    baseline = _small_benchmark(baseline_module.BaselineFullGraphCompileBenchmark)
    optimized = _small_benchmark(optimized_module.OptimizedRegionalCompileBenchmark)
    try:
        baseline.setup()
        optimized.setup()

        expected_flags = {
            "backend": "inductor",
            "fullgraph": True,
            "dynamic": False,
            "mode": "default",
        }
        assert len(calls) == 2
        assert calls[0][1] == expected_flags
        assert calls[1][1] == expected_flags
        assert isinstance(calls[0][0], baseline_module.TinyTransformerBlock)
        assert inspect.ismethod(calls[1][0])
        assert calls[1][0].__self__ is optimized.model.mlp
    finally:
        baseline.teardown()
        optimized.teardown()


def test_regional_compile_reports_bf16_without_ignoring_precision_flags() -> None:
    benchmark_types = (
        baseline_module.BaselineFullGraphCompileBenchmark,
        optimized_module.OptimizedRegionalCompileBenchmark,
    )
    for benchmark_type in benchmark_types:
        assert "signature_equivalence_group" not in benchmark_type.__dict__
        assert "signature_equivalence_ignore_fields" not in benchmark_type.__dict__
        benchmark = benchmark_type()
        benchmark._last_elapsed_ms = 1.25
        assert benchmark.get_custom_metrics() == {
            "precision.theoretical_storage_reduction_factor": 2.0,
            "precision.reduced_ms": 1.25,
        }


def test_regional_compile_rejects_a_precision_signature_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch, "compile", lambda target, **_kwargs: target)
    baseline = _setup_verification_benchmark(
        baseline_module.BaselineFullGraphCompileBenchmark,
        seed=20261128,
    )
    optimized = _setup_verification_benchmark(
        optimized_module.OptimizedRegionalCompileBenchmark,
        seed=20261128,
    )
    try:
        baseline.benchmark_fn()
        optimized.benchmark_fn()
        baseline.capture_verification_payload()
        optimized.capture_verification_payload()
        baseline_signature = baseline.get_input_signature()
        optimized_signature = optimized.get_input_signature()

        assert baseline_signature.matches(optimized_signature)
        fp32_signature_data = optimized_signature.to_dict()
        fp32_signature_data["precision_flags"] = {
            "fp16": False,
            "bf16": False,
            "fp8": False,
            "tf32": False,
        }
        fp32_signature = type(optimized_signature).from_dict(fp32_signature_data)
        assert not baseline_signature.matches(fp32_signature)
    finally:
        baseline.teardown()
        optimized.teardown()


def test_regional_compile_uses_identical_transformer_math() -> None:
    baseline_forward = inspect.getsource(baseline_module.TinyTransformerBlock.forward)
    optimized_forward = inspect.getsource(optimized_module.TinyTransformerBlock.forward)
    for source in (baseline_forward, optimized_forward):
        assert "x = residual + attn_out" in source
        assert "x = residual + self.mlp(x)" in source
        assert ".add_(" not in source

    torch.manual_seed(20261128)
    baseline = baseline_module.TinyTransformerBlock(
        hidden=16,
        num_heads=4,
        mlp_hidden=32,
    ).eval()
    optimized = optimized_module.TinyTransformerBlock(
        hidden=16,
        num_heads=4,
        mlp_hidden=32,
    ).eval()
    optimized.load_state_dict(baseline.state_dict())
    inputs = torch.randn(2, 7, 16)

    with torch.inference_mode():
        expected = baseline(inputs)
        actual = optimized(inputs)

    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)


@pytest.mark.parametrize(
    "benchmark_type",
    (
        baseline_module.BaselineFullGraphCompileBenchmark,
        optimized_module.OptimizedRegionalCompileBenchmark,
    ),
)
def test_regional_compile_cycles_every_bucket_through_warmup_and_measurement(
    benchmark_type,
) -> None:
    benchmark = benchmark_type()
    config = benchmark.get_config()
    assert config.warmup == 10
    assert config.iterations == 8
    assert config.adaptive_iterations is False

    observed = [
        benchmark._next_sequence_length()
        for _ in range(config.warmup + config.iterations)
    ]
    assert observed[: config.warmup] == [
        256,
        512,
        1024,
        1536,
        256,
        512,
        1024,
        1536,
        256,
        512,
    ]
    assert observed[config.warmup :] == [
        1024,
        1536,
        256,
        512,
        1024,
        1536,
        256,
        512,
    ]


@pytest.mark.parametrize(
    "benchmark_type",
    (
        baseline_module.BaselineFullGraphCompileBenchmark,
        optimized_module.OptimizedRegionalCompileBenchmark,
    ),
)
def test_regional_compile_verification_captures_every_sequence_bucket(
    benchmark_type,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch, "compile", lambda target, **_kwargs: target)
    benchmark = _setup_verification_benchmark(benchmark_type, seed=20261128)
    try:
        benchmark.benchmark_fn()
        benchmark.capture_verification_payload()

        assert benchmark._verify_sequence_lengths == [4, 8, 12, 16]
        _assert_measured_inputs(benchmark)
        expected = torch.cat(
            [
                benchmark._verify_outputs[seq_len].float().reshape(-1)
                for seq_len in benchmark.sequence_schedule
            ]
        )
        actual = benchmark.get_verify_output()
        assert actual.numel() == (
            benchmark.batch_size
            * sum(benchmark.sequence_schedule)
            * benchmark.hidden
        )
        torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)

        workload = benchmark.get_workload_metadata()
        assert workload is not None
        assert workload.requests_per_iteration == 4.0
        assert workload.tokens_per_iteration == float(
            benchmark.batch_size * sum(benchmark.sequence_schedule)
        )
    finally:
        benchmark.teardown()


@pytest.mark.parametrize(
    "benchmark_type",
    (
        baseline_module.BaselineFullGraphCompileBenchmark,
        optimized_module.OptimizedRegionalCompileBenchmark,
    ),
)
def test_regional_compile_rejects_capture_without_measured_buckets(
    benchmark_type, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch, "compile", lambda target, **_kwargs: target)
    benchmark = _setup_normal_benchmark(benchmark_type, seed=20261128)
    try:
        benchmark.benchmark_fn()
        with pytest.raises(RuntimeError, match="did not capture a measured sequence bucket"):
            benchmark.capture_verification_payload()
    finally:
        benchmark.teardown()


@pytest.mark.parametrize(
    "benchmark_type",
    (
        baseline_module.BaselineFullGraphCompileBenchmark,
        optimized_module.OptimizedRegionalCompileBenchmark,
    ),
)
def test_regional_compile_normal_capture_retains_every_measured_bucket(
    benchmark_type,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch, "compile", lambda target, **_kwargs: target)
    benchmark = _setup_normal_benchmark(benchmark_type, seed=20261128)
    try:
        _run_normal_iterations(benchmark, warmup=10, iterations=8)
        assert benchmark._measured_sequence_lengths == [
            12,
            16,
            4,
            8,
            12,
            16,
            4,
            8,
        ]
        retained_outputs = dict(benchmark._verify_outputs)
        benchmark.capture_verification_payload()

        assert benchmark._verify_sequence_lengths == [4, 8, 12, 16]
        _assert_measured_inputs(benchmark)
        expected = torch.cat(
            [
                retained_outputs[seq_len].float().reshape(-1)
                for seq_len in benchmark.sequence_schedule
            ]
        )
        actual = benchmark.get_verify_output()
        torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)
        assert actual.numel() == (
            benchmark.batch_size
            * sum(benchmark.sequence_schedule)
            * benchmark.hidden
        )

        workload = benchmark.get_workload_metadata()
        assert workload is not None
        assert workload.requests_per_iteration == 1.0
        assert workload.tokens_per_iteration == 20.0
    finally:
        benchmark.teardown()


@pytest.mark.parametrize(
    "benchmark_type",
    (
        baseline_module.BaselineFullGraphCompileBenchmark,
        optimized_module.OptimizedRegionalCompileBenchmark,
    ),
)
def test_regional_compile_rejects_a_timed_subset_despite_full_warmup(
    benchmark_type,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch, "compile", lambda target, **_kwargs: target)
    benchmark = _setup_normal_benchmark(benchmark_type, seed=20261128)
    try:
        _run_normal_iterations(benchmark, warmup=10, iterations=2)
        assert benchmark._measured_sequence_lengths == [12, 16]
        with pytest.raises(RuntimeError, match=r"must cover every sequence bucket.*measured \[12, 16\]"):
            benchmark.capture_verification_payload()
    finally:
        benchmark.teardown()


@pytest.mark.parametrize("benchmark_type", [benchmark for pair in REGIONAL_PAIRS for benchmark in pair])
def test_regional_targets_reject_uneven_timing_overrides(benchmark_type, cpu_regional_compiler) -> None:
    benchmark = _setup_normal_benchmark(benchmark_type, seed=20261128)
    try:
        _run_normal_iterations(benchmark, warmup=10, iterations=6)
        assert benchmark._measured_sequence_lengths == [12, 16, 4, 8, 12, 16]
        with pytest.raises(RuntimeError, match=r"weight every sequence bucket equally.*12: 2, 16: 2, 4: 1, 8: 1"):
            benchmark.capture_verification_payload()
    finally:
        benchmark.teardown()


@pytest.mark.parametrize("baseline_type,optimized_type", REGIONAL_PAIRS)
@pytest.mark.parametrize("optimized_warmup", [10, 11])
def test_regional_timed_receipts_bind_the_order_for_equal_weight_buckets(
    baseline_type, optimized_type, optimized_warmup: int, cpu_regional_compiler
) -> None:
    baseline = _setup_normal_benchmark(baseline_type, seed=20261128)
    optimized = _setup_normal_benchmark(optimized_type, seed=20261128)
    try:
        for benchmark, warmup in ((baseline, 10), (optimized, optimized_warmup)):
            _run_normal_iterations(benchmark, warmup=warmup, iterations=12)
            benchmark.capture_verification_payload()
            inputs = benchmark.get_verify_inputs()
            assert inputs["sequence_lengths"].dtype is torch.int64
            expected_order = [12, 16, 4, 8] if warmup == 10 else [16, 4, 8, 12]
            assert inputs["sequence_lengths"].tolist() == expected_order * 3
            benchmark._verification_input_hashes = hash_verification_inputs(inputs)
            assert benchmark.get_workload_metadata().tokens_per_iteration == 20

        torch.testing.assert_close(
            baseline.get_verify_output(), optimized.get_verify_output(), rtol=1e-2, atol=5e-2
        )
        if optimized_warmup == 10:
            assert require_matching_python_inputs(baseline, optimized)["input_values_match"] is True
        else:
            with pytest.raises(VerifiedComparisonError) as error:
                require_matching_python_inputs(baseline, optimized)
            assert error.value.code == "input_values_mismatch"
            assert error.value.evidence["mismatched_inputs"] == ["sequence_lengths"]
    finally:
        baseline.teardown()
        optimized.teardown()

    assert baseline.get_story_metadata() == {
        "timed_sequence_lengths": [12, 16, 4, 8] * 3,
        "timed_sequence_counts": {"4": 3, "8": 3, "12": 3, "16": 3},
    }
    assert optimized.get_story_metadata()["timed_sequence_counts"] == baseline.get_story_metadata()["timed_sequence_counts"]


@pytest.mark.parametrize("baseline_type,optimized_type", REGIONAL_PAIRS)
def test_regional_direct_pair_with_fresh_inputs_and_jitter(
    baseline_type, optimized_type, cpu_regional_compiler, tmp_path: Path
) -> None:
    baseline = _small_benchmark(baseline_type)
    optimized = _small_benchmark(optimized_type)
    result = VerifyRunner(cache_dir=tmp_path, persist_golden=False).verify_pair(
        baseline, optimized, VerifyConfig(seed=20261128)
    )
    assert result.passed, result
    assert baseline.get_story_metadata() is None
    assert optimized.get_story_metadata() is None


@pytest.mark.parametrize(
    "benchmark_type",
    (
        baseline_module.BaselineFullGraphCompileBenchmark,
        optimized_module.OptimizedRegionalCompileBenchmark,
    ),
)
def test_regional_compile_direct_verifier_jitter_keeps_all_shapes(
    benchmark_type, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cpu_compile = torch.compile
    monkeypatch.setattr(
        torch, "compile", lambda target, **kwargs: cpu_compile(target, **{**kwargs, "backend": "aot_eager"})
    )
    benchmark = _small_benchmark(benchmark_type)
    benchmark.sequence_schedule = [4, 8, 12, 16]
    runner = VerifyRunner(cache_dir=tmp_path, persist_golden=False)

    passed, reason = runner._run_live_jitter_check(benchmark, VerifyConfig(seed=20261128))

    assert passed
    assert reason is None


def test_regional_compile_rejects_changed_weights_with_equal_outputs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cpu_compile = torch.compile
    monkeypatch.setattr(
        torch, "compile", lambda target, **kwargs: cpu_compile(target, **{**kwargs, "backend": "aot_eager"})
    )
    baseline = _small_benchmark(baseline_module.BaselineFullGraphCompileBenchmark)
    optimized = _small_benchmark(optimized_module.OptimizedRegionalCompileBenchmark)
    measured_outputs = []

    def expose_fault(benchmark, *, change_weight: bool) -> None:
        run_setup = benchmark.setup
        capture_payload = benchmark.capture_verification_payload

        def setup() -> None:
            run_setup()
            with torch.no_grad():
                # Disable the projected branches so both arms return the same residual.
                benchmark.model.attn.out_proj.weight.zero_()
                benchmark.model.attn.out_proj.bias.zero_()
                benchmark.model.mlp.fc2.weight.zero_()
                benchmark.model.mlp.fc2.bias.zero_()
                if change_weight:
                    benchmark.model.mlp.fc1.weight[0, 0].add_(1)

        def capture() -> None:
            capture_payload()
            measured_outputs.append(benchmark.get_verify_output())

        monkeypatch.setattr(benchmark, "setup", setup)
        monkeypatch.setattr(benchmark, "capture_verification_payload", capture)

    expose_fault(baseline, change_weight=False)
    expose_fault(optimized, change_weight=True)
    result = VerifyRunner(cache_dir=tmp_path, persist_golden=False).verify_pair(
        baseline, optimized,
        VerifyConfig(seed=20261128, skip_jitter_check=True, skip_fresh_input_check=True),
    )

    expected, actual = measured_outputs
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)
    assert not result.passed
    assert result.details["mismatched_inputs"] == ["model.mlp.fc1.weight"]


def test_regional_compile_packed_output_detects_nonfirst_bucket_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch, "compile", lambda target, **_kwargs: target)
    baseline = _setup_verification_benchmark(
        baseline_module.BaselineFullGraphCompileBenchmark,
        seed=20261128,
    )
    optimized = _setup_verification_benchmark(
        optimized_module.OptimizedRegionalCompileBenchmark,
        seed=20261128,
    )
    try:
        assert optimized.model is not None
        original_forward = optimized.model.forward

        def forward_with_second_bucket_error(x: torch.Tensor) -> torch.Tensor:
            output = original_forward(x)
            if x.shape[1] == optimized.sequence_schedule[1]:
                output = output + 1.0
            return output

        optimized.model.forward = forward_with_second_bucket_error
        baseline.benchmark_fn()
        baseline.capture_verification_payload()
        optimized.benchmark_fn()
        optimized.capture_verification_payload()

        expected = baseline.get_verify_output()
        actual = optimized.get_verify_output()
        first_extent = baseline.batch_size * baseline.sequence_schedule[0] * baseline.hidden
        second_extent = (
            baseline.batch_size * baseline.sequence_schedule[1] * baseline.hidden
        )
        torch.testing.assert_close(
            actual[:first_extent],
            expected[:first_extent],
            rtol=0.0,
            atol=0.0,
        )
        assert not torch.allclose(
            actual[first_extent : first_extent + second_extent],
            expected[first_extent : first_extent + second_extent],
            rtol=1e-2,
            atol=5e-2,
        )
        with pytest.raises(AssertionError):
            torch.testing.assert_close(actual, expected, rtol=1e-2, atol=5e-2)
    finally:
        baseline.teardown()
        optimized.teardown()
