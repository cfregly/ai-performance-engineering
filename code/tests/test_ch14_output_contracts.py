from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path

import pytest
import torch

from ch14 import baseline_graph_break_control_flow as baseline_graph_break
from ch14 import optimized_graph_break_control_flow as optimized_graph_break
from ch14.baseline_graph_break_control_flow import BaselineGraphBreakControlFlowBenchmark
from ch14.baseline_regional_triton import BaselineRegionalTritonBenchmark
from ch14.baseline_sliding_window import BaselineSlidingWindowBenchmark, NaiveAttentionModule
from ch14.optimized_graph_break_control_flow import OptimizedGraphBreakControlFlowBenchmark
from ch14.optimized_regional_triton import OptimizedRegionalTritonBenchmark
from ch14.optimized_sliding_window import OptimizedAttentionModule, OptimizedSlidingWindowBenchmark
from core.benchmark.verification import hash_verification_inputs
from core.benchmark.verify_runner import VerifyConfig, VerifyRunner


REGIONAL_BENCHMARK_TYPES = (
    BaselineRegionalTritonBenchmark,
    OptimizedRegionalTritonBenchmark,
)

GRAPH_BREAK_BENCHMARKS = (
    (baseline_graph_break, BaselineGraphBreakControlFlowBenchmark),
    (optimized_graph_break, OptimizedGraphBreakControlFlowBenchmark),
)


def test_causal_attention_verifies_fp16_results_from_the_current_iteration(monkeypatch) -> None:
    baseline = BaselineSlidingWindowBenchmark()
    optimized = OptimizedSlidingWindowBenchmark()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        baseline.model = NaiveAttentionModule(128, 2).half().eval()
        optimized.model = OptimizedAttentionModule(128, 2).half().eval()
        optimized.model.load_state_dict(baseline.model.state_dict())
        baseline.x = optimized.x = torch.randn(2, 17, 128, dtype=torch.float16)

    baseline.benchmark_fn()
    baseline.capture_verification_payload()
    optimized.benchmark_fn()  # Allocate the reused buffers as setup does on CUDA.
    optimized.prepare_timed_iteration()
    optimized.benchmark_fn()
    optimized.capture_verification_payload()
    reference = baseline.get_verify_output()
    result = optimized.get_verify_output()
    tolerance = baseline.get_output_tolerance()
    runner = VerifyRunner()
    assert tolerance == optimized.get_output_tolerance()
    assert runner.compare_perf_outputs(reference, result, tolerance).passed
    assert not runner.compare_perf_outputs(reference, -result, tolerance).passed

    output_buffer = optimized.model._output_buffer
    monkeypatch.setattr(optimized.model, "forward", lambda x: output_buffer.view_as(x))
    optimized.prepare_timed_iteration()
    optimized.benchmark_fn()
    with pytest.raises(RuntimeError, match="did not write a finite output"):
        optimized.capture_verification_payload()


@pytest.mark.parametrize("benchmark_module,benchmark_type", GRAPH_BREAK_BENCHMARKS)
def test_graph_break_compile_disables_cudagraph_output_reuse(
    monkeypatch: pytest.MonkeyPatch,
    benchmark_module,
    benchmark_type,
) -> None:
    compile_calls = []

    def compile_control(model, **kwargs):
        compile_calls.append(kwargs)
        return model

    monkeypatch.setattr(benchmark_module, "compile_model", compile_control)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    benchmark = benchmark_type()
    benchmark.batch_size = 2
    benchmark.hidden_size = 8
    benchmark.depth = 1
    benchmark.allow_cpu = True
    benchmark._synchronize = lambda: None

    try:
        benchmark.setup()
    finally:
        benchmark.teardown()

    assert len(compile_calls) == 1
    assert compile_calls[0]["mode"] == "max-autotune-no-cudagraphs"


@pytest.mark.parametrize("benchmark_module,benchmark_type", GRAPH_BREAK_BENCHMARKS)
def test_graph_break_tolerance_rejects_zero_and_wrong_branch(
    monkeypatch: pytest.MonkeyPatch, benchmark_module, benchmark_type
) -> None:
    monkeypatch.setattr(benchmark_module, "compile_model", lambda model, **_kwargs: model)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    benchmark = benchmark_type()
    benchmark.allow_cpu = True
    benchmark.batch_size = 4
    benchmark.hidden_size = 8
    benchmark.depth = 1
    monkeypatch.setattr(benchmark, "_synchronize", lambda: None)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        try:
            benchmark.setup()
            benchmark.benchmark_fn()
            benchmark.capture_verification_payload()
            reference = benchmark.get_verify_output()
            tolerance = benchmark.get_output_tolerance()
        finally:
            benchmark.teardown()

    wrong_branch = reference.clone()
    wrong_branch[1].neg_()
    verifier = VerifyRunner()
    assert verifier.compare_perf_outputs(reference, reference.clone(), tolerance).passed
    assert not verifier.compare_perf_outputs(reference, wrong_branch, tolerance).passed
    assert not verifier.compare_perf_outputs(reference, torch.zeros_like(reference), tolerance).passed


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize(
    "benchmark_type",
    (BaselineGraphBreakControlFlowBenchmark, OptimizedGraphBreakControlFlowBenchmark),
)
def test_graph_break_default_compiled_path_preserves_both_branch_outputs(
    benchmark_type,
) -> None:
    benchmark = benchmark_type()

    try:
        benchmark.setup()
        assert benchmark.b_pos is not None
        assert benchmark.b_neg is not None
        benchmark.b_pos = torch.ones_like(benchmark.b_pos)
        benchmark.b_neg = torch.full_like(benchmark.b_neg, -2)
        benchmark.benchmark_fn()
        torch.cuda.synchronize()
        assert benchmark.model is not None
        assert benchmark.a is not None
        assert benchmark.b_pos is not None
        assert benchmark.b_neg is not None
        assert benchmark.output is not None
        with torch.inference_mode():
            eager_positive = benchmark.model(benchmark.a, benchmark.b_pos)
            eager_negative = benchmark.model(benchmark.a, benchmark.b_neg)

        positive, negative = benchmark.output
        assert positive.untyped_storage().data_ptr() != negative.untyped_storage().data_ptr()
        assert not torch.equal(positive, negative)
        benchmark.capture_verification_payload()
        rtol, atol = benchmark.get_output_tolerance()
        torch.testing.assert_close(positive, eager_positive, rtol=rtol, atol=atol)
        torch.testing.assert_close(negative, eager_negative, rtol=rtol, atol=atol)

        output = benchmark.get_verify_output()
        assert output.shape == (2, 1024, 2048)
        assert torch.isfinite(output).all()
    finally:
        benchmark.teardown()


def _configure_regional_contract_control(benchmark_type):
    benchmark = benchmark_type()
    benchmark.batch_size = 2
    benchmark.hidden = 3
    benchmark.sequence_schedule = [2, 3, 4, 5]
    benchmark.inputs = {
        seq_len: torch.arange(
            benchmark.batch_size * seq_len * benchmark.hidden,
            dtype=torch.float32,
        ).reshape(benchmark.batch_size, seq_len, benchmark.hidden)
        for seq_len in benchmark.sequence_schedule
    }
    benchmark.model = torch.nn.Identity()
    benchmark._compiled_model = lambda value: value + 1
    benchmark._verify_output_buffer = torch.empty(
        benchmark.batch_size * sum(benchmark.sequence_schedule) * benchmark.hidden,
        dtype=torch.float32,
    )
    benchmark._nvtx_range = lambda _name: nullcontext()
    return benchmark


def _small_cpu_regional_triton(benchmark_type):
    benchmark = benchmark_type()
    benchmark.device = torch.device("cpu")
    benchmark.batch_size = 2
    benchmark.hidden = 16
    benchmark.num_heads = 4
    benchmark.mlp_hidden = 32
    benchmark.sequence_schedule = [4, 8, 12, 16]
    return benchmark


@pytest.mark.parametrize("benchmark_type", REGIONAL_BENCHMARK_TYPES)
def test_regional_triton_setup_runs_three_passes_per_shape(
    benchmark_type, monkeypatch: pytest.MonkeyPatch
) -> None:
    benchmark = _small_cpu_regional_triton(benchmark_type)
    setup_shapes = []

    def record_compile(target, **_kwargs):
        target.register_forward_pre_hook(lambda _module, inputs: setup_shapes.append(inputs[0].shape[1]))
        return target

    monkeypatch.setattr(torch, "compile", record_compile)
    try:
        benchmark.setup()
        assert setup_shapes == benchmark.sequence_schedule * 3
    finally:
        benchmark.teardown()


def test_regional_triton_changes_compile_scope_for_the_same_block_and_weights(monkeypatch) -> None:
    compiled = []

    def record_compile(target, **options):
        compiled.append((target, options))
        return target

    monkeypatch.setattr(torch, "compile", record_compile)
    baseline, optimized = (_small_cpu_regional_triton(kind) for kind in REGIONAL_BENCHMARK_TYPES)
    try:
        with torch.random.fork_rng(devices=[]):
            for benchmark in (baseline, optimized):
                torch.manual_seed(42)
                benchmark.setup()
                for _ in benchmark.sequence_schedule:
                    benchmark.prepare_timed_iteration()
                    benchmark.benchmark_fn()
                    benchmark.finalize_iteration_metrics()
                benchmark.capture_verification_payload()
        assert type(baseline.model) is type(optimized.model)
        assert compiled[0][0] is baseline.model
        assert compiled[1][0] is optimized.model.mlp
        assert compiled[0][1] == compiled[1][1]
        baseline_inputs = baseline.get_verify_inputs()
        assert "parameter_0" in baseline_inputs
        assert hash_verification_inputs(baseline_inputs) == hash_verification_inputs(optimized.get_verify_inputs())
        torch.testing.assert_close(baseline.get_verify_output(), optimized.get_verify_output(), rtol=0, atol=0)
    finally:
        baseline.teardown()
        optimized.teardown()


@pytest.mark.parametrize("benchmark_type", REGIONAL_BENCHMARK_TYPES)
def test_regional_triton_verification_captures_every_scheduled_shape(
    benchmark_type,
) -> None:
    benchmark = _configure_regional_contract_control(benchmark_type)
    benchmark._verify_all_shapes = True

    benchmark.benchmark_fn()
    benchmark.capture_verification_payload()

    assert list(benchmark.get_verify_inputs()) == [
        "input_2",
        "input_3",
        "input_4",
        "input_5",
        "sequence_lengths",
    ]
    assert benchmark.get_verify_inputs()["sequence_lengths"].tolist() == [2, 3, 4, 5]
    expected = torch.cat(
        [
            (benchmark.inputs[seq_len] + 1).reshape(-1)
            for seq_len in benchmark.sequence_schedule
        ]
    )
    torch.testing.assert_close(benchmark.get_verify_output(), expected)

    benchmark.inputs[2].add_(3)
    benchmark.benchmark_fn()
    benchmark.capture_verification_payload()
    assert not torch.equal(benchmark.get_verify_output(), expected)


@pytest.mark.parametrize("benchmark_type", REGIONAL_BENCHMARK_TYPES)
def test_regional_triton_timing_keeps_one_shape_per_scheduled_iteration(
    benchmark_type,
) -> None:
    benchmark = _configure_regional_contract_control(benchmark_type)
    seen_shapes = []
    reused_output = torch.empty_like(benchmark.inputs[5]).reshape(-1)

    def record_shape(value: torch.Tensor) -> torch.Tensor:
        seen_shapes.append(tuple(value.shape))
        return reused_output[:value.numel()].view_as(value).copy_(value + len(seen_shapes))

    benchmark._compiled_model = record_shape
    benchmark._verify_all_shapes = False
    benchmark._step = 10

    for _ in range(8):
        benchmark.prepare_timed_iteration()
        benchmark.benchmark_fn()
        benchmark.finalize_iteration_metrics()
    benchmark.capture_verification_payload()

    assert seen_shapes == [
        (2, 4, 3),
        (2, 5, 3),
        (2, 2, 3),
        (2, 3, 3),
    ] * 2
    assert list(benchmark.get_verify_inputs()) == [
        "input_2",
        "input_3",
        "input_4",
        "input_5",
        "sequence_lengths",
    ]
    assert benchmark.get_verify_inputs()["sequence_lengths"].tolist() == [4, 5, 2, 3] * 2
    last_visit = {length: index for index, (_, length, _) in enumerate(seen_shapes, start=1)}
    torch.testing.assert_close(
        benchmark.get_verify_output(),
        torch.cat(
            [
                (benchmark.inputs[seq_len] + last_visit[seq_len]).reshape(-1)
                for seq_len in benchmark.sequence_schedule
            ]
        ),
    )
    assert benchmark.get_workload_metadata().tokens_per_iteration == 7


@pytest.mark.parametrize("benchmark_type", REGIONAL_BENCHMARK_TYPES)
def test_regional_triton_rejects_a_timed_subset_despite_full_warmup(benchmark_type) -> None:
    benchmark = _configure_regional_contract_control(benchmark_type)
    for _ in range(10):
        benchmark.benchmark_fn()
    for _ in range(2):
        benchmark.prepare_timed_iteration()
        benchmark.benchmark_fn()
        benchmark.finalize_iteration_metrics()

    assert benchmark._measured_sequence_lengths == [4, 5]
    with pytest.raises(RuntimeError, match=r"must cover every sequence bucket.*measured \[4, 5\]"):
        benchmark.capture_verification_payload()


@pytest.mark.parametrize("benchmark_type", REGIONAL_BENCHMARK_TYPES)
@pytest.mark.parametrize("prepare_next", [False, True])
def test_regional_triton_cannot_record_an_output_from_a_previous_timed_call(benchmark_type, prepare_next) -> None:
    benchmark = _configure_regional_contract_control(benchmark_type)
    benchmark.prepare_timed_iteration()
    benchmark.benchmark_fn()
    benchmark.finalize_iteration_metrics()
    if prepare_next:
        benchmark.prepare_timed_iteration()

    with pytest.raises(RuntimeError, match="Timed iteration must produce an output"):
        benchmark.finalize_iteration_metrics()


@pytest.mark.parametrize("benchmark_type", REGIONAL_BENCHMARK_TYPES)
def test_regional_triton_direct_verifier_jitter_keeps_all_shapes(
    benchmark_type, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cpu_compile = torch.compile
    monkeypatch.setattr(
        torch, "compile", lambda target, **kwargs: cpu_compile(target, **{**kwargs, "backend": "aot_eager"})
    )
    runner = VerifyRunner(cache_dir=tmp_path, persist_golden=False)

    passed, reason = runner._run_live_jitter_check(
        _small_cpu_regional_triton(benchmark_type), VerifyConfig(seed=20261128)
    )

    assert passed
    assert reason is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("benchmark_type", REGIONAL_BENCHMARK_TYPES)
def test_regional_triton_compiled_path_retains_timed_and_direct_shape_outputs(
    benchmark_type,
) -> None:
    benchmark = benchmark_type()
    benchmark.batch_size = 2
    benchmark.hidden = 128
    benchmark.num_heads = 4
    benchmark.mlp_hidden = 256
    benchmark.sequence_schedule = [16, 32, 48, 64]

    try:
        benchmark.setup()
        for _ in benchmark.sequence_schedule:
            benchmark.prepare_timed_iteration()
            benchmark.benchmark_fn()
            torch.cuda.synchronize()
            benchmark.finalize_iteration_metrics()
        benchmark.capture_verification_payload()
        expected_inputs = {
            *(f"input_{length}" for length in benchmark.sequence_schedule),
            *(f"parameter_{index}" for index, _ in enumerate(benchmark.model.parameters())),
            "sequence_lengths",
        }
        assert benchmark.get_verify_inputs().keys() == expected_inputs
        assert benchmark.get_verify_inputs()["sequence_lengths"].tolist() == benchmark.sequence_schedule

        benchmark._verify_all_shapes = True
        benchmark.benchmark_fn()
        torch.cuda.synchronize()
        benchmark.capture_verification_payload()

        assert benchmark.get_verify_inputs().keys() == expected_inputs
        assert benchmark.get_verify_inputs()["sequence_lengths"].tolist() == benchmark.sequence_schedule
        expected_numel = (
            benchmark.batch_size
            * sum(benchmark.sequence_schedule)
            * benchmark.hidden
        )
        output = benchmark.get_verify_output()
        assert output.numel() == expected_numel
        assert torch.isfinite(output).all()
    finally:
        benchmark.teardown()
