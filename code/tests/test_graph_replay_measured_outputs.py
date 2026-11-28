"""Warmup results cannot qualify as output from a measured graph replay."""

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest
import torch

from ch09.optimized_compute_bound import OptimizedComputeBoundBenchmark
from ch16 import optimized_piece_graphs, optimized_regional_compilation
from core.harness.benchmark_harness import BenchmarkConfig, BenchmarkHarness


@pytest.mark.parametrize("replayed", [False, True])
def test_compute_bound_checks_the_measured_output(replayed):
    benchmark = OptimizedComputeBoundBenchmark()
    benchmark.device = torch.device("cpu")
    benchmark.model = torch.nn.Linear(4, 4)
    benchmark.input = torch.arange(4, dtype=torch.float32)
    benchmark._static_output = benchmark.model(benchmark.input).detach()
    benchmark._verify_output_buffer = torch.empty_like(benchmark._static_output)

    def replay():
        if replayed:
            benchmark._static_output.copy_(benchmark.model(benchmark.input))

    benchmark._graph = SimpleNamespace(replay=replay)
    benchmark.prepare_timed_iteration()
    benchmark.benchmark_fn()
    if replayed:
        benchmark.capture_verification_payload()
        assert "parameter_0" in benchmark.get_verify_inputs()
    else:
        with pytest.raises(RuntimeError, match="did not write its full output"):
            benchmark.capture_verification_payload()


@pytest.mark.parametrize("omitted_region", [None, "head", "tail"])
def test_piece_graphs_cannot_reuse_either_warmed_region(monkeypatch, omitted_region):
    monkeypatch.setattr(optimized_piece_graphs, "resolve_device", lambda: torch.device("cpu"))
    benchmark = optimized_piece_graphs.OptimizedPieceGraphsBenchmark()
    benchmark.model = torch.nn.Linear(2, 2)
    benchmark.seq_len = 3
    values = torch.arange(6, dtype=torch.float32).reshape(1, 3, 2)
    benchmark._verify_input = values
    benchmark._verify_output_buffer = torch.empty_like(values)
    head_input, tail_input = torch.empty_like(values), torch.empty_like(values)
    head_output, tail_output = values + 1, (values + 1) * 2

    def head_replay():
        if omitted_region != "head":
            head_output.copy_(head_input + 1)

    def tail_replay():
        if omitted_region != "tail":
            tail_output.copy_(tail_input * 2)

    benchmark.graph_cache[3] = (
        (SimpleNamespace(replay=head_replay), head_input, head_output),
        (SimpleNamespace(replay=tail_replay), tail_input, tail_output),
    )
    benchmark.prepare_timed_iteration()
    benchmark.benchmark_fn()
    if omitted_region is None:
        benchmark.capture_verification_payload()
        torch.testing.assert_close(benchmark.get_verify_output(), (values + 1) * 2)
    else:
        with pytest.raises(RuntimeError, match="piece graphs did not write a finite output"):
            benchmark.capture_verification_payload()


def test_regional_replay_cannot_reuse_warmup_output(monkeypatch):
    monkeypatch.setattr(optimized_regional_compilation, "resolve_device", lambda: torch.device("cpu"))
    benchmark = optimized_regional_compilation.OptimizedRegionalCompilationBenchmark()
    benchmark.model = torch.nn.Linear(2, 2)
    values = torch.arange(6, dtype=torch.float32).reshape(1, 3, 2)
    benchmark.sequence_schedule = [3]
    benchmark._verify_input = values
    benchmark._verify_output_buffer = torch.empty_like(values)
    benchmark.graph_cache[3] = (SimpleNamespace(replay=lambda: None), values, values.clone())
    benchmark.prepare_timed_iteration()
    benchmark.benchmark_fn()
    with pytest.raises(RuntimeError, match="regional compilation replay did not write a finite output"):
        benchmark.capture_verification_payload()


def test_regional_capture_uses_the_warmed_compiled_forward(monkeypatch):
    monkeypatch.setattr(optimized_regional_compilation, "resolve_device", lambda: torch.device("cpu"))
    benchmark = optimized_regional_compilation.OptimizedRegionalCompilationBenchmark()
    benchmark.choice = {"n_layers": 2, "d_model": 8, "d_ff": 16, "seq_len": 4}
    compiled_subgraphs = []
    calls = []
    capturing = False

    def trace(graph_module, _inputs):
        assert not capturing, "The compiled forward must specialize before CUDA capture"
        compiled_subgraphs.extend(
            node.args[1] for node in graph_module.graph.nodes
            if node.target is torch.ops.higher_order.invoke_subgraph
        )
        return graph_module.forward

    def compile_on_cpu(model, **kwargs):
        assert kwargs.pop("backend") == "inductor"
        assert kwargs.pop("options") == {"triton.cudagraphs": False}
        compiled = torch.compile(model, backend=trace, **kwargs)

        def forward(values):
            calls.append("capture" if capturing else "warmup")
            return compiled(values)

        return forward

    @contextmanager
    def mock_capture(_graph, *, stream):
        nonlocal capturing
        capturing = True
        try:
            yield
        finally:
            capturing = False

    mock_event = SimpleNamespace(
        record=lambda _stream: None, synchronize=lambda: None, elapsed_time=lambda _other: 0.0
    )
    mock_stream = SimpleNamespace(wait_stream=lambda _stream: None, synchronize=lambda: None)
    monkeypatch.setattr(optimized_regional_compilation, "compile_model", compile_on_cpu)
    monkeypatch.setattr(torch, "autocast", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kwargs: mock_stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _device: mock_stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda _stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "Event", lambda **kwargs: mock_event)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", SimpleNamespace)
    monkeypatch.setattr(torch.cuda, "graph", mock_capture)

    benchmark.setup()

    assert calls == ["warmup", "capture"]
    assert len(compiled_subgraphs) == 2
    assert compiled_subgraphs[0] == compiled_subgraphs[1]
    _graph, values, output = benchmark.graph_cache[4]
    with torch.inference_mode():
        torch.testing.assert_close(output, benchmark.model(values))
    benchmark.teardown()


def test_regional_demo_compares_the_measured_output(monkeypatch):
    monkeypatch.setattr(optimized_regional_compilation, "resolve_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(torch, "autocast", lambda *args, **kwargs: nullcontext())
    benchmark = optimized_regional_compilation.OptimizedRegionalCompilationBenchmark()
    benchmark.model = torch.nn.Identity()
    benchmark.sequence_schedule = [3]
    values = torch.arange(6, dtype=torch.float32).reshape(1, 3, 2)
    benchmark._verify_input = values
    output = values.clone()
    graph = SimpleNamespace(replay=lambda: output.copy_(values + 10))
    benchmark.graph_cache[3] = (graph, values, output)
    with pytest.raises(AssertionError):
        benchmark.run(compare_eager=True)
    graph.replay = lambda: output.copy_(values)
    torch.testing.assert_close(benchmark.run(compare_eager=True), values)



@pytest.mark.parametrize("profiled", (False, True), ids=("timing", "profile-timing"))
@pytest.mark.parametrize("replace_bucket", (False, True), ids=("unwritten-tail", "replaced-bucket"))
def test_regional_timing_checks_each_bucket_before_the_next_launch(
    monkeypatch, tmp_path, profiled: bool, replace_bucket: bool
) -> None:
    monkeypatch.setattr(optimized_regional_compilation, "resolve_device", lambda: torch.device("cpu"))
    benchmark = optimized_regional_compilation.OptimizedRegionalCompilationBenchmark()
    benchmark.model = torch.nn.Identity()
    benchmark.sequence_schedule = [3, 5]
    benchmark._sequence_schedule_len = len(benchmark.sequence_schedule)
    benchmark.max_seq_len = 5
    benchmark._verify_input = torch.arange(10, dtype=torch.float32).reshape(1, 5, 2)
    benchmark._verify_output_buffer = torch.empty_like(benchmark._verify_input)
    measured_buckets = []

    def make_replay(seq_len, inputs, output):
        def replay():
            if torch.isnan(output).any():
                measured_buckets.append(seq_len)
                if seq_len == 3:
                    if replace_bucket:
                        graph = benchmark.graph_cache[seq_len][0]
                        benchmark.graph_cache[seq_len] = (graph, inputs, inputs.clone())
                    else:
                        output[:, :-1].copy_(inputs[:, :-1])
                    return
            output.copy_(inputs)
        return replay

    for seq_len in benchmark.sequence_schedule:
        inputs = benchmark._input_view_for(seq_len)
        output = torch.zeros_like(inputs)
        graph = SimpleNamespace(replay=make_replay(seq_len, inputs, output))
        benchmark.graph_cache[seq_len] = (graph, inputs, output)
        benchmark.benchmark_fn()
        torch.testing.assert_close(output, inputs)

    config = BenchmarkConfig(
        device=torch.device("cpu"), iterations=3, warmup=5, use_subprocess=False,
        enable_profiling=profiled, profiling_output_dir=str(tmp_path),
        enable_memory_tracking=False, enforce_environment_validation=False,
    )
    harness = BenchmarkHarness(config=config)
    harness._ensure_runtime_initialized()
    time_benchmark = (
        harness._benchmark_with_profiling if profiled else harness._benchmark_without_profiling
    )
    expected = "did not retain the scheduled bucket" if replace_bucket else "did not write a finite output"
    with pytest.raises(RuntimeError, match=expected):
        time_benchmark(benchmark.benchmark_fn, config)

    assert measured_buckets == [3]
    torch.testing.assert_close(benchmark.run(), benchmark._verify_input)
    assert measured_buckets == [3, 5]
    benchmark.capture_verification_payload()
    torch.testing.assert_close(benchmark.get_verify_output(), benchmark._verify_input)
