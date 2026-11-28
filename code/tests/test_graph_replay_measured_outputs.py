"""Warmup results cannot qualify as output from a measured graph replay."""

from types import SimpleNamespace

import pytest
import torch

from ch09.optimized_compute_bound import OptimizedComputeBoundBenchmark
from ch16 import optimized_piece_graphs, optimized_regional_compilation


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
