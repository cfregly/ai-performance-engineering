from __future__ import annotations

import pytest
import torch

from ch18 import baseline_vllm_decode_graphs as baseline
from ch18 import optimized_vllm_decode_graphs as optimized
from ch18.decode_kernels import DecodeKernel, VLLMDecodeKernel


class _FakeVLLMKernel:
    def __init__(self, hidden: int, max_batch: int) -> None:
        self.block_size = 16
        self.key_cache = torch.zeros((1, 1, 1, hidden), dtype=torch.float16)
        self.value_cache = torch.zeros_like(self.key_cache)
        self.block_tables = torch.zeros((max_batch, 1), dtype=torch.int32)
        self.query_start_loc = torch.arange(max_batch + 1, dtype=torch.int32)
        self.seq_lens = torch.full((max_batch,), self.block_size, dtype=torch.int32)
        self.requested_outputs: list[torch.Tensor | None] = []

    def __call__(
        self,
        tokens: torch.Tensor,
        kv: torch.Tensor,
        mask: torch.Tensor | None,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self.requested_outputs.append(output)
        if output is None:
            output = torch.empty_like(tokens)
        torch.add(tokens, kv, out=output)
        if mask is not None:
            output.masked_fill_(~mask[:, None], float("-inf"))
        return output


def _fake_decode_kernel(hidden: int, *, max_batch: int, **_kwargs) -> DecodeKernel:
    return DecodeKernel(fn=_FakeVLLMKernel(hidden, max_batch), backend="vllm")


def test_vllm_decode_kernel_writes_the_supplied_output_without_allocating(monkeypatch) -> None:
    kernel = object.__new__(VLLMDecodeKernel)
    kernel.device = "cpu"
    kernel.hidden = 4
    kernel.num_heads = 1
    kernel.head_size = 4
    kernel.scale = 0.5
    kernel.max_batch = 2
    kernel.block_size = 16
    kernel.key_cache = torch.zeros((1, 16, 1, 4), dtype=torch.float16)
    kernel.value_cache = torch.zeros_like(kernel.key_cache)
    kernel.block_tables = torch.zeros((2, 1), dtype=torch.int32)
    kernel.seq_lens = torch.full((2,), 16, dtype=torch.int32)
    kernel.query_start_loc = torch.arange(3, dtype=torch.int32)

    expected = torch.arange(8, dtype=torch.float16).reshape(2, 1, 4)
    observed = {}

    def unified_attention(**kwargs) -> None:
        observed["out"] = kwargs["out"]
        kwargs["out"].copy_(expected)

    kernel._unified_attention = unified_attention
    output = torch.empty((2, 4), dtype=torch.float16)
    tokens = torch.zeros_like(output)
    kv = torch.zeros_like(output)

    monkeypatch.setattr(
        torch,
        "empty",
        lambda *_args, **_kwargs: pytest.fail("supplied decode output must be reused"),
    )
    result = kernel(tokens, kv, None, output)

    assert observed["out"].data_ptr() == output.data_ptr()
    assert result.data_ptr() == output.data_ptr()
    torch.testing.assert_close(result, expected.view(2, 4), rtol=0.0, atol=0.0)


def test_bucketed_decode_reuses_distinct_output_slots_and_matches_eager_active_work(
    monkeypatch,
) -> None:
    monkeypatch.setattr(baseline, "build_decode_kernel", _fake_decode_kernel)
    monkeypatch.setattr(optimized, "build_decode_kernel", _fake_decode_kernel)
    trace = [3, 5, 3]
    hidden = 4
    input_seed = 1042

    eager = baseline.BaselineDecodeDriver(
        trace=trace,
        hidden=hidden,
        input_seed=input_seed,
    )
    bucketed = optimized.OptimizedDecodeDriver(
        trace=trace,
        hidden=hidden,
        input_seed=input_seed,
    )

    eager_metrics = eager.run()
    first_bucketed_metrics = bucketed.run()
    eager_output = torch.empty(sum(trace) * hidden, dtype=eager.input_bank[7].dtype)
    bucketed_output = torch.empty_like(eager_output)
    eager.copy_active_logits(eager_output)
    bucketed.copy_active_logits(bucketed_output)

    torch.testing.assert_close(bucketed_output, eager_output, rtol=0.0, atol=0.0)
    assert all(output is None for output in eager.decode_kernel.fn.requested_outputs)
    assert all(output is not None for output in bucketed.decode_kernel.fn.requested_outputs)

    workspace = bucketed.workspaces[7]
    assert workspace.logits is not None
    assert tuple(workspace.logits.shape) == (len(trace), 7, hidden)
    retained_pointers = [
        logits.data_ptr() for logits in bucketed._last_logits if logits is not None
    ]
    assert len(set(retained_pointers)) == len(trace)
    assert first_bucketed_metrics.allocator_bytes == workspace.bytes
    assert eager_metrics.allocator_bytes == sum(trace) * hidden * eager.input_bank[7].element_size()

    second_bucketed_metrics = bucketed.run()
    second_pointers = [logits.data_ptr() for logits in bucketed._last_logits if logits is not None]
    assert second_pointers == retained_pointers
    assert second_bucketed_metrics.allocator_bytes == 0
    bucketed.copy_active_logits(bucketed_output)
    torch.testing.assert_close(bucketed_output, eager_output, rtol=0.0, atol=0.0)


def test_decode_allocator_metric_is_explicitly_modeled() -> None:
    metrics = baseline.DecodeMetrics(allocator_bytes=2 * 1024 * 1024)

    rendered = baseline.format_metrics("baseline", metrics, backend="vllm")

    assert "modeled_allocator_mb=2.0" in rendered
    assert ", allocator_mb=" not in rendered
    for benchmark_type in (
        baseline.VLLMDecodeGraphsBenchmark,
        optimized.OptimizedVLLMDecodeGraphsBenchmark,
    ):
        benchmark = object.__new__(benchmark_type)
        benchmark._last_metrics = metrics
        custom_metrics = benchmark.get_custom_metrics()
        assert custom_metrics is not None
        assert custom_metrics["vllm_decode_graphs.modeled_allocator_mb"] == 2.0
        assert "vllm_decode_graphs.allocator_mb" not in custom_metrics
