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
        self.call_count = 0
        self.drop_writes: set[int] = set()
        self.eager_replay_steps: int | None = None
        self.eager_output_slots: dict[int, torch.Tensor] = {}
        self.forced_outputs: dict[int, torch.Tensor] = {}

    def __call__(
        self,
        tokens: torch.Tensor,
        kv: torch.Tensor,
        mask: torch.Tensor | None,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        call_index = self.call_count
        self.call_count += 1
        self.requested_outputs.append(output)
        if output is None:
            if call_index in self.forced_outputs:
                output = self.forced_outputs[call_index]
            elif self.eager_replay_steps is None:
                output = torch.empty_like(tokens)
            else:
                replay_step = call_index % self.eager_replay_steps
                output = self.eager_output_slots.setdefault(
                    replay_step,
                    torch.empty_like(tokens),
                )
        if call_index not in self.drop_writes:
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
    expected_max_batch = max(baseline.DECODE_BUCKETS)
    assert eager.decode_kernel.fn.block_tables.shape[0] == expected_max_batch
    assert bucketed.decode_kernel.fn.block_tables.shape[0] == expected_max_batch
    assert eager.decode_kernel.fn.query_start_loc.numel() == expected_max_batch + 1
    assert bucketed.decode_kernel.fn.query_start_loc.numel() == expected_max_batch + 1
    assert all(output is None for output in eager.decode_kernel.fn.requested_outputs)
    assert all(output is not None for output in bucketed.decode_kernel.fn.requested_outputs)

    workspace = bucketed.workspaces[7]
    assert workspace.logits is not None
    assert tuple(workspace.logits.shape) == (len(trace), 7, hidden)
    retained_pointers = [
        logits.data_ptr() for logits in bucketed._last_logits if logits is not None
    ]
    assert len(set(retained_pointers)) == len(trace)
    element_size = eager.input_bank[7].element_size()
    expected_eager_output_bytes = sum(trace) * hidden * element_size
    expected_bucketed_output_bytes = sum(
        optimized.pick_bucket(batch_size) * hidden * element_size
        for batch_size in trace
    )
    assert eager_metrics.output_bytes == expected_eager_output_bytes
    assert first_bucketed_metrics.output_bytes == expected_bucketed_output_bytes
    assert workspace.output_bytes == expected_bucketed_output_bytes
    assert workspace.tokens_kv is not None
    input_bank_bytes = workspace.tokens_kv.numel() * workspace.tokens_kv.element_size()
    assert first_bucketed_metrics.output_bytes != workspace.output_bytes + input_bank_bytes

    second_bucketed_metrics = bucketed.run()
    second_pointers = [logits.data_ptr() for logits in bucketed._last_logits if logits is not None]
    assert second_pointers == retained_pointers
    assert second_bucketed_metrics.output_bytes == expected_bucketed_output_bytes
    bucketed.copy_active_logits(bucketed_output)
    torch.testing.assert_close(bucketed_output, eager_output, rtol=0.0, atol=0.0)


def test_baseline_rejects_reused_pointer_with_unpoisoned_tail(monkeypatch) -> None:
    monkeypatch.setattr(baseline, "build_decode_kernel", _fake_decode_kernel)
    driver = baseline.BaselineDecodeDriver(trace=[3], hidden=4, input_seed=42)
    storage = torch.zeros((3, 4), dtype=driver.input_bank[7].dtype)
    driver._last_logits[0] = storage[:1]
    driver.poison_output_slots()
    storage[:1].fill_(1)
    driver._last_logits[0] = storage

    with pytest.raises(RuntimeError, match="decode step 0 used unpoisoned output storage"):
        driver.require_complete_output_slots()


def test_decode_output_metric_is_explicitly_modeled() -> None:
    metrics = baseline.DecodeMetrics(output_bytes=2 * 1024 * 1024, compactions=7)

    rendered = baseline.format_metrics("baseline", metrics, backend="vllm")

    assert "modeled_output_mib=2.0" in rendered
    assert "allocator" not in rendered
    assert "modeled_compactions=7" in rendered
    assert ", compactions=" not in rendered
    for benchmark_type in (
        baseline.VLLMDecodeGraphsBenchmark,
        optimized.OptimizedVLLMDecodeGraphsBenchmark,
    ):
        benchmark = object.__new__(benchmark_type)
        benchmark._last_metrics = metrics
        custom_metrics = benchmark.get_custom_metrics()
        assert custom_metrics is not None
        assert custom_metrics["vllm_decode_graphs.modeled_output_mib"] == 2.0
        assert "vllm_decode_graphs.modeled_allocator_mb" not in custom_metrics
        assert "vllm_decode_graphs.allocator_mb" not in custom_metrics
        assert custom_metrics["vllm_decode_graphs.modeled_compactions"] == 7.0
        assert "vllm_decode_graphs.compactions" not in custom_metrics


def test_every_measured_replay_requires_all_active_output_slots(monkeypatch) -> None:
    monkeypatch.setattr(optimized, "build_decode_kernel", _fake_decode_kernel)
    benchmark = optimized.OptimizedVLLMDecodeGraphsBenchmark(steps=4, hidden=4, seed=17)
    benchmark.setup()
    try:
        assert benchmark._driver is not None
        kernel = benchmark._driver.decode_kernel.fn
        for _ in range(3):
            benchmark.prepare_timed_iteration()
            benchmark.benchmark_fn()
            benchmark.finalize_iteration_metrics()
            benchmark._driver.require_complete_output_slots()

        later_dropped_call = kernel.call_count + len(benchmark._trace) - 1
        kernel.drop_writes.add(later_dropped_call)
        benchmark.prepare_timed_iteration()
        benchmark.benchmark_fn()
        with pytest.raises(
            RuntimeError,
            match=r"decode step 3 left unwritten or non-finite active logits",
        ):
            benchmark.finalize_iteration_metrics()
    finally:
        benchmark.teardown()


def test_every_baseline_measured_replay_requires_fresh_active_outputs(monkeypatch) -> None:
    monkeypatch.setattr(baseline, "build_decode_kernel", _fake_decode_kernel)
    benchmark = baseline.VLLMDecodeGraphsBenchmark(steps=4, hidden=4, seed=17)
    benchmark.setup()
    try:
        assert benchmark._driver is not None
        kernel = benchmark._driver.decode_kernel.fn
        kernel.eager_replay_steps = len(benchmark._trace)
        benchmark.benchmark_fn()
        for _ in range(3):
            benchmark.prepare_timed_iteration()
            benchmark.benchmark_fn()
            benchmark.finalize_iteration_metrics()

        later_dropped_call = kernel.call_count + len(benchmark._trace) - 1
        kernel.drop_writes.add(later_dropped_call)
        benchmark.prepare_timed_iteration()
        benchmark.benchmark_fn()
        with pytest.raises(
            RuntimeError,
            match=r"decode step 3 left unwritten or non-finite active logits",
        ):
            benchmark.finalize_iteration_metrics()
    finally:
        benchmark.teardown()


def test_baseline_rejects_a_finite_stale_result_from_an_unpoisoned_allocator_slot(
    monkeypatch,
) -> None:
    monkeypatch.setattr(baseline, "build_decode_kernel", _fake_decode_kernel)
    benchmark = baseline.VLLMDecodeGraphsBenchmark(steps=4, hidden=4, seed=17)
    benchmark.setup()
    try:
        assert benchmark._driver is not None
        driver = benchmark._driver
        kernel = driver.decode_kernel.fn

        # Reproduce the harness warmup. These are the only allocations that the
        # freshness hook poisons before the measured replay.
        benchmark.benchmark_fn()
        warmup_slots = [logits for logits in driver._last_logits if logits is not None]
        assert len(warmup_slots) == len(benchmark._trace)
        benchmark.prepare_timed_iteration()

        measured_call = kernel.call_count
        for step_idx, slot in enumerate(warmup_slots[:-1]):
            kernel.forced_outputs[measured_call + step_idx] = slot

        _, tokens, kv = driver._trace_schedule[-1]
        wrong_allocator_slot = torch.add(tokens, kv)
        dropped_call = measured_call + len(benchmark._trace) - 1
        kernel.forced_outputs[dropped_call] = wrong_allocator_slot
        kernel.drop_writes.add(dropped_call)

        benchmark.benchmark_fn()

        # The old finite and exact-output checks accept this stale but numerically
        # correct tensor. Its allocation was never part of the poisoned warm state.
        assert driver._last_logits[-1] is wrong_allocator_slot
        assert torch.isfinite(wrong_allocator_slot).all()
        torch.testing.assert_close(
            wrong_allocator_slot,
            torch.add(tokens, kv),
            rtol=0.0,
            atol=0.0,
        )
        with pytest.raises(
            RuntimeError,
            match=r"decode step 3 used unpoisoned output storage",
        ):
            benchmark.finalize_iteration_metrics()
    finally:
        benchmark.teardown()
