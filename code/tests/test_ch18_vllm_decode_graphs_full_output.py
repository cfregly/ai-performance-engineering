from __future__ import annotations

from pathlib import Path

import pytest
import torch

from ch18.baseline_vllm_decode_graphs import NaiveKVLayout, VLLMDecodeGraphsBenchmark
from ch18.optimized_vllm_decode_graphs import (
    BucketWorkspace,
    LazyKVLayout,
    OptimizedVLLMDecodeGraphsBenchmark,
)
from ch18.vllm_decode_graphs_common import (
    build_decode_input_bank,
    copy_active_decode_logits,
    copy_active_seq_lens,
    decode_verification_inputs,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _contains_tensor(value: object) -> bool:
    if isinstance(value, torch.Tensor):
        return True
    if isinstance(value, dict):
        return any(_contains_tensor(item) for item in value.values())
    if isinstance(value, (list, tuple, set)):
        return any(_contains_tensor(item) for item in value)
    if hasattr(value, "__dict__"):
        return _contains_tensor(vars(value))
    return False


def test_decode_compaction_models_track_counts_without_tensor_traffic() -> None:
    eager = NaiveKVLayout()
    lazy = LazyKVLayout()

    assert eager.simulate_step(tokens_written=3) == 4
    assert all(block.used == 0 for block in eager.blocks)

    for _ in range(6):
        assert lazy.simulate_step(tokens_written=1) == 0
    assert lazy.simulate_step(tokens_written=1) == 4
    assert all(block.used == 0 and block.age == 0 for block in lazy.blocks)
    assert [block.capacity for block in eager.blocks] == [
        block.capacity for block in lazy.blocks
    ]

    assert _contains_tensor({"scratch": [torch.empty(1)]})
    assert not _contains_tensor(eager)
    assert not _contains_tensor(lazy)


def test_bucket_input_bank_is_matched_and_does_not_replace_global_rng_state() -> None:
    torch.manual_seed(1042)
    rng_state = torch.random.get_rng_state().clone()

    first = build_decode_input_bank(
        buckets=(3, 5),
        hidden=4,
        device="cpu",
        dtype=torch.float32,
        seed=1042,
    )
    second = build_decode_input_bank(
        buckets=(3, 5),
        hidden=4,
        device="cpu",
        dtype=torch.float32,
        seed=1042,
    )
    fresh = build_decode_input_bank(
        buckets=(3, 5),
        hidden=4,
        device="cpu",
        dtype=torch.float32,
        seed=2042,
    )

    assert torch.equal(torch.random.get_rng_state(), rng_state)
    assert all(torch.equal(first[bucket], second[bucket]) for bucket in first)
    assert any(not torch.equal(first[bucket], fresh[bucket]) for bucket in first)
    assert all(bool((first[bucket][0].abs() <= 7.5).all()) for bucket in first)


def test_active_logit_capture_checks_all_requests_and_only_excludes_padded_lanes() -> None:
    baseline_logits = (
        torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
        torch.tensor([[5.0, 6.0]]),
    )
    baseline_layouts = (
        torch.tensor([16, 16], dtype=torch.int32),
        torch.tensor([16], dtype=torch.int32),
    )
    optimized_logits = (
        torch.tensor([[1.0, 2.0], [3.0, 4.0], [999.0, 999.0]]),
        torch.tensor([[5.0, 6.0], [999.0, 999.0]]),
    )
    optimized_layouts = (
        torch.tensor([16, 16, 0], dtype=torch.int32),
        torch.tensor([16, 0], dtype=torch.int32),
    )
    expected = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])

    baseline_output = torch.empty_like(expected)
    optimized_output = torch.empty_like(expected)
    copy_active_decode_logits(baseline_logits, baseline_layouts, baseline_output)
    copy_active_decode_logits(optimized_logits, optimized_layouts, optimized_output)

    torch.testing.assert_close(baseline_output, expected, rtol=0.0, atol=0.0)
    torch.testing.assert_close(optimized_output, expected, rtol=0.0, atol=0.0)
    torch.testing.assert_close(optimized_output, baseline_output, rtol=0.0, atol=0.0)

    active_seq_lens = torch.empty(3, dtype=torch.int32)
    copy_active_seq_lens(optimized_layouts, active_seq_lens)
    torch.testing.assert_close(
        active_seq_lens,
        torch.full((3,), 16, dtype=torch.int32),
        rtol=0.0,
        atol=0.0,
    )


def test_bucket_workspace_reuses_the_supplied_live_inputs() -> None:
    tokens_kv = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    workspace = BucketWorkspace(
        batch=3,
        hidden=4,
        device="cpu",
        tokens_kv=tokens_kv,
    )

    workspace.ensure()

    assert workspace.tokens is not None
    assert workspace.kv is not None
    assert workspace.tokens.data_ptr() == tokens_kv[0].data_ptr()
    assert workspace.kv.data_ptr() == tokens_kv[1].data_ptr()
    torch.testing.assert_close(workspace.tokens, tokens_kv[0], rtol=0.0, atol=0.0)
    torch.testing.assert_close(workspace.kv, tokens_kv[1], rtol=0.0, atol=0.0)


class _KernelInputs:
    def __init__(self) -> None:
        self.key_cache = torch.arange(4, dtype=torch.float32)
        self.value_cache = torch.arange(4, dtype=torch.float32) + 10
        self.block_tables = torch.arange(6, dtype=torch.int32).reshape(3, 2)
        self.query_start_loc = torch.arange(4, dtype=torch.int32)


def test_verification_inputs_include_live_banks_and_attention_state() -> None:
    input_bank = {3: torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)}
    kernel = _KernelInputs()
    trace = torch.tensor([2, 1], dtype=torch.int64)
    active_seq_lens = torch.tensor([16, 16, 16], dtype=torch.int32)

    inputs = decode_verification_inputs(
        trace=trace,
        input_bank=input_bank,
        active_seq_lens=active_seq_lens,
        vllm_kernel=kernel,
    )

    assert list(inputs) == [
        "trace",
        "active_seq_lens",
        "tokens_bucket_03",
        "key_cache",
        "value_cache",
        "block_tables",
        "query_start_loc",
    ]
    assert inputs["tokens_bucket_03"].data_ptr() == input_bank[3][0].data_ptr()
    assert inputs["key_cache"].data_ptr() == kernel.key_cache.data_ptr()


@pytest.mark.parametrize(
    "filename",
    ("baseline_vllm_decode_graphs.py", "optimized_vllm_decode_graphs.py"),
)
def test_decode_wrappers_publish_full_active_fp16_logits(filename: str) -> None:
    source = (REPO_ROOT / "ch18" / filename).read_text(encoding="utf-8")
    setup_section = source.split("def setup", maxsplit=1)[1].split(
        "def benchmark_fn",
        maxsplit=1,
    )[0]
    capture_section = source.split("def capture_verification_payload", maxsplit=1)[1].split(
        "def teardown",
        maxsplit=1,
    )[0]

    assert "torch.manual_seed(" not in setup_section
    assert "active_decode_output_numel(self._trace, self.hidden)" in setup_section
    assert "self._driver.copy_active_logits(self._output_tensor)" in capture_section
    assert "self._driver.copy_active_seq_lens(self._active_seq_lens_tensor)" in capture_section
    assert "inputs=self._driver.verification_inputs(" in capture_section
    assert "batch_size=int(sum(self._trace))" in capture_section
    assert '"fp16": True' in capture_section
    assert "output_tolerance=(0.0, 0.0)" in capture_section
    assert 'f"tokens_bucket_{bucket:02d}": TOKEN_JITTER_BOUNDS' in source
    assert "_payload_output_values" not in source


@pytest.mark.parametrize(
    "benchmark_type",
    (VLLMDecodeGraphsBenchmark, OptimizedVLLMDecodeGraphsBenchmark),
)
def test_decode_capture_publishes_the_driver_logits(
    benchmark_type: type[VLLMDecodeGraphsBenchmark] | type[OptimizedVLLMDecodeGraphsBenchmark],
) -> None:
    expected = torch.arange(6, dtype=torch.float16)
    trace = torch.tensor([2, 1], dtype=torch.int64)
    active_seq_lens = torch.tensor([16, 16, 16], dtype=torch.int32)

    class _Driver:
        def require_complete_output_slots(self) -> None:
            return None

        def copy_active_logits(self, output: torch.Tensor) -> torch.Tensor:
            output.copy_(expected)
            return output

        def copy_active_seq_lens(self, output: torch.Tensor) -> torch.Tensor:
            output.copy_(active_seq_lens)
            return output

        def verification_inputs(
            self,
            trace_input: torch.Tensor,
            active_seq_lens_input: torch.Tensor,
        ) -> dict[str, torch.Tensor]:
            return {
                "trace": trace_input,
                "active_seq_lens": active_seq_lens_input,
            }

    benchmark = object.__new__(benchmark_type)
    benchmark._trace = [2, 1]
    benchmark._driver = _Driver()
    benchmark._last_metrics = object()
    benchmark._output_tensor = torch.empty_like(expected)
    benchmark._trace_tensor = trace
    benchmark._active_seq_lens_tensor = torch.empty_like(active_seq_lens)
    benchmark._verification_payload = None
    benchmark.output = None

    benchmark.capture_verification_payload()

    torch.testing.assert_close(benchmark.get_verify_output(), expected, rtol=0.0, atol=0.0)
    assert benchmark.get_output_tolerance() == (0.0, 0.0)
    assert benchmark.get_input_signature().batch_size == 3
