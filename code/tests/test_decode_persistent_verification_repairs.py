from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest
import torch

from labs.decode_optimization.decode_common import DecodeBenchmark
from labs.persistent_decode import (
    baseline_paged_kv_offload,
    baseline_paged_kv_offload_prefetch,
    optimized_paged_kv_offload,
    optimized_paged_kv_offload_prefetch,
)
from labs.persistent_decode.optimized_native_tma_prefill_decode import (
    OptimizedNativeTmaPrefillDecodeBenchmark,
)
from labs.persistent_decode.optimized_tma_prefill_decode import (
    OptimizedTmaPrefillDecodeBenchmark,
)
from labs.persistent_decode.paged_kv_offload_common import PagedKVOffloadBenchmark


def test_decode_lifecycle_collection_reset_restores_reusable_types() -> None:
    benchmark = object.__new__(DecodeBenchmark)
    benchmark._device = torch.device("cpu")
    for name in (
        "host_prompts",
        "gpu_prompts",
        "gpu_prompt_last_tokens",
        "host_payloads",
        "gpu_payloads",
        "_resident_prefill_states",
        "_copy_done_events",
        "_timing_events",
        "_timing_event_tuple",
        "_pending_iteration_events",
    ):
        setattr(benchmark, name, None)

    benchmark._reset_lifecycle_collections()

    for name in (
        "host_prompts",
        "gpu_prompts",
        "gpu_prompt_last_tokens",
        "host_payloads",
        "gpu_payloads",
        "_resident_prefill_states",
        "_copy_done_events",
    ):
        assert getattr(benchmark, name) == []
    assert benchmark._timing_events == {}
    assert benchmark._timing_event_tuple is None
    assert benchmark._pending_iteration_events is None


@pytest.mark.parametrize("reuse_device_prompt", [False, True])
def test_decode_payload_uses_live_prompt_and_complete_prefill_decode_states(
    reuse_device_prompt: bool,
) -> None:
    benchmark = object.__new__(DecodeBenchmark)
    benchmark._device = torch.device("cpu")
    benchmark.cfg = SimpleNamespace(
        batch_size=2,
        prefetch_batches=2,
        reuse_device_prompt=reuse_device_prompt,
    )
    benchmark.dtype = torch.bfloat16
    benchmark._fp8_enabled = False
    benchmark._tf32_enabled = False
    benchmark.parameter_count = 17
    benchmark.host_prompts = [
        torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int64),
        torch.tensor([[7, 8, 9], [10, 11, 12]], dtype=torch.int64),
    ]
    benchmark.gpu_prompts = [tensor.clone() for tensor in benchmark.host_prompts]
    benchmark.host_payloads = [
        torch.arange(4, dtype=torch.uint8),
        torch.arange(4, dtype=torch.uint8) + 4,
    ]
    benchmark.gpu_payloads = [tensor.clone() for tensor in benchmark.host_payloads]
    benchmark.gpu_prompt = benchmark.gpu_prompts[-1]
    benchmark.state_buffer = torch.arange(10, dtype=torch.bfloat16).reshape(2, 5)
    benchmark._last_prefill_state = torch.arange(
        10, 20, dtype=torch.bfloat16
    ).reshape(2, 5)
    benchmark._verification_output_buffer = torch.empty((2, 2, 5), dtype=torch.float32)
    benchmark.output = None

    benchmark.capture_verification_payload()

    inputs = benchmark.get_verify_inputs()
    expected_prompt = (
        benchmark.gpu_prompts[-1]
        if reuse_device_prompt
        else benchmark.host_prompts[-1]
    )
    expected_payload = (
        benchmark.gpu_payloads[-1]
        if reuse_device_prompt
        else benchmark.host_payloads[-1]
    )
    assert inputs["prompt"].data_ptr() == expected_prompt.data_ptr()
    assert inputs["payload"].data_ptr() == expected_payload.data_ptr()
    assert inputs["decode_seed_token"].data_ptr() == expected_prompt[:, -1:].data_ptr()
    inputs["decode_seed_token"].fill_(1)
    assert torch.equal(expected_prompt[:, -1], torch.ones(2, dtype=torch.int64))

    output = benchmark.get_verify_output()
    assert output.shape == (2, *benchmark.state_buffer.shape)
    assert output.dtype == torch.float32
    torch.testing.assert_close(output[0], benchmark._last_prefill_state.float())
    torch.testing.assert_close(output[1], benchmark.state_buffer.float())
    signature = benchmark.get_input_signature()
    assert signature.batch_size == 4
    assert signature.shapes["output"] == (2, 2, 5)
    assert next(iter(signature.shapes)) == "prompt"
    assert set(signature.shapes) == {"decode_seed_token", "prompt", "payload", "output"}


def test_paged_payload_uses_real_tensors_and_complete_attention_output() -> None:
    benchmark = object.__new__(PagedKVOffloadBenchmark)
    benchmark.cfg = SimpleNamespace(batch_size=2)
    benchmark.runtime_dtype = torch.float16
    benchmark._payload_fp8_enabled = False
    benchmark._payload_q = torch.zeros((2, 2, 3, 4), dtype=torch.float16)
    benchmark._payload_k = torch.zeros((2, 2, 5, 4), dtype=torch.float16)
    benchmark._payload_v = torch.zeros((2, 2, 5, 4), dtype=torch.float16)
    benchmark.output = torch.zeros((2, 2, 3, 4), dtype=torch.float16)
    benchmark._verify_output_buffer = torch.empty((2, 2, 3, 4), dtype=torch.float32)

    benchmark.capture_verification_payload()

    signature = benchmark.get_input_signature()
    assert set(signature.shapes) == {"q", "k", "v", "output"}
    assert signature.shapes["q"] == (2, 2, 3, 4)
    assert signature.shapes["output"] == (2, 2, 3, 4)
    assert benchmark.get_verify_output().numel() == benchmark.output.numel()


def test_paged_pairs_match_semantic_workload_and_precision() -> None:
    pairs = (
        (
            baseline_paged_kv_offload.get_benchmark().cfg,
            optimized_paged_kv_offload.get_benchmark().cfg,
        ),
        (
            baseline_paged_kv_offload_prefetch.get_benchmark().cfg,
            optimized_paged_kv_offload_prefetch.get_benchmark().cfg,
        ),
    )
    semantic_fields = (
        "batch_size",
        "num_heads",
        "head_dim",
        "max_seq_len",
        "page_tokens",
        "decode_tokens",
        "repeat_pages",
        "use_memmap",
        "prefer_fp8",
        "require_fused_fp8",
        "fallback_dtype",
    )
    for baseline, optimized in pairs:
        for name in semantic_fields:
            assert getattr(baseline, name) == getattr(optimized, name), name


@pytest.mark.parametrize(
    "benchmark_type",
    (OptimizedNativeTmaPrefillDecodeBenchmark, OptimizedTmaPrefillDecodeBenchmark),
)
def test_tma_decode_graph_is_fresh_for_each_setup(benchmark_type: type) -> None:
    init_source = inspect.getsource(benchmark_type.__init__)
    setup_source = inspect.getsource(benchmark_type.setup)
    teardown_source = inspect.getsource(benchmark_type.teardown)

    assert "decode_graph" in init_source and "= None" in init_source
    assert "self.decode_graph = torch.cuda.CUDAGraph()" in setup_source
    assert "self.decode_graph = None" in teardown_source


def test_native_tma_declares_every_side_stream() -> None:
    source = inspect.getsource(OptimizedNativeTmaPrefillDecodeBenchmark.get_custom_streams)
    assert "self.prefill_streams" in source
    assert "self.decode_stream" in source
