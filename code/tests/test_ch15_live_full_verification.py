"""Live-input and complete-output controls for the repaired Chapter 15 pairs."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from ch15.baseline_kv_cache_nvlink_pool import BaselineKVCacheLocalOnlyBenchmark
from ch15.baseline_moe_overlap import BaselineMoeOverlapBenchmark
from ch15.baseline_moe_routing_topology_aware import BaselineMoERoutingTopologyAwareBenchmark
from ch15.baseline_wide_ep import BaselineWideEPBenchmark
from ch15.moe_comm_exchange_benchmarks import MoeCommExchangeBenchmark
from ch15.moe_overlap_local_route_common import MoeOverlapLocalRouteBenchmark
from ch15.moe_routing_benchmark_common import SharedExpertMoEBenchmarkBase
from ch15.moe_routing_benchmark_common import (
    dispatch_shared_expert_fixed_microbatches,
)
from ch15.optimized_kv_cache_nvlink_pool import OptimizedKVCacheNvlinkPoolBenchmark
from ch15.optimized_moe_overlap_shared_expert import OptimizedMoeOverlapSharedExpertBenchmark
from ch15.optimized_moe_routing_topology_aware import OptimizedMoERoutingTopologyAwareBenchmark
from ch15.optimized_wide_ep import OptimizedWideEPBenchmark
from ch15.prefill_decode_disagg_common import (
    PrefillDecodeDisaggBenchmark,
    PrefillDecodeDisaggConfig,
)
from core.benchmark.verification import hash_verification_inputs
from core.benchmark.verified_comparison import require_matching_python_inputs


def _base_moe_payload(benchmark) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    benchmark.batch = 3
    benchmark.seq = 3
    benchmark.hidden_size = 300
    benchmark.num_experts = 4
    tokens = torch.arange(
        benchmark.batch * benchmark.seq * benchmark.hidden_size,
        dtype=torch.float32,
    ).reshape(benchmark.batch, benchmark.seq, benchmark.hidden_size).to(torch.bfloat16)
    expert_ids = torch.arange(benchmark.batch * benchmark.seq, dtype=torch.int64).reshape(
        benchmark.batch,
        benchmark.seq,
    ) % benchmark.num_experts
    output = (tokens + 1).to(torch.bfloat16)
    benchmark.inputs = tokens
    benchmark.expert_ids = expert_ids
    benchmark.output = output
    benchmark._payload_parameter_count = 0

    # Legacy sampled-payload fields keep the pre-repair code executable so the
    # regression can demonstrate that its payload is incomplete and detached.
    benchmark._verify_probe = tokens[:1, :1, :256].detach().clone()
    benchmark._verify_meta = torch.zeros(benchmark.num_experts, dtype=torch.int8)
    benchmark._verify_output_buffer = torch.empty((2, 2, 256), dtype=torch.float32)
    return tokens, expert_ids, output


@pytest.mark.parametrize(
    "factory",
    (
        SharedExpertMoEBenchmarkBase,
        BaselineMoeOverlapBenchmark,
        OptimizedMoeOverlapSharedExpertBenchmark,
        lambda: MoeOverlapLocalRouteBenchmark(variant="local_direct", label="cpu_control"),
        BaselineWideEPBenchmark,
        OptimizedWideEPBenchmark,
    ),
)
def test_moe_payloads_alias_live_tokens_and_retain_complete_output(
    factory: Callable[[], object],
) -> None:
    benchmark = factory()
    tokens, expert_ids, output = _base_moe_payload(benchmark)
    output[-1, -1, -1] = 123

    benchmark.capture_verification_payload()

    payload_inputs = benchmark.get_verify_inputs()
    payload_output = benchmark.get_verify_output()
    assert payload_inputs["tokens"].data_ptr() == tokens.data_ptr()
    assert payload_inputs["expert_ids"].data_ptr() == expert_ids.data_ptr()
    assert payload_output.shape == output.shape
    assert payload_output.numel() == output.numel()
    assert payload_output[-1, -1, -1] == 123


@pytest.mark.parametrize(
    "benchmark_type",
    (BaselineKVCacheLocalOnlyBenchmark, OptimizedKVCacheNvlinkPoolBenchmark),
)
def test_kv_cache_payload_aliases_every_live_decode_input_and_all_step_outputs(
    benchmark_type,
) -> None:
    benchmark = benchmark_type()
    benchmark.batch = 2
    benchmark.seq_len = 3
    benchmark.hidden = 4
    benchmark.model = torch.nn.Identity()
    benchmark._payload_parameter_count = 0
    benchmark._query_steps = torch.arange(24, dtype=torch.float32).reshape(3, 2, 1, 4)
    benchmark._key_steps = benchmark._query_steps + 100
    benchmark._value_steps = benchmark._query_steps + 200
    benchmark._verify_q = benchmark._query_steps[0, :1].detach().clone()
    benchmark.output = benchmark._query_steps + 300

    benchmark.capture_verification_payload()

    payload_inputs = benchmark.get_verify_inputs()
    payload_output = benchmark.get_verify_output()
    assert payload_inputs["q"].data_ptr() == benchmark._query_steps.data_ptr()
    assert payload_inputs["k"].data_ptr() == benchmark._key_steps.data_ptr()
    assert payload_inputs["v"].data_ptr() == benchmark._value_steps.data_ptr()
    assert payload_output.shape == (3, 2, 1, 4)
    assert payload_output[-1, -1, -1, -1] == benchmark.output[-1, -1, -1, -1]


def test_hierarchical_exchange_payload_aliases_route_packed_live_input() -> None:
    benchmark = MoeCommExchangeBenchmark(variant="hierarchical", label="cpu_control")
    benchmark.batch = 2
    benchmark.seq = 3
    benchmark.hidden_size = 4
    benchmark.inputs = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    benchmark.expert_ids = torch.arange(6, dtype=torch.int64).reshape(2, 3)
    benchmark.output = benchmark.inputs + 1
    benchmark._payload_parameter_count = 0
    packed = benchmark.inputs.reshape(-1, 4).flip(0).clone()
    benchmark._hierarchical_cpu_sorted = packed

    benchmark.capture_verification_payload()

    payload_tokens = benchmark.get_verify_inputs()["tokens"]
    assert payload_tokens.shape == benchmark.inputs.shape
    assert payload_tokens.data_ptr() == packed.data_ptr()


def test_prefill_decode_payload_aliases_live_requests_and_retains_every_output() -> None:
    cfg = PrefillDecodeDisaggConfig(
        batch_size=3,
        prefill_length=2,
        decode_length=1,
        hidden_size=5,
    )
    benchmark = PrefillDecodeDisaggBenchmark(
        use_host_staging=False,
        multi_gpu=False,
        label="cpu_control",
        cfg=cfg,
    )
    requests = torch.arange(30, dtype=torch.float32).reshape(3, 2, 5).to(torch.bfloat16)
    benchmark.prefill_inputs = [requests]
    benchmark._output_shards = [
        torch.full((1, 5), float(index), dtype=torch.bfloat16)
        for index in range(3)
    ]
    benchmark._output_shard_count = len(benchmark._output_shards)
    benchmark._parameter_count = 0
    benchmark._verify_probe = requests[:1, :1].detach().clone()
    benchmark._verify_output_stack = torch.empty((2, 5), dtype=torch.bfloat16)
    benchmark._verify_output_buffer = torch.empty((3, 1, 5), dtype=torch.float32)

    benchmark.capture_verification_payload()

    payload_inputs = benchmark.get_verify_inputs()
    payload_output = benchmark.get_verify_output()
    assert payload_inputs["prefill_input_0"].data_ptr() == requests.data_ptr()
    assert payload_output.shape == (3, 1, 5)
    torch.testing.assert_close(
        payload_output,
        torch.stack(benchmark._output_shards).float(),
        rtol=0.0,
        atol=0.0,
    )


class _RecordingSharedExpert(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.row_counts: list[int] = []

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        self.row_counts.append(int(tokens.shape[0]))
        return tokens * 2


def test_topology_routes_use_one_expert_microbatch_shape_and_same_full_output() -> None:
    tokens = torch.arange(30, dtype=torch.float32).reshape(10, 3)
    uniform_route = torch.arange(10, dtype=torch.int64) % 5
    topology_route = torch.arange(10, dtype=torch.int64) % 2

    outputs = []
    for route in (uniform_route, topology_route):
        expert = _RecordingSharedExpert()
        output = torch.empty_like(tokens)
        dispatch_shared_expert_fixed_microbatches(
            tokens,
            route,
            expert,
            num_experts=5,
            rows_per_microbatch=2,
            pad_input=torch.empty((2, 3), dtype=tokens.dtype),
            out=output,
        )
        assert expert.row_counts
        assert set(expert.row_counts) == {2}
        outputs.append(output)

    torch.testing.assert_close(outputs[0], tokens * 2)
    torch.testing.assert_close(outputs[1], tokens * 2)
    torch.testing.assert_close(outputs[0], outputs[1])


def test_routing_policies_bind_the_same_workload_and_verify_the_live_routes() -> None:
    baseline = BaselineMoERoutingTopologyAwareBenchmark()
    optimized = OptimizedMoERoutingTopologyAwareBenchmark()
    for benchmark in (baseline, optimized):
        benchmark.device = torch.device("cpu")
        benchmark.batch, benchmark.seq = 4, 8
        benchmark.num_experts, benchmark.local_experts = 8, 2
        benchmark.hidden_size, benchmark.ffn_size = 16, 32
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            benchmark._prepare_workload()
        benchmark.benchmark_fn()
        benchmark.capture_verification_payload()
        benchmark._verification_input_hashes = hash_verification_inputs(benchmark.get_verify_inputs())

    matched = require_matching_python_inputs(baseline, optimized)
    assert set(matched["input_hashes"]) >= {"tokens", "token_ids", "expert_is_local"}
    assert any(key.startswith("expert.") for key in matched["input_hashes"])
    assert torch.unique(baseline.expert_ids).numel() == 8
    assert torch.unique(optimized.expert_ids).numel() == 2
    torch.testing.assert_close(optimized.get_verify_output(), baseline.get_verify_output(), rtol=0, atol=0)

    optimized._expert_ids_flat.zero_()
    optimized.benchmark_fn()
    with pytest.raises(RuntimeError, match="Measured expert assignments"):
        optimized.capture_verification_payload()
