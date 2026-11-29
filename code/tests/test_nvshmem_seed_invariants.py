from __future__ import annotations

import ast
import importlib
from pathlib import Path

import pytest
import torch

_MODULES = (
    "ch04.nvshmem_pipeline_parallel_multigpu",
    "ch04.nvshmem_training_patterns",
    "ch04.nvshmem_vs_nccl_benchmark",
    "ch04.symmetric_memory_example",
)


@pytest.mark.parametrize("module_name", _MODULES)
def test_rank_local_generators_preserve_global_cpu_seed_and_state(module_name: str) -> None:
    module = importlib.import_module(module_name)
    torch.manual_seed(987_654)
    expected_seed = torch.initial_seed()
    expected_state = torch.random.get_rng_state().clone()

    first = module._make_rank_generator("cpu", rank=1, base_seed=42)
    first_values = torch.randn(32, generator=first)
    repeated = module._make_rank_generator("cpu", rank=1, base_seed=42)
    other_rank = module._make_rank_generator("cpu", rank=0, base_seed=42)

    assert first.initial_seed() == 43
    torch.testing.assert_close(first_values, torch.randn(32, generator=repeated))
    assert not torch.equal(first_values, torch.randn(32, generator=other_rank))
    assert torch.initial_seed() == expected_seed
    assert torch.equal(torch.random.get_rng_state(), expected_state)


@pytest.mark.parametrize("module_name", _MODULES)
def test_nvshmem_workers_do_not_reseed_global_torch_generators(module_name: str) -> None:
    module = importlib.import_module(module_name)
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    forbidden = {
        "torch.manual_seed",
        "torch.cuda.manual_seed",
        "torch.cuda.manual_seed_all",
        "torch.random.manual_seed",
    }

    calls = {
        ast.unparse(node.func)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
    }
    assert calls.isdisjoint(forbidden)


def test_pipeline_warmup_and_measured_corpora_use_distinct_reproducible_seeds() -> None:
    module = importlib.import_module("ch04.nvshmem_pipeline_parallel_multigpu")
    arguments = {
        "device": torch.device("cpu"),
        "rank": 0,
        "num_microbatches": 4,
        "microbatch_size": 2,
        "seq_len": 3,
        "hidden_dim": 4,
        "dtype": torch.float16,
    }

    warmup = module._make_pipeline_input_batches(
        **arguments,
        base_seed=module._PIPELINE_INPUT_SEED,
    )
    measured_seed = module._PIPELINE_INPUT_SEED + 5
    measured = module._make_pipeline_input_batches(**arguments, base_seed=measured_seed)
    measured_repeat = module._make_pipeline_input_batches(
        **arguments,
        base_seed=measured_seed,
    )

    assert warmup is not None
    assert measured is not None
    assert measured_repeat is not None
    assert len(warmup) == len(measured) == len(measured_repeat) == 4
    assert any(not torch.equal(first, second) for first, second in zip(warmup, measured))
    for first, second in zip(measured, measured_repeat):
        torch.testing.assert_close(first, second, rtol=0.0, atol=0.0)
    assert (
        module._make_pipeline_input_batches(
            **{**arguments, "rank": 1},
            base_seed=measured_seed,
        )
        is None
    )

