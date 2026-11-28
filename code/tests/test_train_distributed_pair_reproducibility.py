"""Reproducibility controls for paired distributed-training entrypoints."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from labs.train_distributed.training_utils import child_result
from labs.train_distributed.training_utils.utils import (
    build_dataloader,
    initialize_comparison_seed,
)
from labs.train_distributed import ddp_compression


LAB_DIR = Path(__file__).resolve().parents[1] / "labs" / "train_distributed"


class _Tokenizer:
    truncation_side = "right"

    def pad(
        self,
        features,
        *,
        padding,
        max_length,
        pad_to_multiple_of,
        return_tensors,
    ):
        del padding, max_length, pad_to_multiple_of
        assert return_tensors == "pt"
        return {
            "input_ids": torch.tensor([row["input_ids"] for row in features]),
            "attention_mask": torch.tensor(
                [row["attention_mask"] for row in features]
            ),
        }


def _shuffled_ids(*, loader_seed: int, global_seed: int) -> list[int]:
    dataset = [
        {"input_ids": [index], "attention_mask": [1]} for index in range(24)
    ]
    torch.manual_seed(global_seed)
    loader = build_dataloader(
        dataset,
        _Tokenizer(),
        batch_size=3,
        shuffle=True,
        drop_last=False,
        num_workers=0,
        prefetch_factor=None,
        pin_memory=False,
        seed=loader_seed,
    )
    torch.manual_seed(global_seed + 1)
    return [int(value) for batch in loader for value in batch["input_ids"]]


def test_build_dataloader_seed_is_independent_of_global_rng() -> None:
    first = _shuffled_ids(loader_seed=1337, global_seed=1)
    second = _shuffled_ids(loader_seed=1337, global_seed=9001)
    different = _shuffled_ids(loader_seed=1338, global_seed=1)

    assert first == second
    assert first != different
    assert sorted(first) == list(range(24))


def test_comparison_seed_uses_direct_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(child_result, "child_result_requested", lambda: False)
    torch.manual_seed(9001)

    assert initialize_comparison_seed(None) == 1337
    assert torch.initial_seed() == 1337


def test_comparison_seed_preserves_harness_seed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(child_result, "child_result_requested", lambda: True)
    torch.manual_seed(1042)

    assert initialize_comparison_seed(None) == 1042
    assert torch.initial_seed() == 1042


@pytest.mark.parametrize("seed", [True, 1.5, "1337"])
def test_build_dataloader_rejects_non_integer_seed(seed) -> None:
    with pytest.raises(TypeError, match="seed must be an integer"):
        build_dataloader(
            [],
            _Tokenizer(),
            batch_size=1,
            shuffle=False,
            drop_last=False,
            num_workers=0,
            prefetch_factor=None,
            pin_memory=False,
            seed=seed,
        )


@pytest.mark.parametrize(
    "module_name",
    [
        "labs.train_distributed.ddp_compression",
        "labs.train_distributed.baseline_ddp_flash",
        "labs.train_distributed.optimized_ddp_flash",
        "labs.train_distributed.baseline_ddp_flash_multigpu",
        "labs.train_distributed.optimized_ddp_flash_multigpu",
    ],
)
def test_ddp_comparison_entrypoints_defer_seed_selection(
    module_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = importlib.import_module(module_name)
    monkeypatch.setattr(sys, "argv", [module_name])

    assert module.parse_args().seed is None


def test_ddp_compression_seeds_corpus_sampler_training_and_powersgd() -> None:
    source = (LAB_DIR / "ddp_compression.py").read_text(encoding="utf-8")

    assert "corpus_generator = torch.Generator().manual_seed(seed)" in source
    assert "generator=corpus_generator" in source
    assert "seed=active_seed" in source
    assert "random_seed=active_seed" in source
    assert "set_seed(active_seed)" in source


def _powersgd_args() -> SimpleNamespace:
    return SimpleNamespace(
        compression="powersgd",
        int8_local_scale=False,
        powersgd_rank=1,
        powersgd_start_iter=2,
        powersgd_min_compression_rate=2,
        powersgd_disable_error_feedback=True,
        powersgd_disable_warm_start=True,
        powersgd_batch_same_shape=True,
    )


def test_single_rank_simulation_does_not_install_real_powersgd_hook() -> None:
    class RejectHook:
        def register_comm_hook(self, _state, _hook) -> None:
            raise AssertionError("single-rank simulation installed a distributed hook")

    class RejectPowerSGD:
        powerSGD_hook = object()

        @staticmethod
        def PowerSGDState(**_kwargs):
            raise AssertionError("single-rank simulation constructed PowerSGD state")

    installed = ddp_compression._register_distributed_compression_hook(
        RejectHook(),
        args=_powersgd_args(),
        world_size=1,
        active_seed=1337,
        power_sgd_module=RejectPowerSGD,
    )

    assert installed is False


def test_multirank_powersgd_hook_uses_zero_column_stabilization() -> None:
    captured: dict[str, object] = {}

    class RecordHook:
        def register_comm_hook(self, state, hook) -> None:
            captured["registered_state"] = state
            captured["registered_hook"] = hook

    class RecordPowerSGD:
        powerSGD_hook = object()

        @staticmethod
        def PowerSGDState(**kwargs):
            captured["state_kwargs"] = kwargs
            return kwargs

    installed = ddp_compression._register_distributed_compression_hook(
        RecordHook(),
        args=_powersgd_args(),
        world_size=2,
        active_seed=1337,
        power_sgd_module=RecordPowerSGD,
    )

    assert installed is True
    state_kwargs = captured["state_kwargs"]
    assert isinstance(state_kwargs, dict)
    assert state_kwargs["orthogonalization_epsilon"] == 1e-8
    assert state_kwargs["random_seed"] == 1337
    assert captured["registered_state"] is state_kwargs
    assert captured["registered_hook"] is RecordPowerSGD.powerSGD_hook


@pytest.mark.parametrize(
    ("finite_flag", "expected"),
    [(torch.tensor(1, dtype=torch.int32), True), (torch.tensor(0, dtype=torch.int32), False)],
)
def test_compression_finite_loss_gate(finite_flag: torch.Tensor, expected: bool) -> None:
    assert ddp_compression._losses_are_finite(finite_flag) is expected


@pytest.mark.parametrize(
    "filename",
    [
        "baseline_ddp_flash.py",
        "optimized_ddp_flash.py",
        "baseline_ddp_flash_multigpu.py",
        "optimized_ddp_flash_multigpu.py",
    ],
)
def test_ddp_flash_pairs_seed_data_and_rank_training_streams(filename: str) -> None:
    source = (LAB_DIR / filename).read_text(encoding="utf-8")

    assert "active_seed = initialize_comparison_seed(args.seed)" in source
    assert "seed=active_seed" in source
    assert "set_seed(active_seed)" in source


@pytest.mark.parametrize(
    "filename",
    ["baseline_ddp_flash.py", "baseline_ddp_flash_multigpu.py"],
)
def test_ddp_flash_baselines_match_candidate_adamw_hyperparameters(
    filename: str,
) -> None:
    source = (LAB_DIR / filename).read_text(encoding="utf-8")

    assert "betas=(0.9, 0.95)" in source
    assert "weight_decay=0.1" in source
