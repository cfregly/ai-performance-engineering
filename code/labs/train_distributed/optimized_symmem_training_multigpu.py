"""Strict symmetric-memory parameter transport for optimizer training."""

from __future__ import annotations

from pathlib import Path

from labs.train_distributed.training_utils.symmem_child_result import (
    make_symmem_child_result_contract,
)
from labs.train_distributed.training_utils.torchrun_harness import TorchrunScriptBenchmark


def get_benchmark():
    return TorchrunScriptBenchmark(
        script_path=Path(__file__).parents[2] / "ch04" / "symmetric_memory_training_advanced.py",
        base_args=[
            "--demo",
            "optimizer",
            "--transport",
            "symmetric-memory",
            "--batch-size",
            "1",
            "--hidden-dim",
            "1024",
            "--output-dim",
            "512",
            "--optimizer-layers",
            "256",
            "--sync-interval",
            "1",
        ],
        config_arg_map={"iterations": "--steps", "seed": "--seed"},
        target_label="labs/train_distributed:symmem_training_multigpu",
        multi_gpu_required=True,
        default_nproc_per_node=2,
        default_iterations=80,
        name="optimized_symmem_training_multigpu",
        child_result_contract=make_symmem_child_result_contract(multigpu=True),
    )
