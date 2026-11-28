"""Checked child-result contract for the matched ZeRO-1 and ZeRO-3 pairs."""

from __future__ import annotations

import shlex
from typing import Any

from core.benchmark.verification import PrecisionFlags
from core.harness.benchmark_harness import (
    BenchmarkConfig,
    TorchrunLaunchSpec,
    _lookup_target_extra_args,
)
from labs.train_distributed.training_utils.child_result import TorchrunChildResultContract
from labs.train_distributed.training_utils.torchrun_harness import TorchrunScriptBenchmark

ZERO13_HIDDEN_SIZE = 10_000
ZERO13_BATCH_SIZE = 16
ZERO13_GRAD_ACCUM = 1
ZERO13_LEARNING_RATE = 1.0e-4
ZERO13_TARGET_SCALE = 0.25
ZERO13_PARAMETER_COUNT = 7 * (ZERO13_HIDDEN_SIZE * ZERO13_HIDDEN_SIZE + ZERO13_HIDDEN_SIZE)

# This reuses the existing ZeRO-2 full-state FP32 policy. The full-scale B200
# proof validates this loop's different batch, accumulation and input-derived
# regression target without loosening that policy.
ZERO13_OUTPUT_TOLERANCE = (1.0e-5, 1.0e-6)


def make_zero13_child_result_contract(
    *, family: str, multigpu: bool
) -> TorchrunChildResultContract:
    """Describe complete final-batch outputs from the actual timed model."""

    if family not in {"zero1", "zero3"}:
        raise ValueError(f"Unsupported ZeRO family {family!r}")
    variant = "multigpu" if multigpu else "single"
    if family == "zero1":
        collective_algorithm = "ddp-gradient-average-with-mode-selected-adamw-state-ownership"
    else:
        collective_algorithm = "mode-selected-replicated-ddp-or-fsdp-full-shard"
    return TorchrunChildResultContract(
        profile=f"labs/train_distributed:{family}-{variant}-actual-training-v2",
        input_names=("x", "y"),
        output_names=("prediction", "loss"),
        per_rank_batch_size=ZERO13_BATCH_SIZE,
        parameter_count=ZERO13_PARAMETER_COUNT,
        precision_flags=PrecisionFlags(tf32=False),
        output_tolerance=ZERO13_OUTPUT_TOLERANCE,
        independent_reference=(
            "separately-instantiated-dense-fp32-adamw-"
            "input-derived-target-full-training-replay"
        ),
        collective_type="distributed-training" if multigpu else None,
        collective_algorithm=collective_algorithm if multigpu else None,
        max_rank_payload_bytes=1024 * 1024 * 1024,
    )


class Zero13TorchrunBenchmark(TorchrunScriptBenchmark):
    """Bind a fixed ZeRO workload to the generic checked child transport."""

    def __init__(
        self,
        *,
        family: str,
        mode: str,
        variant: str,
        **kwargs: Any,
    ) -> None:
        if family not in {"zero1", "zero3"}:
            raise ValueError(f"Unsupported ZeRO family {family!r}")
        if mode not in {"baseline", "optimized"}:
            raise ValueError(f"Unsupported ZeRO mode {mode!r}")
        if variant not in {"single", "multigpu"}:
            raise ValueError(f"Unsupported ZeRO variant {variant!r}")
        kwargs["child_result_contract"] = make_zero13_child_result_contract(
            family=family,
            multigpu=variant == "multigpu",
        )
        super().__init__(**kwargs)
        self._zero13_family = family
        self._zero13_mode = mode
        self._zero13_variant = variant

    def _reject_reserved_overrides(self, config: BenchmarkConfig) -> None:
        target_overrides = _lookup_target_extra_args(
            getattr(config, "target_extra_args", {}) or {},
            self._target_label,
        )
        if not target_overrides:
            return
        arguments = (
            shlex.split(target_overrides)
            if isinstance(target_overrides, str)
            else list(target_overrides)
        )
        reserved = {
            "--mode",
            "--variant",
            "--steps",
            "--hidden-size",
            "--batch-size",
            "--grad-accum",
            "--learning-rate",
            "--seed",
            "--compile",
        }
        for argument in arguments:
            flag = str(argument).split("=", 1)[0]
            reserved_control = next(
                (
                    control
                    for control in reserved
                    if control == flag
                    or (flag.startswith("--") and control.startswith(flag))
                ),
                None,
            )
            if reserved_control is not None:
                raise RuntimeError(
                    "ZeRO-1/3 harness overrides may not set reserved control "
                    f"{reserved_control!r}"
                )

    def get_torchrun_spec(
        self, config: BenchmarkConfig | None = None
    ) -> TorchrunLaunchSpec:
        if config is None:
            config = self.get_config()
        self._reject_reserved_overrides(config)
        return super().get_torchrun_spec(config)


__all__ = [
    "ZERO13_BATCH_SIZE",
    "ZERO13_GRAD_ACCUM",
    "ZERO13_HIDDEN_SIZE",
    "ZERO13_LEARNING_RATE",
    "ZERO13_OUTPUT_TOLERANCE",
    "ZERO13_PARAMETER_COUNT",
    "ZERO13_TARGET_SCALE",
    "Zero13TorchrunBenchmark",
    "make_zero13_child_result_contract",
]
