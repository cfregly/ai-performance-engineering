"""Post-training output evidence for the pipeline schedule comparisons."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NoReturn

import torch
import torch.nn as nn
import torch.nn.functional as F

from core.benchmark.verification import PrecisionFlags
from labs.train_distributed.pipeline import (
    PipelineConfig,
    PipelineExperiment,
    _build_toy_model,
)
from labs.train_distributed.training_utils.child_result import (
    CONTRACT_ENV,
    TorchrunChildResultContract,
    child_result_requested,
    write_training_child_result,
)
from labs.train_distributed.training_utils.torchrun_harness import (
    TorchrunScriptBenchmark,
)

PIPELINE_INPUT_NAMES = ("training_inputs", "training_targets")
PIPELINE_OUTPUT_NAMES = ("prediction", "elementwise_squared_error")

# Pipeline schedules accumulate the same FP32 gradients in different orders.
# Keep the contract exact until target-GPU evidence establishes a justified
# bound for those full-output differences.
PIPELINE_OUTPUT_TOLERANCE = (0.0, 0.0)


class NumericallyUnavailablePipelineBenchmark(TorchrunScriptBenchmark):
    """Keep a diagnostic contract without advertising an invalid speed pair."""

    def __init__(
        self,
        *,
        diagnostic_child_result_contract: TorchrunChildResultContract,
        **kwargs: Any,
    ) -> None:
        diagnostic_child_result_contract.validate()
        self._diagnostic_child_result_contract = diagnostic_child_result_contract
        self._comparison_unavailable_reason = (
            "SKIPPED: Pipeline speed comparison is unavailable for "
            f"{diagnostic_child_result_contract.profile}. At the audited factory "
            "workload, complete FP32 outputs are reproducible and each arm matches "
            "its monolithic microbatch oracle, but the baseline and optimized "
            "microbatch policies produce different FP32 optimizer trajectories. No "
            "declared repository tolerance covers both the complete predictions and "
            "elementwise errors."
        )
        super().__init__(child_result_contract=None, **kwargs)

    def _unsupported_child_verification(self) -> NoReturn:
        raise RuntimeError(self._comparison_unavailable_reason)

    def validate_result(self) -> str:
        return self._comparison_unavailable_reason


def make_numerically_unavailable_pipeline_benchmark(
    *,
    child_result_contract: TorchrunChildResultContract,
    **kwargs: Any,
) -> NumericallyUnavailablePipelineBenchmark:
    """Return a fail-closed public benchmark with a retained diagnostic contract."""

    return NumericallyUnavailablePipelineBenchmark(
        diagnostic_child_result_contract=child_result_contract,
        **kwargs,
    )


@dataclass
class PipelineChildResultContext:
    """Untimed state needed to replay training through the sequential oracle."""

    oracle: nn.Sequential
    training_rng_state: torch.Tensor
    config: PipelineConfig
    parameter_count: int
    matmul_precision: str
    cuda_allow_tf32: bool


def pipeline_parameter_count(*, input_dim: int, hidden_dim: int, depth: int) -> int:
    """Return the exact parameter count of ``_build_toy_model``."""

    if input_dim <= 0 or hidden_dim <= 0 or depth <= 0:
        raise ValueError("Pipeline model dimensions and depth must be positive")
    first = input_dim * hidden_dim + hidden_dim
    hidden = (depth - 1) * (hidden_dim * hidden_dim + hidden_dim)
    output = hidden_dim * input_dim + input_dim
    return first + hidden + output


def make_pipeline_child_result_contract(
    selector: str,
    *,
    batch_size: int,
    input_dim: int = 50,
    hidden_dim: int = 2048,
    depth: int = 12,
) -> TorchrunChildResultContract:
    """Describe one schedule pair's full training inputs and final outputs."""

    return TorchrunChildResultContract(
        profile=f"labs/train_distributed:{selector}-full-training-v1",
        input_names=PIPELINE_INPUT_NAMES,
        output_names=PIPELINE_OUTPUT_NAMES,
        per_rank_batch_size=batch_size,
        parameter_count=pipeline_parameter_count(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            depth=depth,
        ),
        precision_flags=PrecisionFlags(tf32=True),
        output_tolerance=PIPELINE_OUTPUT_TOLERANCE,
        independent_reference="monolithic-sequential-microbatch-adam-replay",
    )


def _build_matching_oracle(config: PipelineConfig) -> nn.Sequential:
    # Constructing the oracle must not consume the batch generator used by the
    # timed child. The explicit seed reproduces the model initialization, while
    # fork_rng restores the caller's exact CPU generator state afterward.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(config.seed)
        return _build_toy_model(
            config.input_dim,
            config.hidden_dim,
            config.depth,
        ).to(dtype=config.dtype)


def _assert_matching_initial_state(
    experiment: PipelineExperiment,
    oracle: nn.Sequential,
) -> int:
    candidate = list(experiment.model.parameters())
    reference = list(oracle.parameters())
    if len(candidate) != len(reference):
        raise RuntimeError("Pipeline oracle parameter layout differs from the staged model")
    parameter_count = 0
    for index, (actual, expected) in enumerate(zip(candidate, reference, strict=True)):
        parameter_count += actual.numel()
        if actual.shape != expected.shape or actual.dtype != expected.dtype:
            raise RuntimeError(
                f"Pipeline oracle parameter {index} shape or dtype differs from the staged model"
            )
        if not torch.equal(actual.detach().cpu(), expected.detach().cpu()):
            raise RuntimeError(
                f"Pipeline oracle parameter {index} does not match the staged initial state"
            )
    return parameter_count


def prepare_pipeline_child_result(
    experiment: PipelineExperiment,
) -> PipelineChildResultContext | None:
    """Prepare a matching sequential oracle before the measured interval."""

    if not child_result_requested():
        return None
    contract_value = os.environ.get(CONTRACT_ENV)
    if not contract_value:
        raise RuntimeError("Pipeline child verification has no result contract")
    try:
        contract = TorchrunChildResultContract.from_dict(json.loads(contract_value))
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise RuntimeError("Pipeline child verification result contract is malformed") from exc
    if (
        contract.input_names != PIPELINE_INPUT_NAMES
        or contract.output_names != PIPELINE_OUTPUT_NAMES
    ):
        raise RuntimeError("Pipeline child verification tensor names differ from its producer")
    if contract.per_rank_batch_size != experiment.config.batch_size:
        raise RuntimeError(
            "Pipeline requested batch size differs from its result contract: "
            f"{experiment.config.batch_size} != {contract.per_rank_batch_size}"
        )
    if not contract.precision_flags.tf32:
        raise RuntimeError("Pipeline FP32 result contract must declare TF32 enabled")
    uses_cuda_fp32 = experiment.config.dtype == torch.float32 and any(
        str(device).startswith("cuda") for device in experiment.devices
    )
    matmul_precision = torch.get_float32_matmul_precision()
    cuda_allow_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    if uses_cuda_fp32 and matmul_precision != "high":
        raise RuntimeError("Pipeline child verification requires high FP32 matmul precision")
    if uses_cuda_fp32 and not cuda_allow_tf32:
        raise RuntimeError("Pipeline child verification requires CUDA TF32 matmul enabled")
    oracle = _build_matching_oracle(experiment.config)
    parameter_count = _assert_matching_initial_state(experiment, oracle)
    expected_count = pipeline_parameter_count(
        input_dim=experiment.config.input_dim,
        hidden_dim=experiment.config.hidden_dim,
        depth=experiment.config.depth,
    )
    if parameter_count != expected_count:
        raise RuntimeError(
            "Pipeline staged parameter count differs from its result contract: "
            f"{parameter_count} != {expected_count}"
        )
    if contract.parameter_count != parameter_count:
        raise RuntimeError(
            "Pipeline requested model shape differs from its result contract: "
            f"{parameter_count} != {contract.parameter_count}"
        )
    return PipelineChildResultContext(
        oracle=oracle,
        training_rng_state=torch.get_rng_state().clone(),
        config=experiment.config,
        parameter_count=parameter_count,
        matmul_precision=matmul_precision,
        cuda_allow_tf32=cuda_allow_tf32,
    )


def _stage_parameter_groups(
    model: nn.Sequential,
    *,
    n_stages: int,
) -> list[list[nn.Parameter]]:
    """Match the real pipeline's one-Adam-instance-per-stage grouping."""

    layers = list(model)
    per_stage = (len(layers) + n_stages - 1) // n_stages
    groups: list[list[nn.Parameter]] = []
    start = 0
    for _ in range(n_stages):
        end = min(start + per_stage, len(layers))
        parameters = [
            parameter
            for layer in layers[start:end]
            for parameter in layer.parameters()
        ]
        if not parameters:
            raise RuntimeError("Pipeline oracle produced an empty optimizer stage")
        groups.append(parameters)
        start = end
    if start != len(layers):
        raise RuntimeError("Pipeline oracle did not assign every layer to an optimizer stage")
    return groups


def _train_sequential_oracle(
    context: PipelineChildResultContext,
    experiment: PipelineExperiment,
    *,
    completed_iterations: int,
) -> tuple[nn.Sequential, torch.Tensor, torch.Tensor, torch.Tensor]:
    config = context.config
    if completed_iterations <= 0:
        raise RuntimeError("Pipeline child result requires at least one completed iteration")
    if (
        torch.get_float32_matmul_precision() != context.matmul_precision
        or bool(torch.backends.cuda.matmul.allow_tf32) != context.cuda_allow_tf32
    ):
        raise RuntimeError("Pipeline matmul policy changed during measured training")
    device = experiment.devices[0]
    oracle = context.oracle.to(device=device, dtype=config.dtype)
    optimizers = [
        torch.optim.Adam(parameters, lr=config.learning_rate)
        for parameters in _stage_parameter_groups(oracle, n_stages=config.n_stages)
    ]
    generator = torch.Generator(device="cpu")
    generator.set_state(context.training_rng_state)
    replayed_inputs: list[torch.Tensor] = []
    replayed_targets: list[torch.Tensor] = []
    oracle.train()
    for _ in range(completed_iterations):
        inputs = torch.empty(
            config.batch_size,
            config.input_dim,
            dtype=config.dtype,
        ).normal_(generator=generator)
        targets = torch.empty_like(inputs).normal_(generator=generator)
        replayed_inputs.append(inputs)
        replayed_targets.append(targets)
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        micro_inputs = inputs.chunk(config.n_micro)
        micro_targets = targets.chunk(config.n_micro)
        losses = [
            F.mse_loss(
                oracle(micro_input.to(device)),
                micro_target.to(device),
            )
            / config.n_micro
            for micro_input, micro_target in zip(
                micro_inputs,
                micro_targets,
                strict=True,
            )
        ]
        backward_order = (
            reversed(losses) if config.schedule == "gpipe" else iter(losses)
        )
        for loss in backward_order:
            loss.backward()
        for optimizer in optimizers:
            optimizer.step()
    if not replayed_inputs or not replayed_targets:
        raise RuntimeError("Pipeline oracle replay produced no training batch")
    return (
        oracle,
        torch.stack(replayed_inputs, dim=1),
        torch.stack(replayed_targets, dim=1),
        generator.get_state().clone(),
    )


def _staged_forward(
    experiment: PipelineExperiment,
    inputs: torch.Tensor,
) -> torch.Tensor:
    value = inputs
    with torch.inference_mode():
        for stage_id, stage in enumerate(experiment.stages):
            value = value.to(experiment.devices[stage_id], non_blocking=False)
            value = stage(value)
    return value.detach().cpu()


def _oracle_forward(oracle: nn.Sequential, inputs: torch.Tensor) -> torch.Tensor:
    device = next(oracle.parameters()).device
    with torch.inference_mode():
        return oracle(inputs.to(device)).detach().cpu()


def _full_outputs(
    prediction: torch.Tensor,
    targets: torch.Tensor,
) -> dict[str, torch.Tensor]:
    target_cpu = targets.detach().cpu()
    return {
        "prediction": prediction,
        "elementwise_squared_error": (prediction - target_cpu).square(),
    }


def publish_pipeline_child_result(
    *,
    experiment: PipelineExperiment,
    context: PipelineChildResultContext | None,
    final_training_input: torch.Tensor,
    final_training_target: torch.Tensor,
    completed_iterations: int,
    elapsed_seconds: float,
) -> Path | None:
    """Publish full trained outputs after, and outside, the timed interval."""

    if context is None:
        if child_result_requested():
            raise RuntimeError("Pipeline child verification was not prepared before timing")
        return None
    if elapsed_seconds <= 0.0:
        raise RuntimeError("Pipeline child timing must be positive")
    if completed_iterations <= 0:
        raise RuntimeError("Pipeline child result requires at least one completed iteration")
    print(
        "rank0 time_per_iter_ms: "
        f"{elapsed_seconds * 1000.0 / completed_iterations:.9f}",
        flush=True,
    )
    config = context.config
    expected_shape = (config.batch_size, config.input_dim)
    if (
        final_training_input.shape != expected_shape
        or final_training_target.shape != expected_shape
    ):
        raise RuntimeError("Pipeline final training batch differs from the configured full batch")

    actual_rng_state = torch.get_rng_state().clone()
    oracle, replayed_inputs, replayed_targets, replayed_rng_state = (
        _train_sequential_oracle(
            context,
            experiment,
            completed_iterations=completed_iterations,
        )
    )
    if not torch.equal(actual_rng_state, replayed_rng_state):
        raise RuntimeError(
            "Pipeline sequential oracle did not consume the exact generated training batches"
        )
    replayed_input = replayed_inputs[:, -1, :]
    replayed_target = replayed_targets[:, -1, :]
    actual_input = final_training_input.detach().cpu()
    actual_target = final_training_target.detach().cpu()
    if not torch.equal(actual_input, replayed_input) or not torch.equal(
        actual_target,
        replayed_target,
    ):
        raise RuntimeError(
            "Pipeline sequential oracle did not reproduce the exact final training batch"
        )

    changed_inputs = replayed_inputs.clone()
    changed_inputs[:, -1, :] = (
        torch.arange(config.input_dim, dtype=config.dtype)
        .mul_(10.0)
        .expand(config.batch_size, -1)
    )
    changed_input = changed_inputs[:, -1, :]
    actual_prediction = _staged_forward(experiment, actual_input)
    reference_prediction = _oracle_forward(oracle, replayed_input)
    changed_actual_prediction = _staged_forward(experiment, changed_input)
    changed_reference_prediction = _oracle_forward(oracle, changed_input)

    return write_training_child_result(
        inputs={
            "training_inputs": replayed_inputs,
            "training_targets": replayed_targets,
        },
        outputs=_full_outputs(actual_prediction, actual_target),
        reference_outputs=_full_outputs(reference_prediction, replayed_target),
        sensitivity_inputs={
            "training_inputs": changed_inputs,
            "training_targets": replayed_targets,
        },
        sensitivity_outputs=_full_outputs(changed_actual_prediction, actual_target),
        sensitivity_reference_outputs=_full_outputs(
            changed_reference_prediction,
            replayed_target,
        ),
        completed_iterations=completed_iterations,
        parameter_count=context.parameter_count,
    )


__all__ = [
    "PIPELINE_INPUT_NAMES",
    "PIPELINE_OUTPUT_NAMES",
    "PIPELINE_OUTPUT_TOLERANCE",
    "NumericallyUnavailablePipelineBenchmark",
    "PipelineChildResultContext",
    "make_numerically_unavailable_pipeline_benchmark",
    "make_pipeline_child_result_contract",
    "pipeline_parameter_count",
    "prepare_pipeline_child_result",
    "publish_pipeline_child_result",
]
