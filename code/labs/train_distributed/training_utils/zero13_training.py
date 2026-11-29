"""Matched production loop and full-state checks for ZeRO-1 and ZeRO-3."""

from __future__ import annotations

import argparse
import math
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from time import perf_counter
from typing import Any

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.fsdp import (
    CPUOffload,
    FullOptimStateDictConfig,
    FullStateDictConfig,
    FullyShardedDataParallel,
    ShardingStrategy,
    StateDictType,
)
from torch.nn.parallel import DistributedDataParallel

from core.benchmark.gpu_requirements import require_min_gpus
from core.harness.torchrun_runtime_provenance import record_torchrun_measured_devices
from labs.train_distributed.training_utils.child_result import (
    child_result_requested,
    write_training_child_result,
)
from labs.train_distributed.training_utils.memory import print_memory_stats
from labs.train_distributed.training_utils.utils import get
from labs.train_distributed.training_utils.zero1_optimizer import make_zero1_optimizer
from labs.train_distributed.training_utils.zero13_child_result import (
    ZERO13_BATCH_SIZE,
    ZERO13_GRAD_ACCUM,
    ZERO13_HIDDEN_SIZE,
    ZERO13_LEARNING_RATE,
    ZERO13_OUTPUT_TOLERANCE,
    ZERO13_PARAMETER_COUNT,
    ZERO13_TARGET_SCALE,
)

_ADAMW_BETAS = (0.9, 0.95)
_ADAMW_WEIGHT_DECAY = 0.05
_ADAMW_EPS = 1.0e-8
_GRAD_CLIP = 1.0
_COMPARE_CHUNK_VALUES = 4 * 1024 * 1024
_SENSITIVITY_OFFSET = 0.5


@dataclass
class _TrainingComponents:
    wrapped_model: nn.Module
    base_model: nn.Module
    optimizer: torch.optim.Optimizer
    uses_fsdp: bool
    sharded_optimizer: bool


@dataclass
class _ReferenceResult:
    model: nn.Module
    optimizer: torch.optim.Optimizer
    losses: torch.Tensor
    final_inputs: list[torch.Tensor]
    final_targets: list[torch.Tensor]
    predictions: list[torch.Tensor]
    output_losses: list[torch.Tensor]


def parse_zero13_args(*, family: str, argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the fixed paired workload while retaining bounded direct-run controls."""

    parser = argparse.ArgumentParser(
        description=f"Matched {family} replicated-versus-sharded training comparison."
    )
    parser.add_argument("--mode", choices=("baseline", "optimized"), default="optimized")
    parser.add_argument("--variant", choices=("single", "multigpu"), default="single")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--hidden-size", type=int, default=ZERO13_HIDDEN_SIZE)
    parser.add_argument("--batch-size", type=int, default=ZERO13_BATCH_SIZE)
    parser.add_argument("--grad-accum", type=int, default=ZERO13_GRAD_ACCUM)
    parser.add_argument("--learning-rate", type=float, default=ZERO13_LEARNING_RATE)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Unsupported for the verified pair because compilation is a separate optimization.",
    )
    args = parser.parse_args(argv)
    if family not in {"zero1", "zero3"}:
        parser.error(f"unsupported ZeRO family {family!r}")
    for name in ("steps", "hidden_size", "batch_size", "grad_accum"):
        value = getattr(args, name)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            parser.error(f"{name.replace('_', '-')} must be a positive integer")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("learning-rate must be finite and positive")
    return args


def _build_model(hidden_size: int, device: torch.device) -> nn.Sequential:
    layers: list[nn.Module] = []
    for _ in range(6):
        layers.extend((nn.Linear(hidden_size, hidden_size), nn.GELU()))
    layers.append(nn.Linear(hidden_size, hidden_size))
    return nn.Sequential(*layers).to(device=device, dtype=torch.float32)


def _make_adamw(
    parameters: Any,
    learning_rate: float,
) -> torch.optim.AdamW:
    return torch.optim.AdamW(
        parameters,
        lr=learning_rate,
        betas=_ADAMW_BETAS,
        eps=_ADAMW_EPS,
        weight_decay=_ADAMW_WEIGHT_DECAY,
        fused=True,
    )


def _build_components(
    *,
    family: str,
    mode: str,
    model: nn.Module,
    device: torch.device,
    learning_rate: float,
) -> _TrainingComponents:
    if family == "zero1":
        wrapped = DistributedDataParallel(
            model,
            device_ids=[device.index],
            static_graph=True,
            gradient_as_bucket_view=True,
        )
        if mode == "optimized":
            optimizer = make_zero1_optimizer(
                wrapped.parameters(),
                learning_rate,
                betas=_ADAMW_BETAS,
                eps=_ADAMW_EPS,
                weight_decay=_ADAMW_WEIGHT_DECAY,
                fused=True,
            )
            sharded_optimizer = True
        else:
            optimizer = _make_adamw(wrapped.parameters(), learning_rate)
            sharded_optimizer = False
        return _TrainingComponents(
            wrapped_model=wrapped,
            base_model=model,
            optimizer=optimizer,
            uses_fsdp=False,
            sharded_optimizer=sharded_optimizer,
        )

    if mode == "optimized":
        wrapped = FullyShardedDataParallel(
            model,
            sharding_strategy=ShardingStrategy.FULL_SHARD,
            device_id=device,
            sync_module_states=True,
            use_orig_params=True,
            cpu_offload=CPUOffload(offload_params=False),
            forward_prefetch=False,
            limit_all_gathers=True,
        )
        return _TrainingComponents(
            wrapped_model=wrapped,
            base_model=model,
            optimizer=_make_adamw(wrapped.parameters(), learning_rate),
            uses_fsdp=True,
            sharded_optimizer=False,
        )

    wrapped = DistributedDataParallel(
        model,
        device_ids=[device.index],
        static_graph=True,
        gradient_as_bucket_view=True,
    )
    return _TrainingComponents(
        wrapped_model=wrapped,
        base_model=model,
        optimizer=_make_adamw(wrapped.parameters(), learning_rate),
        uses_fsdp=False,
        sharded_optimizer=False,
    )


@contextmanager
def _exact_fp32_math(device: torch.device) -> Iterator[None]:
    previous_precision = torch.get_float32_matmul_precision()
    previous_matmul_tf32: bool | None = None
    previous_cudnn_tf32: bool | None = None
    if device.type == "cuda":
        previous_matmul_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
        previous_cudnn_tf32 = bool(torch.backends.cudnn.allow_tf32)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(previous_precision)
        if previous_matmul_tf32 is not None:
            torch.backends.cuda.matmul.allow_tf32 = previous_matmul_tf32
        if previous_cudnn_tf32 is not None:
            torch.backends.cudnn.allow_tf32 = previous_cudnn_tf32


def _clip_gradients(model: nn.Module) -> None:
    if isinstance(model, FullyShardedDataParallel):
        model.clip_grad_norm_(_GRAD_CLIP)
    else:
        torch.nn.utils.clip_grad_norm_(model.parameters(), _GRAD_CLIP)


def _populate_training_batch(
    x: torch.Tensor,
    y: torch.Tensor,
    generator: torch.Generator,
) -> None:
    """Generate a learnable regression batch with a deterministic target."""

    x.normal_(generator=generator)
    y.copy_(x).mul_(ZERO13_TARGET_SCALE)


def _training_update(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    x: torch.Tensor,
    y: torch.Tensor,
    generator: torch.Generator,
    grad_accum: int,
    *,
    loss_destination: torch.Tensor | None = None,
) -> torch.Tensor:
    optimizer.zero_grad(set_to_none=True)
    final_loss: torch.Tensor | None = None
    for microbatch in range(grad_accum):
        _populate_training_batch(x, y, generator)
        sync_context = (
            model.no_sync()
            if microbatch + 1 < grad_accum and callable(getattr(model, "no_sync", None))
            else nullcontext()
        )
        with sync_context:
            prediction = model(x)
            final_loss = nn.functional.mse_loss(prediction, y) / grad_accum
            final_loss.backward()
        if loss_destination is not None:
            loss_destination[microbatch].copy_(final_loss.detach())
    if final_loss is None:
        raise RuntimeError("ZeRO training update did not execute a microbatch")
    _clip_gradients(model)
    optimizer.step()
    return final_loss.detach()


def _reference_update(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    x_by_rank: list[torch.Tensor],
    y_by_rank: list[torch.Tensor],
    generators: list[torch.Generator],
    grad_accum: int,
    *,
    loss_destination: torch.Tensor | None = None,
) -> None:
    optimizer.zero_grad(set_to_none=True)
    world_size = len(x_by_rank)
    for microbatch in range(grad_accum):
        local_losses: list[torch.Tensor] = []
        for rank in range(world_size):
            _populate_training_batch(
                x_by_rank[rank],
                y_by_rank[rank],
                generators[rank],
            )
            local_loss = nn.functional.mse_loss(
                model(x_by_rank[rank]),
                y_by_rank[rank],
            ) / grad_accum
            local_losses.append(local_loss)
            if loss_destination is not None:
                loss_destination[rank, microbatch].copy_(local_loss.detach())
        torch.stack(local_losses).mean().backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), _GRAD_CLIP)
    optimizer.step()


def _run_reference_replay(
    *,
    seed: int,
    device: torch.device,
    world_size: int,
    hidden_size: int,
    batch_size: int,
    grad_accum: int,
    steps: int,
    learning_rate: float,
) -> _ReferenceResult:
    torch.default_generator.manual_seed(seed)
    model = _build_model(hidden_size, device)
    optimizer = _make_adamw(model.parameters(), learning_rate)
    generators = [
        torch.Generator(device=device).manual_seed(seed + 1 + rank)
        for rank in range(world_size)
    ]
    x_by_rank = [torch.empty(batch_size, hidden_size, device=device) for _ in range(world_size)]
    y_by_rank = [torch.empty_like(value) for value in x_by_rank]
    losses = torch.empty(world_size, steps, grad_accum, device=device)

    _reference_update(
        model,
        optimizer,
        x_by_rank,
        y_by_rank,
        generators,
        grad_accum,
    )
    for update in range(steps):
        _reference_update(
            model,
            optimizer,
            x_by_rank,
            y_by_rank,
            generators,
            grad_accum,
            loss_destination=losses[:, update],
        )

    final_inputs = [value.detach().clone() for value in x_by_rank]
    final_targets = [value.detach().clone() for value in y_by_rank]
    with torch.no_grad():
        predictions = [model(value).detach().clone() for value in final_inputs]
        output_losses = [
            nn.functional.mse_loss(prediction, target).detach().reshape(1)
            for prediction, target in zip(predictions, final_targets, strict=True)
        ]
    return _ReferenceResult(
        model=model,
        optimizer=optimizer,
        losses=losses,
        final_inputs=final_inputs,
        final_targets=final_targets,
        predictions=predictions,
        output_losses=output_losses,
    )


def _assert_close_chunked(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    label: str,
) -> None:
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise RuntimeError(
            f"{label} layout mismatch: actual={actual.shape}/{actual.dtype}, "
            f"expected={expected.shape}/{expected.dtype}"
        )
    actual_flat = actual.detach().reshape(-1)
    expected_flat = expected.detach().reshape(-1)
    rtol, atol = ZERO13_OUTPUT_TOLERANCE
    for offset in range(0, actual_flat.numel(), _COMPARE_CHUNK_VALUES):
        end = min(offset + _COMPARE_CHUNK_VALUES, actual_flat.numel())
        expected_chunk = expected_flat[offset:end].to(device=actual_flat.device)
        try:
            torch.testing.assert_close(
                actual_flat[offset:end],
                expected_chunk,
                rtol=rtol,
                atol=atol,
            )
        except AssertionError as exc:
            raise RuntimeError(
                f"{label} differs from the independent replay in values "
                f"[{offset}:{end}]: {exc}"
            ) from exc


def _make_sensitivity_input(value: torch.Tensor) -> torch.Tensor:
    """Shift the complete known input enough to survive the deep FP32 model."""

    changed = value.detach().clone()
    changed.add_(_SENSITIVITY_OFFSET)
    return changed


def _assert_finite_prediction_response(
    primary: torch.Tensor,
    changed: torch.Tensor,
    *,
    label: str,
) -> float:
    """Require the trained model to retain a finite, nonzero input response."""

    if not torch.isfinite(primary).all() or not torch.isfinite(changed).all():
        raise RuntimeError(f"{label} predictions contain non-finite values")
    max_abs_delta = float((changed - primary).abs().max())
    if not math.isfinite(max_abs_delta) or max_abs_delta <= 0.0:
        raise RuntimeError(
            f"{label} predictions are input-insensitive: max_abs_delta={max_abs_delta}"
        )
    return max_abs_delta


def _optimizer_state_by_name(
    optimizer: torch.optim.Optimizer,
    named_parameters: Mapping[str, nn.Parameter],
) -> dict[str, Mapping[str, Any]]:
    name_by_id = {id(parameter): name for name, parameter in named_parameters.items()}
    local_optimizer = getattr(optimizer, "optim", optimizer)
    result: dict[str, Mapping[str, Any]] = {}
    for parameter, state in local_optimizer.state.items():
        name = name_by_id.get(id(parameter))
        if name is None:
            raise RuntimeError("Optimizer state contains a parameter outside the trained model")
        result[name] = state
    return result


def _compare_optimizer_state(
    actual_state: Mapping[str, Mapping[str, Any]],
    reference_optimizer: torch.optim.Optimizer,
    reference_parameters: Mapping[str, nn.Parameter],
    *,
    label: str,
) -> None:
    reference_state = _optimizer_state_by_name(reference_optimizer, reference_parameters)
    for name, state in actual_state.items():
        if name not in reference_state:
            raise RuntimeError(f"{label} has unexpected optimizer state for {name}")
        expected = reference_state[name]
        if set(state) != {"step", "exp_avg", "exp_avg_sq"}:
            raise RuntimeError(
                f"{label} optimizer state keys differ for {name}: {sorted(state)}"
            )
        for key in ("step", "exp_avg", "exp_avg_sq"):
            _assert_close_chunked(
                torch.as_tensor(state[key]),
                torch.as_tensor(expected[key]),
                label=f"{label} optimizer {name}.{key}",
            )


def _compare_ddp_state(
    components: _TrainingComponents,
    reference: _ReferenceResult,
    *,
    mode: str,
) -> None:
    actual_parameters = dict(components.base_model.named_parameters())
    reference_parameters = dict(reference.model.named_parameters())
    if set(actual_parameters) != set(reference_parameters):
        raise RuntimeError("ZeRO model parameter names differ from the independent replay")
    for name in sorted(actual_parameters):
        _assert_close_chunked(
            actual_parameters[name],
            reference_parameters[name],
            label=f"model parameter {name}",
        )

    actual_optimizer_state = _optimizer_state_by_name(
        components.optimizer,
        actual_parameters,
    )
    local_names = set(actual_optimizer_state)
    ownership: list[set[str] | None] = [None] * dist.get_world_size()
    dist.all_gather_object(ownership, local_names)
    parameter_names = set(actual_parameters)
    if mode == "baseline":
        if any(names != parameter_names for names in ownership):
            raise RuntimeError("Replicated AdamW must retain complete state on every rank")
    else:
        known_ownership = [names for names in ownership if names is not None]
        if set().union(*known_ownership) != parameter_names:
            raise RuntimeError("ZeRO-1 optimizer ownership does not cover every parameter")
        for left in range(len(known_ownership)):
            for right in range(left + 1, len(known_ownership)):
                if known_ownership[left] & known_ownership[right]:
                    raise RuntimeError("ZeRO-1 optimizer ownership overlaps between ranks")
    _compare_optimizer_state(
        actual_optimizer_state,
        reference.optimizer,
        reference_parameters,
        label="ZeRO-1" if components.sharded_optimizer else "replicated AdamW",
    )


def _compare_fsdp_state(
    components: _TrainingComponents,
    reference: _ReferenceResult,
) -> None:
    if not isinstance(components.wrapped_model, FullyShardedDataParallel):
        raise TypeError("FSDP state comparison requires an FSDP model")
    with FullyShardedDataParallel.state_dict_type(
        components.wrapped_model,
        StateDictType.FULL_STATE_DICT,
        FullStateDictConfig(offload_to_cpu=True, rank0_only=True),
        FullOptimStateDictConfig(offload_to_cpu=True, rank0_only=True),
    ):
        model_state = components.wrapped_model.state_dict()
        optimizer_state = FullyShardedDataParallel.optim_state_dict(
            components.wrapped_model,
            components.optimizer,
        )

    local_error: str | None = None
    if dist.get_rank() == 0:
        try:
            reference_parameters = dict(reference.model.named_parameters())
            if set(model_state) != set(reference_parameters):
                raise RuntimeError(
                    "FSDP full-state parameter names differ from the independent replay: "
                    f"actual={sorted(model_state)}, expected={sorted(reference_parameters)}"
                )
            for name in sorted(reference_parameters):
                _assert_close_chunked(
                    model_state[name],
                    reference_parameters[name],
                    label=f"FSDP model parameter {name}",
                )
            state = optimizer_state.get("state")
            if not isinstance(state, Mapping):
                raise RuntimeError("FSDP full optimizer state is missing its state mapping")
            _compare_optimizer_state(
                state,
                reference.optimizer,
                reference_parameters,
                label="FSDP full state",
            )
        except Exception as exc:
            local_error = str(exc)

    errors: list[str | None] = [None] * dist.get_world_size()
    dist.all_gather_object(errors, local_error)
    for rank, error in enumerate(errors):
        if error is not None:
            raise RuntimeError(f"rank-{rank} full FSDP state validation failed: {error}")


def _validate_actual_state(
    components: _TrainingComponents,
    reference: _ReferenceResult,
    *,
    mode: str,
) -> None:
    if components.uses_fsdp:
        _compare_fsdp_state(components, reference)
    else:
        _compare_ddp_state(components, reference, mode=mode)


def _validate_pair_controls(args: argparse.Namespace) -> None:
    if not child_result_requested():
        return
    observed = {
        "hidden-size": args.hidden_size,
        "batch-size": args.batch_size,
        "grad-accum": args.grad_accum,
        "learning-rate": args.learning_rate,
    }
    expected = {
        "hidden-size": ZERO13_HIDDEN_SIZE,
        "batch-size": ZERO13_BATCH_SIZE,
        "grad-accum": ZERO13_GRAD_ACCUM,
        "learning-rate": ZERO13_LEARNING_RATE,
    }
    if observed != expected:
        raise RuntimeError(
            "Verified ZeRO-1/3 factories require their fixed matched workload: "
            f"observed={observed}, expected={expected}"
        )


def run_zero13_training(
    args: argparse.Namespace,
    *,
    family: str,
) -> None:
    """Run one matched public loop and publish its real final-batch output."""

    if family not in {"zero1", "zero3"}:
        raise ValueError(f"Unsupported ZeRO family {family!r}")
    if args.compile:
        raise RuntimeError(
            "The verified ZeRO-1/3 comparison rejects --compile because compilation "
            "is a separate optimization"
        )
    _validate_pair_controls(args)
    multi_gpu = args.variant == "multigpu"
    require_min_gpus(2 if multi_gpu else 1, script_name=f"{family}.py")
    local_rank = get("lrank")
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        if multi_gpu and world_size < 2:
            raise RuntimeError(f"SKIPPED: {family} multigpu requires at least two ranks")
        if not multi_gpu and world_size != 1:
            raise RuntimeError(f"{family} single requires exactly one rank")

        if child_result_requested():
            seed = int(torch.initial_seed())
        else:
            torch.manual_seed(args.seed)
            seed = int(args.seed)
        torch.default_generator.manual_seed(seed)
        model = _build_model(args.hidden_size, device)
        components = _build_components(
            family=family,
            mode=args.mode,
            model=model,
            device=device,
            learning_rate=args.learning_rate,
        )
        generator = torch.Generator(device=device).manual_seed(seed + 1 + rank)
        x = torch.empty(args.batch_size, args.hidden_size, device=device)
        y = torch.empty_like(x)
        losses = torch.empty(args.steps, args.grad_accum, device=device)
        label = f"{args.mode}-{family}"

        with _exact_fp32_math(device):
            _training_update(
                components.wrapped_model,
                components.optimizer,
                x,
                y,
                generator,
                args.grad_accum,
            )
            if rank == 0:
                print_memory_stats(
                    f"{label} warmup",
                    components.wrapped_model,
                    components.optimizer,
                    rank,
                    device,
                )
                print(
                    "Workload: seven GELU-separated linear layers, eager FP32, "
                    f"fused AdamW, y={ZERO13_TARGET_SCALE}*x, clip=1.0, "
                    "one warmup update.",
                    flush=True,
                )
            dist.barrier()
            torch.cuda.synchronize(device)

            start = perf_counter()
            for update in range(args.steps):
                _training_update(
                    components.wrapped_model,
                    components.optimizer,
                    x,
                    y,
                    generator,
                    args.grad_accum,
                    loss_destination=losses[update],
                )
            torch.cuda.synchronize(device)
            local_elapsed_ms = (perf_counter() - start) * 1000.0
            record_torchrun_measured_devices(x, y, losses)
            elapsed_ms = torch.tensor(local_elapsed_ms, dtype=torch.float64, device=device)
            dist.all_reduce(elapsed_ms, op=dist.ReduceOp.MAX)
            if rank == 0:
                print("Step time uses the slowest rank's measured training interval.")
                print(
                    f"rank0 time_per_iter_ms: {elapsed_ms.item() / args.steps:.9f}",
                    flush=True,
                )
                print(
                    f"completed_optimizer_steps: {args.steps}, "
                    f"completed_microbatches: {args.steps * args.grad_accum}",
                    flush=True,
                )

            final_x = x.detach().clone()
            final_y = y.detach().clone()
            changed_x = _make_sensitivity_input(final_x)
            with torch.no_grad():
                actual_prediction = components.wrapped_model(final_x).detach().clone()
                actual_loss = nn.functional.mse_loss(
                    actual_prediction,
                    final_y,
                ).detach().reshape(1)
                sensitivity_prediction = components.wrapped_model(changed_x).detach().clone()
                sensitivity_loss = nn.functional.mse_loss(
                    sensitivity_prediction,
                    final_y,
                ).detach().reshape(1)
            response_max_abs_delta = _assert_finite_prediction_response(
                actual_prediction,
                sensitivity_prediction,
                label=f"rank-{rank} actual trained model",
            )
            if rank == 0:
                print(
                    "final_input_response_max_abs_delta: "
                    f"{response_max_abs_delta:.9g}",
                    flush=True,
                )

            if child_result_requested():
                reference = _run_reference_replay(
                    seed=seed,
                    device=device,
                    world_size=world_size,
                    hidden_size=args.hidden_size,
                    batch_size=args.batch_size,
                    grad_accum=args.grad_accum,
                    steps=args.steps,
                    learning_rate=args.learning_rate,
                )
                _assert_close_chunked(
                    losses,
                    reference.losses[rank],
                    label=f"rank-{rank} measured training losses",
                )
                if not torch.equal(final_x, reference.final_inputs[rank]):
                    raise RuntimeError(f"rank-{rank} final training input differs from replay")
                if not torch.equal(final_y, reference.final_targets[rank]):
                    raise RuntimeError(f"rank-{rank} final training target differs from replay")
                _validate_actual_state(
                    components,
                    reference,
                    mode=args.mode,
                )
                reference_prediction = reference.predictions[rank]
                reference_loss = reference.output_losses[rank]
                reference_changed_x = _make_sensitivity_input(
                    reference.final_inputs[rank]
                )
                with torch.no_grad():
                    sensitivity_reference_prediction = (
                        reference.model(reference_changed_x).detach().clone()
                    )
                    sensitivity_reference_loss = nn.functional.mse_loss(
                        sensitivity_reference_prediction,
                        reference.final_targets[rank],
                    ).detach().reshape(1)
                _assert_finite_prediction_response(
                    reference_prediction,
                    sensitivity_reference_prediction,
                    label=f"rank-{rank} independent replay",
                )

                write_training_child_result(
                    inputs={"x": final_x, "y": final_y},
                    outputs={"prediction": actual_prediction, "loss": actual_loss},
                    reference_outputs={
                        "prediction": reference_prediction,
                        "loss": reference_loss,
                    },
                    sensitivity_inputs={"x": changed_x, "y": final_y},
                    sensitivity_outputs={
                        "prediction": sensitivity_prediction,
                        "loss": sensitivity_loss,
                    },
                    sensitivity_reference_outputs={
                        "prediction": sensitivity_reference_prediction,
                        "loss": sensitivity_reference_loss,
                    },
                    completed_iterations=args.steps,
                    parameter_count=ZERO13_PARAMETER_COUNT,
                )
    finally:
        dist.destroy_process_group()


__all__ = [
    "_build_model",
    "parse_zero13_args",
    "run_zero13_training",
]
