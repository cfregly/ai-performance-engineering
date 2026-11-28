"""Shared helpers for Chapter 1 training-loop performance benchmarks."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from core.benchmark.metrics import compute_environment_metrics
from core.utils.compile_utils import configure_tf32, restore_tf32


TF32State = tuple[tuple[str | None, str | None], str]

PERFORMANCE_COMPARISON_UNAVAILABLE_REASON = (
    "On CUDA, optimized_performance trains in FP16 while baseline_performance trains in FP32. "
    "That changes precision in addition to batch fusion, so the pair has no matched-precision "
    "full-training result. Use performance_fusion for the FP32 fusion comparison."
)


def build_training_mlp(hidden_dim: int) -> torch.nn.Sequential:
    """Return the small MLP used by the Chapter 1 goodput benchmarks."""
    options = {"device": "cpu", "dtype": torch.float32}
    return torch.nn.Sequential(
        torch.nn.Linear(hidden_dim, hidden_dim, **options),
        torch.nn.ReLU(inplace=True),
        torch.nn.Linear(hidden_dim, hidden_dim, **options),
        torch.nn.ReLU(inplace=True),
        torch.nn.Linear(hidden_dim, 10, **options),
    )


def preallocate_fused_microbatches(
    microbatches: Sequence[torch.Tensor],
    targets: Sequence[torch.Tensor],
    fusion: int,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    if fusion <= 0:
        raise ValueError("fusion must be positive")
    if len(microbatches) != len(targets):
        raise ValueError("microbatches and targets must have the same length")

    fused_batches: list[torch.Tensor] = []
    fused_targets: list[torch.Tensor] = []
    for start in range(0, len(microbatches), fusion):
        batch_group = microbatches[start : start + fusion]
        target_group = targets[start : start + fusion]
        rows = sum(int(batch.shape[0]) for batch in batch_group)
        target_rows = sum(int(target.shape[0]) for target in target_group)
        fused_batch = batch_group[0].new_empty((rows, *batch_group[0].shape[1:]))
        fused_target = target_group[0].new_empty((target_rows, *target_group[0].shape[1:]))

        row_offset = 0
        for batch in batch_group:
            next_row_offset = row_offset + int(batch.shape[0])
            fused_batch[row_offset:next_row_offset].copy_(batch)
            row_offset = next_row_offset

        target_offset = 0
        for target in target_group:
            next_target_offset = target_offset + int(target.shape[0])
            fused_target[target_offset:next_target_offset].copy_(target)
            target_offset = next_target_offset

        fused_batches.append(fused_batch)
        fused_targets.append(fused_target)
    return fused_batches, fused_targets


def refresh_preallocated_fused_microbatches(
    microbatches: Sequence[torch.Tensor],
    targets: Sequence[torch.Tensor],
    fusion: int,
    fused_batches: Sequence[torch.Tensor],
    fused_targets: Sequence[torch.Tensor],
) -> None:
    """Refresh preallocated packed tensors from their logical source operands."""
    expected_groups = (len(microbatches) + fusion - 1) // fusion
    if len(fused_batches) != expected_groups or len(fused_targets) != expected_groups:
        raise RuntimeError("Fused training buffers do not cover every logical microbatch")

    group_index = 0
    for start in range(0, len(microbatches), fusion):
        batch_group = microbatches[start : start + fusion]
        target_group = targets[start : start + fusion]
        fused_batch = fused_batches[group_index]
        fused_target = fused_targets[group_index]

        row_offset = 0
        for batch in batch_group:
            next_row_offset = row_offset + int(batch.shape[0])
            fused_batch[row_offset:next_row_offset].copy_(batch)
            row_offset = next_row_offset
        if row_offset != int(fused_batch.shape[0]):
            raise RuntimeError("Fused input rows do not match their logical microbatches")

        target_offset = 0
        for target in target_group:
            next_target_offset = target_offset + int(target.shape[0])
            fused_target[target_offset:next_target_offset].copy_(target)
            target_offset = next_target_offset
        if target_offset != int(fused_target.shape[0]):
            raise RuntimeError("Fused target rows do not match their logical targets")
        group_index += 1


def validate_preallocated_fused_microbatches(
    microbatches: Sequence[torch.Tensor],
    targets: Sequence[torch.Tensor],
    fusion: int,
    fused_batches: Sequence[torch.Tensor],
    fused_targets: Sequence[torch.Tensor],
) -> None:
    """Fail when a packed timed input is stale relative to its declared sources."""
    expected_groups = (len(microbatches) + fusion - 1) // fusion
    if len(fused_batches) != expected_groups or len(fused_targets) != expected_groups:
        raise RuntimeError("Fused training buffers do not cover every logical microbatch")

    for group_index, start in enumerate(range(0, len(microbatches), fusion)):
        expected_batches = microbatches[start : start + fusion]
        expected_targets = targets[start : start + fusion]
        fused_batch = fused_batches[group_index]
        fused_target = fused_targets[group_index]

        row_offset = 0
        for batch in expected_batches:
            next_row_offset = row_offset + int(batch.shape[0])
            if not torch.equal(fused_batch[row_offset:next_row_offset], batch):
                raise RuntimeError("Timed fused input is stale relative to a declared microbatch")
            row_offset = next_row_offset
        if row_offset != int(fused_batch.shape[0]):
            raise RuntimeError("Fused input rows do not match their logical microbatches")

        target_offset = 0
        for target in expected_targets:
            next_target_offset = target_offset + int(target.shape[0])
            if not torch.equal(fused_target[target_offset:next_target_offset], target):
                raise RuntimeError("Timed fused target is stale relative to a declared target")
            target_offset = next_target_offset
        if target_offset != int(fused_target.shape[0]):
            raise RuntimeError("Fused target rows do not match their logical targets")


class TrainingVerificationMixin:
    """Bind a timed training loop to its full input stream and final state."""

    _capture_learning_rate_normalized_parameter_deltas = False

    def _initialize_training_verification(
        self,
        *,
        updates_per_iteration: int,
        microbatches_per_iteration: int,
        samples_per_iteration: int,
        logical_initial_parameters: tuple[tuple[str, torch.Tensor], ...] | None = None,
    ) -> None:
        if self.model is None or self.optimizer is None:
            raise RuntimeError("Model and optimizer must exist before training verification is initialized")
        if not self.microbatches or not self.targets:
            raise RuntimeError("Training inputs must exist before training verification is initialized")
        if len(self.microbatches) != len(self.targets):
            raise RuntimeError("Every training microbatch must have a target")
        if updates_per_iteration <= 0 or microbatches_per_iteration <= 0 or samples_per_iteration <= 0:
            raise ValueError("Training work counts must be positive")

        self._training_initial_parameters = tuple(
            (name, parameter.detach().clone())
            for name, parameter in self.model.named_parameters()
        )
        self._logical_training_initial_parameters = logical_initial_parameters
        self._training_parameters = tuple(self.model.parameters())
        self.input_jitter_bounds = {
            f"microbatch_{index:03d}": (-16.0, 16.0)
            for index in range(len(self.microbatches))
        }
        self._expected_training_updates = int(updates_per_iteration)
        self._expected_training_microbatches = int(microbatches_per_iteration)
        self._expected_training_samples = int(samples_per_iteration)
        self._timed_training_started = False
        self._prepared_training_iterations = 0
        self._training_parameter_versions_at_start = None
        self._training_result = None

    def _refresh_training_input_materialization(self) -> None:
        """Refresh a packed representation after a logical input changes."""

    def _validate_training_input_materialization(self) -> None:
        """Validate that a packed timed representation still matches its sources."""

    def _verification_initial_parameters(self) -> tuple[tuple[str, torch.Tensor], ...]:
        """Validate reduced-precision initial weights and return their logical sources."""
        physical = self._training_initial_parameters
        logical = self._logical_training_initial_parameters
        if logical is None:
            return physical
        if len(logical) != len(physical):
            raise RuntimeError("Logical and physical initial parameter sets differ")
        for (name, source), (physical_name, converted) in zip(logical, physical, strict=True):
            if (
                name != physical_name
                or source.dtype != torch.float32
                or not torch.equal(converted.cpu(), source.to(device="cpu", dtype=converted.dtype))
            ):
                raise RuntimeError(f"Timed initial parameter {name} does not match its FP32 source")
        return logical

    def _restore_training_initial_state(self) -> None:
        if self.model is None or self.optimizer is None or self._training_initial_parameters is None:
            raise RuntimeError("Training verification state is not initialized")
        current_parameters = tuple(self.model.named_parameters())
        if len(current_parameters) != len(self._training_initial_parameters):
            raise RuntimeError("Model parameter structure changed after setup")
        with torch.no_grad():
            for (name, parameter), (initial_name, initial_parameter) in zip(
                current_parameters,
                self._training_initial_parameters,
                strict=True,
            ):
                if name != initial_name or parameter.shape != initial_parameter.shape:
                    raise RuntimeError("Model parameter structure changed after setup")
                parameter.copy_(initial_parameter)
        self.optimizer.state.clear()
        self.optimizer.zero_grad(set_to_none=True)
        self._prepared_training_iterations = 0
        self._training_parameter_versions_at_start = None
        self._training_result = None

    def prepare_timed_iteration(self) -> None:
        """Restore setup weights once and record each measured training call."""
        if not self._timed_training_started:
            self._restore_training_initial_state()
            self._timed_training_started = True
            self._synchronize()
        if self._training_parameter_versions_at_start is None:
            self._training_parameter_versions_at_start = tuple(
                parameter._version for parameter in self._training_parameters
            )
        self._prepared_training_iterations += 1

    def refresh_verification_inputs(self) -> None:
        """Rebuild all timed state after the verifier mutates a logical input."""
        self._restore_training_initial_state()
        self._refresh_training_input_materialization()
        self._timed_training_started = True
        self._training_parameter_versions_at_start = tuple(
            parameter._version for parameter in self._training_parameters
        )
        self._synchronize()

    def _training_parameter_delta_scale(self) -> float | None:
        """Return the plain-SGD learning rate for a normalized update receipt."""
        if not self._capture_learning_rate_normalized_parameter_deltas:
            return None
        if not isinstance(self.optimizer, torch.optim.SGD):
            raise RuntimeError("Normalized training deltas require plain SGD")

        learning_rates = {float(group["lr"]) for group in self.optimizer.param_groups}
        if len(learning_rates) != 1:
            raise RuntimeError("Normalized training deltas require one shared learning rate")
        learning_rate = learning_rates.pop()
        if learning_rate <= 0:
            raise RuntimeError("Normalized training deltas require a positive learning rate")

        for group in self.optimizer.param_groups:
            if (
                float(group.get("momentum", 0.0)) != 0.0
                or float(group.get("dampening", 0.0)) != 0.0
                or float(group.get("weight_decay", 0.0)) != 0.0
                or bool(group.get("nesterov", False))
                or bool(group.get("maximize", False))
            ):
                raise RuntimeError(
                    "Normalized training deltas require SGD without momentum, weight decay, or maximization"
                )
        return learning_rate

    def _capture_training_verification_result(self) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        if self._prepared_training_iterations <= 0 or self._training_parameter_versions_at_start is None:
            raise RuntimeError("A complete timed training iteration is required before verification capture")
        parameter_version_deltas = tuple(
            parameter._version - initial_version
            for parameter, initial_version in zip(
                self._training_parameters,
                self._training_parameter_versions_at_start,
                strict=True,
            )
        )
        expected_updates = self._prepared_training_iterations * self._expected_training_updates
        if not parameter_version_deltas or any(
            delta != expected_updates for delta in parameter_version_deltas
        ):
            raise RuntimeError(
                "Timed training work was incomplete: "
                f"expected {expected_updates} optimizer updates per parameter, "
                f"observed version deltas={parameter_version_deltas}"
            )
        completed_microbatches = (
            self._prepared_training_iterations * self._expected_training_microbatches
        )
        completed_samples = self._prepared_training_iterations * self._expected_training_samples
        self._validate_training_input_materialization()
        parameter_delta_scale = self._training_parameter_delta_scale()

        inputs = {
            f"microbatch_{index:03d}": tensor
            for index, tensor in enumerate(self.microbatches)
        }
        inputs.update(
            {
                f"target_{index:03d}": tensor
                for index, tensor in enumerate(self.targets)
            }
        )
        inputs.update(
            {
                f"initial_weight_{index:03d}_{name}": tensor
                for index, (name, tensor) in enumerate(self._verification_initial_parameters())
            }
        )

        metadata_values = (
            self._prepared_training_iterations,
            expected_updates,
            completed_microbatches,
            completed_samples,
        )
        output = torch.empty(
            self.parameter_count + len(metadata_values),
            device=self.device,
            dtype=torch.float32,
        )
        offset = 0
        with torch.no_grad():
            for parameter, (_initial_name, initial_parameter) in zip(
                self._training_parameters,
                self._training_initial_parameters,
                strict=True,
            ):
                next_offset = offset + parameter.numel()
                output[offset:next_offset].copy_(parameter.detach().reshape(-1))
                if parameter_delta_scale is not None:
                    # For plain SGD this is the cumulative measured update in
                    # gradient units. It exposes one omitted backward without
                    # adding work to the timed training loop.
                    output[offset:next_offset].sub_(initial_parameter.reshape(-1))
                    output[offset:next_offset].div_(parameter_delta_scale)
                offset = next_offset
            output[offset:].copy_(
                torch.tensor(metadata_values, device=self.device, dtype=output.dtype)
            )
        if offset != self.parameter_count:
            raise RuntimeError("Captured model parameter count does not match the declared parameter count")
        self._training_result = output
        return inputs, output

    def _clear_training_verification(self) -> None:
        self._training_initial_parameters = None
        self._logical_training_initial_parameters = None
        self._training_parameters = None
        self._training_result = None
        self._timed_training_started = False
        self._prepared_training_iterations = 0
        self._training_parameter_versions_at_start = None


def set_tf32_state(enabled: bool) -> TF32State:
    """Set matmul precision and CUDA backend policy, then return their prior settings."""
    matmul_precision = torch.get_float32_matmul_precision()
    backend_state = configure_tf32(enable_matmul=enabled, enable_cudnn=enabled)
    torch.set_float32_matmul_precision("high" if enabled else "highest")
    return backend_state, matmul_precision


def restore_tf32_state(state: TF32State | None) -> None:
    """Restore a snapshot returned by set_tf32_state()."""
    if state is None:
        return
    backend_state, matmul_precision = state
    restore_tf32(backend_state)
    torch.set_float32_matmul_precision(matmul_precision)


def get_environment_custom_metrics() -> dict:
    """Return real runtime environment metrics for Chapter 1 benchmarks."""
    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    gpu_memory_gb = 0.0
    if gpu_count > 0:
        gpu_memory_gb = torch.cuda.get_device_properties(0).total_memory / float(1024 ** 3)
    return compute_environment_metrics(
        gpu_count=gpu_count,
        gpu_memory_gb=gpu_memory_gb,
        cuda_version=torch.version.cuda or "",
        pytorch_version=torch.__version__,
    )
