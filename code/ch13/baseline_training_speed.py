"""Baseline end-to-end transformer training loop focused on throughput."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from ch13.training_speed_common import (
    TRAINING_SPEED_COMPARISON_UNAVAILABLE_REASON,
    TRAINING_SPEED_OUTPUT_TOLERANCE,
    TrainingSpeedConfig,
    TrainingSpeedModel,
    capture_training_state,
    make_training_batch,
)
from core.benchmark.verification_mixin import VerificationPayloadMixin
from core.harness.benchmark_harness import BaseBenchmark, BenchmarkConfig, WorkloadMetadata


class BaselineTrainingSpeedBenchmark(VerificationPayloadMixin, BaseBenchmark):
    """Eager BF16-autocast training step with static shapes."""

    comparison_unavailable_reason = TRAINING_SPEED_COMPARISON_UNAVAILABLE_REASON

    def __init__(self) -> None:
        super().__init__()
        self.cfg = TrainingSpeedConfig()
        self.model: Optional[nn.Module] = None
        self.input_ids: Optional[torch.Tensor] = None
        self.targets: Optional[torch.Tensor] = None
        self.targets_flat: Optional[torch.Tensor] = None
        self.optimizer: Optional[torch.optim.Optimizer] = None
        self.criterion: Optional[nn.Module] = None
        self.output: Optional[torch.Tensor] = None
        self.loss: Optional[torch.Tensor] = None
        self.parameter_count: int = 0
        self.autocast_dtype = torch.bfloat16
        self.input_jitter_bounds = {"input_ids": (0, self.cfg.vocab_size)}

        tokens = self.cfg.batch_size * self.cfg.seq_len
        self._workload = WorkloadMetadata(
            requests_per_iteration=float(self.cfg.batch_size),
            tokens_per_iteration=float(tokens),
        )
        self.register_workload_metadata(
            requests_per_iteration=float(self.cfg.batch_size),
            tokens_per_iteration=float(tokens),
        )

    def setup(self) -> None:

        self.model = TrainingSpeedModel(self.cfg).to(self.device).train()
        self.input_ids, self.targets = make_training_batch(self.cfg, self.device)
        self.targets_flat = self.targets.view(-1)
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=1e-2)
        self.criterion = nn.CrossEntropyLoss()
        self.parameter_count = sum(p.numel() for p in self.model.parameters())
        self.output = None
        self.loss = None
        self._synchronize()

    def _train_step(
        self,
        input_ids: torch.Tensor,
        targets_flat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.model is not None and self.optimizer is not None and self.criterion is not None
        self.optimizer.zero_grad(set_to_none=False)
        with torch.autocast(device_type="cuda", dtype=self.autocast_dtype):
            logits = self.model(input_ids)
        loss = self.criterion(logits.float().view(-1, self.cfg.vocab_size), targets_flat)
        loss.backward()
        self.optimizer.step()
        return logits, loss

    def benchmark_fn(self) -> None:
        if (
            self.model is None
            or self.input_ids is None
            or self.targets is None
            or self.targets_flat is None
            or self.optimizer is None
            or self.criterion is None
        ):
            raise RuntimeError("Benchmark not configured")
        self.output = None
        self.loss = None
        with self._nvtx_range("baseline_training_speed"):
            self.output, self.loss = self._train_step(self.input_ids, self.targets_flat)
        if self.input_ids is None:
            raise RuntimeError("benchmark_fn() requires input_ids for verification")

    def capture_verification_payload(self) -> None:
        if self.input_ids is None or self.targets is None:
            raise RuntimeError("capture_verification_payload() requires training inputs")
        if self.output is None or self.loss is None:
            raise RuntimeError("benchmark_fn() must retain its measured output and loss")
        self._set_verification_payload(
            inputs={"input_ids": self.input_ids, "targets": self.targets},
            output=self.output,
            batch_size=self.cfg.batch_size,
            parameter_count=self.parameter_count,
            precision_flags={
                "fp16": False,
                "bf16": True,
                "fp8": False,
                "tf32": torch.backends.cuda.matmul.allow_tf32 if torch.cuda.is_available() else False,
            },
            output_tolerance=TRAINING_SPEED_OUTPUT_TOLERANCE,
        )

    def get_verify_output(self) -> dict[str, torch.Tensor]:
        """Return predictions, loss, and the complete post-update training state."""
        predictions = super().get_verify_output()
        if self.loss is None or self.model is None or self.optimizer is None:
            raise RuntimeError("benchmark_fn() must retain its measured training state")
        output = {
            "predictions": predictions,
            "loss": self.loss.detach().clone(),
        }
        output.update(capture_training_state(self.model, self.optimizer))
        return output

    def teardown(self) -> None:
        self.model = None
        self.input_ids = None
        self.targets = None
        self.targets_flat = None
        self.optimizer = None
        self.criterion = None
        self.output = None
        self.loss = None
        torch.cuda.empty_cache()
        super().teardown()

    def get_config(self) -> BenchmarkConfig:
        # Keep stateful training on the same update count in both arms.
        return BenchmarkConfig(
            adaptive_iterations=False,
            iterations=30,
            warmup=10,
            enable_memory_tracking=True,
            timing_method="wall_clock",
            full_device_sync=True,
        )

    def get_workload_metadata(self) -> Optional[WorkloadMetadata]:
        return self._workload

    def get_custom_metrics(self) -> Optional[dict]:
        return {
            "graph_replay": 0.0,
            "autocast_bf16": 1.0,
        }

    def validate_result(self) -> Optional[str]:
        if self.model is None or self.input_ids is None:
            return "Model or inputs not initialized"
        if self.output is None or self.loss is None:
            return "Measured training output not initialized"
        if not torch.isfinite(self.output).all() or not torch.isfinite(self.loss).all():
            return "Measured training output contains non-finite values"
        return None


def get_benchmark() -> BaseBenchmark:
    return BaselineTrainingSpeedBenchmark()
