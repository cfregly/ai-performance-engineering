"""Optimized training-speed benchmark using CUDA graph replay."""

from __future__ import annotations

import copy
from typing import Optional

import torch

from ch13.baseline_training_speed import BaselineTrainingSpeedBenchmark
from core.harness.benchmark_harness import BaseBenchmark, BenchmarkConfig


class OptimizedTrainingSpeedBenchmark(BaselineTrainingSpeedBenchmark):
    """Replay the fixed-shape training step from a captured CUDA graph."""

    def __init__(self) -> None:
        super().__init__()
        self.graph: Optional[torch.cuda.CUDAGraph] = None
        self.capture_stream: Optional[torch.cuda.Stream] = None
        self.static_input: Optional[torch.Tensor] = None
        self.static_target: Optional[torch.Tensor] = None
        self.static_target_flat: Optional[torch.Tensor] = None
        self._graph_output: Optional[torch.Tensor] = None
        self._graph_loss: Optional[torch.Tensor] = None

    def setup(self) -> None:
        super().setup()
        if any(v is None for v in (self.model, self.input_ids, self.targets, self.optimizer, self.criterion)):
            raise RuntimeError("Benchmark not configured")

        saved_model_state = copy.deepcopy(self.model.state_dict())
        saved_opt_state = copy.deepcopy(self.optimizer.state_dict())

        if self.targets_flat is None:
            raise RuntimeError("Benchmark target view not configured")

        for _ in range(3):
            self._train_step(self.input_ids, self.targets_flat)
        self._synchronize()
        self.model.load_state_dict(saved_model_state)
        self.optimizer.load_state_dict(saved_opt_state)

        self.static_input = self.input_ids.clone()
        self.static_target = self.targets.clone()
        self.static_target_flat = self.static_target.view(-1)
        self.graph = torch.cuda.CUDAGraph()
        self.capture_stream = torch.cuda.Stream()
        self.capture_stream.wait_stream(torch.cuda.current_stream(device=self.device))

        def _captured_step() -> None:
            self._graph_output, self._graph_loss = self._train_step(
                self.static_input,
                self.static_target_flat,
            )

        with torch.cuda.stream(self.capture_stream):
            with torch.cuda.graph(self.graph, stream=self.capture_stream):
                _captured_step()
        self.capture_stream.synchronize()

        self.model.load_state_dict(saved_model_state)
        self.optimizer.load_state_dict(saved_opt_state)
        self.output = None
        self.loss = None

    def benchmark_fn(self) -> None:
        if (
            self.graph is None
            or self.capture_stream is None
            or self.input_ids is None
            or self.targets is None
            or self.static_input is None
            or self.static_target is None
            or self.static_target_flat is None
            or self._graph_output is None
            or self._graph_loss is None
        ):
            raise RuntimeError("CUDA graph not initialized")

        self.output = None
        self.loss = None
        current_stream = torch.cuda.current_stream(device=self.device)
        self.capture_stream.wait_stream(current_stream)
        with self._nvtx_range("training_speed"):
            with torch.cuda.stream(self.capture_stream):
                self.static_input.copy_(self.input_ids)
                self.static_target.copy_(self.targets)
                self.graph.replay()
            current_stream.wait_stream(self.capture_stream)
            self.output = self._graph_output
            self.loss = self._graph_loss

    def teardown(self) -> None:
        self.graph = None
        self.capture_stream = None
        self.static_input = None
        self.static_target = None
        self.static_target_flat = None
        self._graph_output = None
        self._graph_loss = None
        super().teardown()

    def get_custom_streams(self) -> list["torch.cuda.Stream"]:
        if self.capture_stream is None:
            return []
        return [self.capture_stream]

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

    def get_custom_metrics(self) -> Optional[dict]:
        return {
            "graph_replay": 1.0,
            "autocast_bf16": 1.0,
        }


def get_benchmark() -> BaseBenchmark:
    return OptimizedTrainingSpeedBenchmark()
