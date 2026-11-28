"""Reusable prefill and decode replicas with fixed CUDA graph replay on one GPU."""

from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.distributed as dist
import copy

from typing import Optional

from ch04.reduction_common import ReusableReductionMlp, disaggregated_phase_parameters
from core.common.device_utils import resolve_local_rank
from core.harness.benchmark_harness import (
    BaseBenchmark,
    BenchmarkConfig,
    WorkloadMetadata,
)
from core.benchmark.verification_mixin import VerificationPayloadMixin

class OptimizedDisaggregatedBenchmark(VerificationPayloadMixin, BaseBenchmark):
    """Reuse each phase's buffers and replay both fixed shapes in one CUDA graph."""

    multi_gpu_required = False
    story_metadata = {
        "comparison_reason": (
            "The single-GPU candidate uses reusable prefill and decode replicas "
            "and defaults to fixed-shape CUDA graph replay"
        ),
    }
    
    def __init__(self):
        super().__init__()
        self.prefill_model = None
        self.decode_model = None
        self.prefill_input = None
        self.decode_input = None
        self.prefill_output = None
        self.output = None
        self._phase_output_buffers: tuple[torch.Tensor, torch.Tensor] | None = None
        self._captured_phase_inputs: dict[str, torch.Tensor] | None = None
        self._phase_graph: torch.cuda.CUDAGraph | None = None
        self.is_distributed = False
        self.rank = 0
        self.world_size = 1
        self.batch_size = 2
        self.prefill_len = 512
        self.hidden_dim = 256
        self._payload_parameter_count = 0
        tokens = self.batch_size * (self.prefill_len + 1)  # include decode token
        self._workload = WorkloadMetadata(
            requests_per_iteration=float(self.batch_size),
            tokens_per_iteration=float(tokens),
        )
    
    def setup(self) -> None:
        """Setup: Initialize separate models for prefill and decode."""
        self._phase_graph = None
        self._captured_phase_inputs = None
        self._phase_output_buffers = None
        self._verification_payload = None
        self.prefill_output = None
        self.output = None
        # Only initialize distributed when launched under torchrun.
        if dist.is_available() and "RANK" in os.environ and "WORLD_SIZE" in os.environ:
            local_rank = resolve_local_rank()
            if torch.cuda.is_available():
                torch.cuda.set_device(local_rank)
            if not dist.is_initialized():
                dist.init_process_group(
                    backend="nccl",
                    init_method="env://",
                    device_id=local_rank,
                )
            self.is_distributed = True
            self.rank = dist.get_rank()
            self.world_size = dist.get_world_size()

        
        # This one-GPU example separates phase state and replays fixed shapes.
        # Actual placement on different ranks is covered by the distributed labs.
        base_model = ReusableReductionMlp(self.hidden_dim, self.hidden_dim * 2).to(self.device).eval()
        self.prefill_model = base_model
        # The decode replica has the same weights and its own reusable buffers.
        self.decode_model = copy.deepcopy(base_model)
        model_param_count = sum(p.numel() for p in base_model.parameters())
        self._payload_parameter_count = model_param_count
        
        if self.is_distributed:
            # Optional distributed execution replicates both phase models per rank.
            self.prefill_model = nn.parallel.DistributedDataParallel(self.prefill_model)
            self.decode_model = nn.parallel.DistributedDataParallel(self.decode_model)
        
        # Simulate prefill (long context) and decode (single token) inputs
        self.prefill_input = torch.randn(self.batch_size, self.prefill_len, self.hidden_dim, device=self.device)
        self.decode_input = torch.randn(self.batch_size, 1, self.hidden_dim, device=self.device)
        self._synchronize()
        if self.device.type == "cuda":
            self._capture_phase_graph()
        else:
            with torch.inference_mode():
                self._phase_output_buffers = self._run_phases()
        assert self._phase_output_buffers is not None
        prefill_buffer, decode_buffer = self._phase_output_buffers
        if prefill_buffer.data_ptr() == decode_buffer.data_ptr():
            raise RuntimeError("Disaggregated phase outputs must use distinct reusable buffers")
        self.register_workload_metadata(
            requests_per_iteration=self._workload.requests_per_iteration,
            tokens_per_iteration=self._workload.tokens_per_iteration,
        )
    
    def _run_phase(self, model: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
        output = model(inputs)
        if self.is_distributed:
            dist.all_reduce(output, op=dist.ReduceOp.SUM)
            output.div_(self.world_size)
        return output

    def _run_phases(self) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.prefill_model is not None and self.decode_model is not None
        assert self.prefill_input is not None and self.decode_input is not None
        return (
            self._run_phase(self.prefill_model, self.prefill_input),
            self._run_phase(self.decode_model, self.decode_input),
        )

    def _capture_phase_graph(self) -> None:
        with torch.cuda.device(self.device), torch.inference_mode():
            current_stream = torch.cuda.current_stream(self.device)
            capture_stream = torch.cuda.Stream(device=self.device)
            capture_stream.wait_stream(current_stream)
            with torch.cuda.stream(capture_stream):
                for _ in range(3):
                    self._phase_output_buffers = self._run_phases()
            capture_stream.synchronize()

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=capture_stream):
                captured_outputs = self._run_phases()
            assert self._phase_output_buffers is not None
            for warmed, captured in zip(self._phase_output_buffers, captured_outputs, strict=True):
                if warmed.data_ptr() != captured.data_ptr():
                    raise RuntimeError("Disaggregated graph capture replaced a reusable phase output")
            current_stream.wait_stream(capture_stream)
        self._captured_phase_inputs = self._phase_inputs()
        self._phase_graph = graph

    def prepare_timed_iteration(self) -> None:
        """Invalidate both warmed destinations outside the replay timing window."""
        if self._phase_output_buffers is None:
            raise RuntimeError("Disaggregated phase outputs are not initialized")
        self.prefill_output = None
        self.output = None
        self._verification_payload = None
        with torch.inference_mode():
            for output in self._phase_output_buffers:
                output.fill_(float("nan"))
        self._synchronize()

    def benchmark_fn(self) -> None:
        """Replay both phases on the stream used by the harness timing events."""
        with self._nvtx_range("optimized_disaggregated"):
            if self._phase_graph is not None and self._phase_output_buffers is not None:
                self._phase_graph.replay()
                self.prefill_output, self.output = self._phase_output_buffers
            elif self.device.type == "cuda":
                raise RuntimeError("Disaggregated CUDA graph is not initialized")
            else:
                with torch.inference_mode():
                    self.prefill_output, self.output = self._run_phases()

    def finalize_iteration_metrics(self) -> None:
        self._require_measured_outputs()

    def _require_measured_outputs(self) -> tuple[torch.Tensor, torch.Tensor]:
        prefill_output = self.prefill_output
        decode_output = self.output
        if prefill_output is None or decode_output is None:
            raise RuntimeError("Disaggregated benchmark did not produce both phase outputs")
        if not torch.isfinite(prefill_output).all().item():
            raise RuntimeError("Disaggregated prefill output was not completely written or is nonfinite")
        if not torch.isfinite(decode_output).all().item():
            raise RuntimeError("Disaggregated decode output was not completely written or is nonfinite")
        return prefill_output, decode_output

    def _phase_inputs(self) -> dict[str, torch.Tensor]:
        if (
            self.prefill_model is None or self.decode_model is None or self.prefill_input is None
            or self.decode_input is None
        ):
            raise RuntimeError("setup() must be called before capture_verification_payload()")
        return {
            "prefill": self.prefill_input,
            "decode": self.decode_input,
            **disaggregated_phase_parameters(self.prefill_model, phase="prefill"),
            **disaggregated_phase_parameters(self.decode_model, phase="decode"),
        }

    def capture_verification_payload(self) -> None:
        prefill_output, decode_output = self._require_measured_outputs()
        inputs = self._captured_phase_inputs
        if inputs is None:
            inputs = self._phase_inputs()
        self._set_verification_payload(
            inputs=inputs,
            output=torch.cat((prefill_output, decode_output), dim=1).to(dtype=torch.float32),
            batch_size=int(self.batch_size),
            parameter_count=self._payload_parameter_count,
            precision_flags={
                "fp16": False,
                "bf16": False,
                "fp8": False,
                "tf32": torch.backends.cuda.matmul.allow_tf32 if torch.cuda.is_available() else False,
            },
            output_tolerance=(1e-5, 1e-5),
        )

    
    def teardown(self) -> None:
        """Teardown: Clean up resources."""
        self._phase_graph = None
        self._phase_output_buffers = None
        self._captured_phase_inputs = None
        self.prefill_model = None
        self.decode_model = None
        self.prefill_input = None
        self.decode_input = None
        self.prefill_output = None
        self.output = None
        if self.is_distributed and dist.is_initialized():
            dist.destroy_process_group()
        super().teardown()
    
    def get_config(self) -> BenchmarkConfig:
        """Return benchmark configuration."""
        return BenchmarkConfig(
            iterations=10,
            warmup=5,
        )
    
    def validate_result(self) -> Optional[str]:
        """Validate benchmark result."""
        if self.prefill_model is None or self.decode_model is None:
            return "Models not initialized"
        if self.prefill_input is None or self.decode_input is None:
            return "Inputs not initialized"
        return None
    def get_verify_output(self) -> torch.Tensor:
        """Return output tensor for verification comparison."""
        return super().get_verify_output()

    def get_input_signature(self) -> dict:
        """Return input signature for verification."""
        return super().get_input_signature()

    def get_output_tolerance(self) -> tuple:
        """Return tolerance for numerical comparison."""
        return (1e-5, 1e-5)


def get_benchmark() -> BaseBenchmark:
    """Factory function for harness discovery."""
    return OptimizedDisaggregatedBenchmark()
