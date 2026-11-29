"""optimized_regional_compile.py - Regional torch.compile (MLP-only).

Compiles only the MLP subgraph while keeping the BF16 workload, compiler flags,
and Transformer math identical to the whole-graph baseline. This isolates
regional compilation as the comparison variable.
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from core.benchmark.verification import verification_input_seed
from core.benchmark.verification_mixin import VerificationPayloadMixin
from core.harness.benchmark_harness import (  # noqa: E402
    BaseBenchmark,
    BenchmarkConfig,
    WorkloadMetadata,
)
from core.utils import compile_utils as _compile_utils_patch  # noqa: F401


class RegionalMLP(nn.Module):
    """MLP with torch.compile for kernel fusion (the regional hot path).
    
    This demonstrates Chapter 13's regional compilation strategy:
    - Only compile the compute-intensive MLP subgraph
    - Keep attention/layernorm eager for better dynamic shape handling
    - Get compilation benefits without full-graph recompilation overhead
    
    Key optimization: The MLP is the compute-intensive portion where fusion
    provides the most benefit. Compiling just this region avoids recompilation
    overhead from attention's dynamic masking while still getting speedups.
    """

    def __init__(self, hidden: int, mlp_hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(hidden, mlp_hidden)
        self.fc2 = nn.Linear(mlp_hidden, hidden)
        self._compiled = None

    def _forward_impl(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.fc2(x)
        return x

    def compile_mlp(self) -> None:
        """Compile the MLP after model is on device."""
        self._compiled = torch.compile(
            self._forward_impl,
            backend="inductor",
            fullgraph=True,
            # Match the whole-block arm. Each fixed schedule bucket gets the
            # same static compilation policy in both variants.
            dynamic=False,
            mode="default",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._compiled is not None:
            return self._compiled(x)
        return self._forward_impl(x)


class TinyTransformerBlock(nn.Module):
    """Transformer block using a regionally-compiled MLP."""

    def __init__(self, hidden: int = 1024, num_heads: int = 8, mlp_hidden: int = 4096):
        super().__init__()
        self.ln1 = nn.LayerNorm(hidden)
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden,
            num_heads=num_heads,
            batch_first=True,
        )
        self.ln2 = nn.LayerNorm(hidden)
        self.mlp = RegionalMLP(hidden, mlp_hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.ln1(x)
        attn_out, _ = self.attn(x, x, x, need_weights=False)
        x = residual + attn_out

        residual = x
        x = self.ln2(x)
        x = residual + self.mlp(x)
        return x


class OptimizedRegionalCompileBenchmark(VerificationPayloadMixin, BaseBenchmark):
    """Optimized: compile only the MLP region, keep the rest eager."""

    def __init__(self):
        super().__init__()
        # Larger workload to amortize compile overhead and show benefits
        self.hidden = 2048
        self.num_heads = 16
        self.mlp_hidden = 16384
        self.batch_size = 16
        self.sequence_schedule: List[int] = [256, 512, 1024, 1536]
        self._step = 0
        self._verify_all_shapes = False

        self.model: Optional[nn.Module] = None
        self.inputs: Dict[int, torch.Tensor] = {}
        self._verify_outputs: Dict[int, torch.Tensor] = {}
        self._verify_sequence_lengths: List[int] = []
        self._measured_sequence_lengths: List[int] = []
        self._latest_sequence_length: Optional[int] = None
        self._measured_capture_started = False
        self._verify_output_buffer: Optional[torch.Tensor] = None

        tokens = self.batch_size * sum(self.sequence_schedule) / len(self.sequence_schedule)
        self._workload = WorkloadMetadata(
            requests_per_iteration=1.0,
            tokens_per_iteration=float(tokens),
        )
        self.output = None
        self.register_workload_metadata(
            requests_per_iteration=1.0,
            tokens_per_iteration=float(tokens),
        )

    def setup(self) -> None:
        self._step = 0
        self.story_metadata = None
        self._verify_all_shapes = verification_input_seed.get() is not None
        self._verify_outputs.clear()
        self._verify_sequence_lengths.clear()
        self._measured_sequence_lengths.clear()
        self._latest_sequence_length = None
        self._measured_capture_started = False
        requests_per_iteration = (
            float(len(self.sequence_schedule)) if self._verify_all_shapes else 1.0
        )
        tokens_per_iteration = (
            float(self.batch_size * sum(self.sequence_schedule))
            if self._verify_all_shapes
            else float(
                self.batch_size
                * sum(self.sequence_schedule)
                / len(self.sequence_schedule)
            )
        )
        self._workload = WorkloadMetadata(
            requests_per_iteration=requests_per_iteration,
            tokens_per_iteration=tokens_per_iteration,
        )
        self.model = TinyTransformerBlock(
            hidden=self.hidden,
            num_heads=self.num_heads,
            mlp_hidden=self.mlp_hidden,
        ).to(self.device, dtype=torch.bfloat16).eval()
        self.model.mlp.compile_mlp()

        for seq in self.sequence_schedule:
            self.inputs[seq] = torch.randn(
                self.batch_size,
                seq,
                self.hidden,
                device=self.device,
                dtype=torch.bfloat16,
            )
        self._verify_output_buffer = torch.empty(
            self.batch_size * sum(self.sequence_schedule) * self.hidden,
            device=self.device,
            dtype=torch.float32,
        )

        with torch.inference_mode():
            for _ in range(5):
                for seq in self.sequence_schedule:
                    _ = self.model(self.inputs[seq])

        self.register_workload_metadata(
            requests_per_iteration=self._workload.requests_per_iteration,
            tokens_per_iteration=self._workload.tokens_per_iteration,
        )

    def _next_sequence_length(self) -> int:
        seq = self.sequence_schedule[self._step % len(self.sequence_schedule)]
        self._step += 1
        return seq

    def _output_slice(self, seq_len: int) -> torch.Tensor:
        if self._verify_output_buffer is None:
            raise RuntimeError("Verification output buffer is not initialized")
        seq_index = self.sequence_schedule.index(seq_len)
        start = sum(
            self.inputs[scheduled].numel()
            for scheduled in self.sequence_schedule[:seq_index]
        )
        end = start + self.inputs[seq_len].numel()
        return self._verify_output_buffer[start:end]

    def _retain_measured_output(self, seq_len: int, output: torch.Tensor) -> None:
        destination = self._output_slice(seq_len)
        expected_shape = self.inputs[seq_len].shape
        if output.shape != expected_shape:
            raise RuntimeError(
                f"Unexpected output shape for sequence bucket {seq_len}: "
                f"expected {tuple(expected_shape)}, got {tuple(output.shape)}"
            )
        candidate = output.reshape(-1)
        if destination.numel() != candidate.numel():
            raise RuntimeError(f"Unexpected output size for sequence bucket {seq_len}")
        if destination.untyped_storage().data_ptr() == output.untyped_storage().data_ptr():
            raise RuntimeError(
                f"Measured output aliases verification storage for sequence bucket {seq_len}"
            )
        retained = self._verify_outputs.get(seq_len)
        if retained is not None:
            if not torch.equal(retained, candidate):
                raise RuntimeError(
                    f"Repeated measured output changed for sequence bucket {seq_len}"
                )
            return
        destination.copy_(candidate)
        self._verify_outputs[seq_len] = destination
        self._verify_sequence_lengths = [
            scheduled
            for scheduled in self.sequence_schedule
            if scheduled in self._verify_outputs
        ]

    def prepare_timed_iteration(self) -> None:
        self.output = None
        self._latest_sequence_length = None
        if self._verify_all_shapes or self._measured_capture_started:
            return
        self._verify_outputs.clear()
        self._verify_sequence_lengths.clear()
        self._measured_sequence_lengths.clear()
        self._measured_capture_started = True

    def finalize_iteration_metrics(self) -> None:
        if self._verify_all_shapes:
            return None
        if self._latest_sequence_length is None or self.output is None:
            raise RuntimeError("timed iteration must produce an output")
        seq_len = self._latest_sequence_length
        self._latest_sequence_length = None
        self._retain_measured_output(seq_len, self.output)
        self._measured_sequence_lengths.append(seq_len)
        return None

    def benchmark_fn(self) -> None:
        if self.model is None:
            raise RuntimeError("Model not initialized")

        if self._verify_all_shapes:
            self._verify_outputs.clear()
            with torch.inference_mode(), self._nvtx_range("optimized_regional_compile"):
                for seq_len in self.sequence_schedule:
                    self.output = self.model(self.inputs[seq_len])
                    self._verify_outputs[seq_len] = self.output
            self._verify_sequence_lengths = list(self.sequence_schedule)
            return

        seq_len = self._next_sequence_length()
        x = self.inputs[seq_len]
        with torch.inference_mode(), self._nvtx_range("optimized_regional_compile"):
            self.output = self.model(x)
        if self.output is None:
            raise RuntimeError("benchmark_fn() must produce output for verification")
        self._latest_sequence_length = seq_len

    def capture_verification_payload(self) -> None:
        if self._verify_output_buffer is None or self.model is None:
            raise RuntimeError("benchmark_fn() must run before capture_verification_payload()")
        output_buffer = self._verify_output_buffer.reshape(-1)
        sequence_lengths = self._verify_sequence_lengths
        if self._verify_all_shapes:
            if self._verify_sequence_lengths != self.sequence_schedule:
                raise RuntimeError("verification must execute every sequence bucket")
        else:
            sequence_lengths = self._measured_sequence_lengths
            if not sequence_lengths:
                raise RuntimeError("Timing hooks did not capture a measured sequence bucket")
            counts = Counter(sequence_lengths)
            if counts.keys() != set(self.sequence_schedule):
                raise RuntimeError(
                    "Timed iterations must cover every sequence bucket "
                    f"(expected {self.sequence_schedule}, measured {sorted(counts)})"
                )
            if len(set(counts.values())) != 1:
                raise RuntimeError(f"Timed iterations must weight every sequence bucket equally (counts {dict(counts)})")
            self.story_metadata = {
                "timed_sequence_lengths": list(sequence_lengths),
                "timed_sequence_counts": {str(length): counts[length] for length in self.sequence_schedule},
            }
            self._workload = WorkloadMetadata(
                requests_per_iteration=1.0,
                tokens_per_iteration=float(
                    self.batch_size
                    * sum(self._measured_sequence_lengths)
                    / len(self._measured_sequence_lengths)
                ),
            )
            self.register_workload_metadata(
                requests_per_iteration=self._workload.requests_per_iteration,
                tokens_per_iteration=self._workload.tokens_per_iteration,
            )
        if set(self._verify_outputs) != set(self.sequence_schedule):
            raise RuntimeError("Verification must retain an output for every sequence bucket")

        offset = 0
        for seq_len in self.sequence_schedule:
            output = self._verify_outputs[seq_len]
            next_offset = offset + output.numel()
            destination = output_buffer[offset:next_offset]
            if self._verify_all_shapes:
                destination.copy_(output.reshape(-1))
            elif output.data_ptr() != destination.data_ptr():
                raise RuntimeError(
                    f"Measured output snapshot lost packed-buffer custody for sequence bucket {seq_len}"
                )
            offset = next_offset
        verify_output = output_buffer[:offset]
        verify_inputs = {
            f"input_{seq_len}": self.inputs[seq_len]
            for seq_len in self.sequence_schedule
        }
        verify_inputs.update({
            f"model.{name}": tensor
            for name, tensor in self.model.state_dict(keep_vars=True).items()
        })
        verify_inputs["sequence_lengths"] = torch.tensor(sequence_lengths, dtype=torch.int64, device="cpu")
        self._set_verification_payload(
            inputs=verify_inputs,
            output=verify_output,
            batch_size=self.batch_size,
            parameter_count=sum(parameter.numel() for parameter in self.model.parameters()),
            precision_flags={
                "fp16": False,
                "bf16": True,
                "fp8": False,
                "tf32": torch.backends.cuda.matmul.allow_tf32 if torch.cuda.is_available() else False,
            },
            output_tolerance=(1e-2, 5e-2),
        )

    def teardown(self) -> None:
        self.model = None
        self.inputs.clear()
        self.output = None
        self._verify_outputs.clear()
        self._verify_sequence_lengths.clear()
        self._measured_sequence_lengths.clear()
        self._latest_sequence_length = None
        self._measured_capture_started = False
        self._verify_output_buffer = None
        super().teardown()

    def get_config(self) -> BenchmarkConfig:
        # NOTE: warmup=10 is REQUIRED to ensure torch.compile JIT overhead is NOT
        # included in measurements. The first few calls trigger compilation.
        return BenchmarkConfig(
            adaptive_iterations=False,
            iterations=8,
            warmup=10,  # Required for torch.compile - excludes JIT overhead from timing
            enable_memory_tracking=False,
            enable_profiling=False,
            setup_timeout_seconds=300,
            measurement_timeout_seconds=300,
        )

    def get_workload_metadata(self) -> Optional[WorkloadMetadata]:
        return self._workload

    def get_custom_metrics(self) -> Optional[dict]:
        from core.benchmark.metrics import compute_precision_metrics
        return compute_precision_metrics(
            fp32_time_ms=None,
            reduced_precision_time_ms=getattr(self, '_last_elapsed_ms', None),
            precision_type="bf16",
        )

    def validate_result(self) -> Optional[str]:
        if self.model is None:
            return "Model not initialized"
        return None


def get_benchmark() -> BaseBenchmark:
    return OptimizedRegionalCompileBenchmark()
