"""Compile the complete transformer block as one region for the Chapter 14 comparison."""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from core.utils import compile_utils as _compile_utils_patch  # noqa: F401
from core.harness.benchmark_harness import (  # noqa: E402
    BaseBenchmark,
    BenchmarkConfig,
    WorkloadMetadata,
)
from core.benchmark.verification import verification_input_seed
from core.benchmark.verification_mixin import VerificationPayloadMixin


class MLP(nn.Module):
    def __init__(self, hidden: int, mlp_hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(hidden, mlp_hidden)
        self.fc2 = nn.Linear(mlp_hidden, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.fc2(x)
        return x


class TinyTransformerBlock(nn.Module):
    """Small block to stress compile churn across sequence buckets."""

    def __init__(self, hidden: int = 1024, num_heads: int = 8, mlp_hidden: int = 4096):
        super().__init__()
        self.ln1 = nn.LayerNorm(hidden)
        self.attn = nn.MultiheadAttention(embed_dim=hidden, num_heads=num_heads, batch_first=True)
        self.ln2 = nn.LayerNorm(hidden)
        self.mlp = MLP(hidden, mlp_hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.ln1(x)
        attn_out, _ = self.attn(x, x, x, need_weights=False)
        x = residual + attn_out

        residual = x
        x = self.ln2(x)
        x = residual + self.mlp(x)
        return x


class BaselineRegionalTritonBenchmark(VerificationPayloadMixin, BaseBenchmark):
    """Full-graph compile baseline without Triton fusion."""

    def __init__(self):
        super().__init__()
        self.hidden = 1536
        self.num_heads = 12
        self.mlp_hidden = 12288
        self.batch_size = 8
        self.sequence_schedule: List[int] = [128, 256, 384, 512]
        self._step = 0
        self._verify_all_shapes = False
        self.model: Optional[nn.Module] = None
        self._compiled_model: Optional[nn.Module] = None
        self.inputs: Dict[int, torch.Tensor] = {}
        tokens = self.batch_size * sum(self.sequence_schedule) / len(self.sequence_schedule)
        self._workload = WorkloadMetadata(
            requests_per_iteration=1.0,
            tokens_per_iteration=float(tokens),
        )
        self.output = None
        self._last_input: Optional[torch.Tensor] = None
        self._verify_sequence_lengths: List[int] = []
        self._measured_sequence_lengths: List[int] = []
        self._latest_sequence_length: Optional[int] = None
        self._measured_capture_started = False
        self._verify_output_buffer: Optional[torch.Tensor] = None
        self.parameter_count: int = 0
        self._verification_payload = None
        self.register_workload_metadata(
            requests_per_iteration=1.0,
            tokens_per_iteration=float(tokens),
        )

    def setup(self) -> None:
        self._step = 0
        self.story_metadata = None
        self._verify_all_shapes = verification_input_seed.get() is not None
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

        # Full-model compile with Inductor so the comparison isolates compile
        # scope rather than backend quality.
        self._compiled_model = torch.compile(
            self.model,
            backend="inductor",
            fullgraph=False,
            dynamic=True,
            mode="max-autotune",
        )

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
        self.parameter_count = sum(p.numel() for p in self.model.parameters())

        # Match the regional arm's three setup passes over every bucket.
        with torch.inference_mode():
            for _ in range(3):
                for seq in self.sequence_schedule:
                    _ = self._compiled_model(self.inputs[seq])

        self.register_workload_metadata(
            requests_per_iteration=self._workload.requests_per_iteration,
            tokens_per_iteration=self._workload.tokens_per_iteration,
        )
        self._synchronize()

    def _next_sequence_length(self) -> int:
        seq = self.sequence_schedule[self._step % len(self.sequence_schedule)]
        self._step += 1
        return seq

    def _output_slice(self, seq_len: int) -> torch.Tensor:
        if self._verify_output_buffer is None:
            raise RuntimeError("Verification output buffer is not initialized")
        seq_index = self.sequence_schedule.index(seq_len)
        start = self.batch_size * self.hidden * sum(self.sequence_schedule[:seq_index])
        end = start + self.batch_size * self.hidden * seq_len
        return self._verify_output_buffer[start:end]

    def _retain_output(self, seq_len: int, output: torch.Tensor) -> None:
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
        if seq_len in self._verify_sequence_lengths:
            if not torch.equal(destination, candidate):
                raise RuntimeError(
                    f"Repeated measured output changed for sequence bucket {seq_len}"
                )
            return
        destination.copy_(candidate)
        self._verify_sequence_lengths.append(seq_len)

    def prepare_timed_iteration(self) -> None:
        self.output = None
        self._latest_sequence_length = None
        if self._verify_all_shapes or self._measured_capture_started:
            return
        self._verify_sequence_lengths.clear()
        self._measured_sequence_lengths.clear()
        self._measured_capture_started = True

    def finalize_iteration_metrics(self) -> None:
        if self._verify_all_shapes:
            return None
        if self._latest_sequence_length is None or self.output is None:
            raise RuntimeError("Timed iteration must produce an output")
        self._retain_output(self._latest_sequence_length, self.output)
        self._measured_sequence_lengths.append(self._latest_sequence_length)
        self._latest_sequence_length = None
        return None

    def benchmark_fn(self) -> None:
        if self._compiled_model is None:
            raise RuntimeError("Model not initialized")

        if self._verify_all_shapes:
            self._verify_sequence_lengths.clear()
            with torch.inference_mode(), self._nvtx_range("baseline_regional_triton"):
                for seq_len in self.sequence_schedule:
                    self.output = self._compiled_model(self.inputs[seq_len])
                    self._retain_output(seq_len, self.output)
            self._latest_sequence_length = self.sequence_schedule[-1]
            self._last_input = self.inputs[self.sequence_schedule[-1]]
            self._payload_dtype = self._last_input.dtype
            return

        seq_len = self._next_sequence_length()
        x = self.inputs[seq_len]

        with torch.inference_mode(), self._nvtx_range("baseline_regional_triton"):
            self._last_input = x
            self.output = self._compiled_model(x)
        if self.output is None or self._last_input is None:
            raise RuntimeError("benchmark_fn() must produce output")
        self._latest_sequence_length = seq_len
        self._payload_dtype = self._last_input.dtype

    def capture_verification_payload(self) -> None:
        if self.model is None or self._verify_output_buffer is None:
            raise RuntimeError("setup() must initialize the model and verification output buffer")
        scheduled = set(self.sequence_schedule)
        sequence_lengths = self._verify_sequence_lengths
        if not self._verify_all_shapes:
            sequence_lengths = self._measured_sequence_lengths
            if not sequence_lengths:
                raise RuntimeError("Timing hooks did not capture a measured sequence bucket")
            counts = Counter(sequence_lengths)
            if counts.keys() != scheduled:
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
        if set(self._verify_sequence_lengths) != scheduled:
            raise RuntimeError("Verification must retain an output for every sequence bucket")

        dtype = self._payload_dtype
        verify_inputs = {f"input_{seq_len}": self.inputs[seq_len] for seq_len in self.sequence_schedule}
        # The regional arm wraps its MLP in a compiled module. Use the shared
        # block's parameter order instead of compiler-dependent name prefixes.
        verify_inputs.update(
            (f"parameter_{index}", value.detach())
            for index, value in enumerate(self.model.parameters())
        )
        verify_inputs["sequence_lengths"] = torch.tensor(sequence_lengths, dtype=torch.int64, device="cpu")
        self._set_verification_payload(
            inputs=verify_inputs,
            output=self._verify_output_buffer,
            batch_size=self.batch_size,
            parameter_count=self.parameter_count,
            precision_flags={
                "fp16": dtype == torch.float16,
                "bf16": dtype == torch.bfloat16,
                "fp8": False,
                "tf32": torch.backends.cuda.matmul.allow_tf32,
            },
            output_tolerance=(1e-2, 5e-2),
        )

    def teardown(self) -> None:
        self.model = None
        self._compiled_model = None
        self.inputs.clear()
        self._verify_sequence_lengths.clear()
        self._measured_sequence_lengths.clear()
        self._latest_sequence_length = None
        self._measured_capture_started = False
        self._verify_output_buffer = None
        super().teardown()

    def get_config(self) -> BenchmarkConfig:
        return BenchmarkConfig(
            iterations=8,
            warmup=10,  # Required to exclude JIT/compile overhead from timing
            adaptive_iterations=False,  # Stateful seq schedule must run fixed counts for verification
            enable_memory_tracking=False,
            enable_profiling=False,
            setup_timeout_seconds=300,
            measurement_timeout_seconds=300,
        )

    def get_workload_metadata(self) -> Optional[WorkloadMetadata]:
        return self._workload

    def get_custom_metrics(self) -> Optional[dict]:
        """Return domain-specific metrics using standardized helper."""
        from core.benchmark.metrics import compute_triton_metrics
        return compute_triton_metrics(
            num_elements=getattr(self, 'N', getattr(self, 'num_elements', 1024)),
            elapsed_ms=getattr(self, '_last_elapsed_ms', None),
            block_size=getattr(self, 'BLOCK_SIZE', 1024),
            num_warps=getattr(self, 'num_warps', 4),
        )

    def validate_result(self) -> Optional[str]:
        if self.model is None:
            return "Model not initialized"
        return None


def get_benchmark() -> BaseBenchmark:
    return BaselineRegionalTritonBenchmark()
