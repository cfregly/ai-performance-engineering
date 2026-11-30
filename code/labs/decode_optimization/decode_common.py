"""Decode loop microbenchmark with baseline and optimized paths.

Shared helpers and configs for the decode_optimization lab variants.
Tests serving optimizations (pinned memory, streams, CUDA graphs, FP8/FP4, torch.compile)
on a simplified MLP-based decode loop.
"""

from __future__ import annotations

import os
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn

from core.profiling.nvtx_helper import standardize_nvtx_label

try:
    from core.harness.arch_config import prefer_sdpa_backends
    from core.utils.compile_utils import enable_tf32
except Exception:  # pragma: no cover - defensive import
    prefer_sdpa_backends = None  # type: ignore
    enable_tf32 = None  # type: ignore

from core.benchmark.verification_mixin import VerificationPayloadMixin
from core.benchmark.wrapper_utils import attach_benchmark_metadata as attach_benchmark_metadata
from core.harness.benchmark_harness import BaseBenchmark, BenchmarkConfig
from core.harness.hardware_capabilities import detect_capabilities

try:  # Optional but strongly recommended for fast variants
    import transformer_engine.pytorch as te
    import transformer_engine.pytorch.constants as te_constants
    from transformer_engine.pytorch import LayerNormMLP as TELayerNormMLP
    from transformer_engine.pytorch import Linear as TELinear
    from transformer_engine.pytorch import quantized_model_init

    TE_AVAILABLE = True
except Exception:  # pragma: no cover - safe fallback
    te = None  # type: ignore
    TELinear = None  # type: ignore
    TELayerNormMLP = None  # type: ignore
    quantized_model_init = None  # type: ignore
    te_constants = None  # type: ignore
    TE_AVAILABLE = False

_CUDA_NVTX = None
_CUDA_NVTX_INITIALIZED = False
_GRAPH_POOL_TRIM = getattr(torch.cuda, "graph_pool_trim", None)
_CUDA_MATMUL_BACKEND = getattr(torch.backends.cuda, "matmul", None)
_CUDNN_BACKEND = getattr(torch.backends, "cudnn", None)
_HAS_CUDA_MATMUL_ALLOW_TF32 = (
    _CUDA_MATMUL_BACKEND is not None and hasattr(_CUDA_MATMUL_BACKEND, "allow_tf32")
)
_HAS_CUDNN_ALLOW_TF32 = _CUDNN_BACKEND is not None and hasattr(_CUDNN_BACKEND, "allow_tf32")


def _cuda_nvtx():
    global _CUDA_NVTX, _CUDA_NVTX_INITIALIZED
    if not _CUDA_NVTX_INITIALIZED:
        try:
            import torch.cuda.nvtx as nvtx  # type: ignore
        except Exception:
            nvtx = None  # type: ignore
        _CUDA_NVTX = nvtx
        _CUDA_NVTX_INITIALIZED = True
    return _CUDA_NVTX


def _te_version_at_least(major: int, minor: int = 0) -> bool:
    if not TE_AVAILABLE or not hasattr(te, "__version__"):
        return False
    try:
        parts = te.__version__.split(".")
        return int(parts[0]) > major or (int(parts[0]) == major and int(parts[1]) >= minor)
    except Exception:
        return False


def _is_blackwell_family() -> bool:
    cap = detect_capabilities()
    if cap is not None:
        # Treat SM 10.x, SM 12.0 (RTX 50 / RTX PRO) and SM 12.1 (GB10) as Blackwell-class for defaults.
        return cap.architecture in {"blackwell", "blackwell_ultra", "blackwell_consumer", "grace_blackwell"}
    if not torch.cuda.is_available():
        raise RuntimeError(
            "Cannot determine architecture: capability probe unavailable and CUDA not available."
        )
    cc_major, _ = torch.cuda.get_device_capability()
    return cc_major >= 10


@dataclass
class DecodeConfig:
    batch_size: int = 4
    prompt_tokens: int = 256
    decode_tokens: int = 64
    prefetch_batches: int = 1
    host_payload_mb: int = 0
    hidden_size: int = 1024
    vocab_size: int = 8192
    use_fp8: bool = False
    use_fp4: bool = False
    use_te_mlp: bool = False
    use_pinned_host: bool = False
    use_copy_stream: bool = False
    use_compute_stream: bool = False
    use_cuda_graphs: bool = False
    graph_full_iteration: bool = False
    use_torch_compile: bool = False
    reuse_device_prompt: bool = False
    reuse_prefill_state: bool = False
    candidate_vocab_size: int = 0
    candidate_logits_only: bool = False
    iterations: int = 8
    warmup: int = 10
    label: str = "decode_optimization"


def _uses_transformer_engine_modules(cfg: DecodeConfig) -> bool:
    """Return whether this configuration constructs TE modules in the compiled path."""
    return bool(cfg.use_fp8 or cfg.use_fp4 or cfg.use_te_mlp)


class DecodeBenchmark(VerificationPayloadMixin, BaseBenchmark):
    """Lightweight decode loop benchmark for testing serving optimizations."""

    def __init__(self, cfg: DecodeConfig):
        super().__init__()
        self.cfg = cfg
        self.dtype = torch.bfloat16
        self.copy_stream: Optional[torch.cuda.Stream] = None
        self.compute_stream: Optional[torch.cuda.Stream] = None
        self.graph_stream: Optional[torch.cuda.Stream] = None
        self.decode_graph: Optional[torch.cuda.CUDAGraph] = None
        self.graph_includes_prefill: bool = False
        self._decode_token_hidden: Optional[torch.Tensor] = None
        self._decode_combined: Optional[torch.Tensor] = None
        self._logits_buffer: Optional[torch.Tensor] = None
        self._lm_head_weight_t: Optional[torch.Tensor] = None
        self._decode_next_token_values: Optional[torch.Tensor] = None
        self._decode_next_token: Optional[torch.Tensor] = None
        self._candidate_token_ids: Optional[torch.Tensor] = None
        self._candidate_lm_weight: Optional[torch.Tensor] = None
        self._candidate_lm_weight_t: Optional[torch.Tensor] = None
        self._candidate_scores: Optional[torch.Tensor] = None
        self._candidate_positions: Optional[torch.Tensor] = None
        self._forced_candidate_tokens: Optional[torch.Tensor] = None
        self._custom_metrics: Dict[str, float] = {}
        self._iteration_ttft_times = [0.0]
        self._iteration_tpot_times = [0.0] * self.cfg.decode_tokens
        self._decode_step_range = range(self.cfg.decode_tokens)
        self._iteration_metric_payload: Dict[str, list[float]] = {
            "ttft_times_ms": self._iteration_ttft_times,
            "tpot_times_ms": self._iteration_tpot_times,
        }
        self._timing_event_tuple: Optional[
            tuple[torch.cuda.Event, torch.cuda.Event, torch.cuda.Event, torch.cuda.Event]
        ] = None
        self._pending_iteration_events: Optional[
            tuple[torch.cuda.Event, torch.cuda.Event, torch.cuda.Event, torch.cuda.Event]
        ] = None
        self._fp8_enabled: bool = False
        self._fp4_enabled: bool = False
        self._graph_error: Optional[str] = None
        self._compile_error: Optional[str] = None
        self._compile_fullgraph: Optional[bool] = None
        self._compile_te_partitioned: bool = False
        self._tf32_enabled: bool = False
        self.sdpa_ctx_factory = (
            prefer_sdpa_backends if prefer_sdpa_backends is not None else nullcontext
        )
        self.fp8_recipe = None
        self.output: Optional[torch.Tensor] = None
        self.parameter_count: int = 0
        self.host_prompts: list[torch.Tensor] = []
        self.gpu_prompts: list[torch.Tensor] = []
        self.gpu_prompt_last_tokens: list[torch.Tensor] = []
        self.gpu_prompt: Optional[torch.Tensor] = None
        self.host_payloads: list[torch.Tensor] = []
        self.gpu_payloads: list[torch.Tensor] = []
        self.host_payload: Optional[torch.Tensor] = None
        self.gpu_payload: Optional[torch.Tensor] = None
        self.gpu_prompt_last_token: Optional[torch.Tensor] = None
        self.state_buffer: Optional[torch.Tensor] = None
        self._last_prefill_state: Optional[torch.Tensor] = None
        self._resident_prefill_states: list[torch.Tensor] = []
        self._resident_prefill_state: Optional[torch.Tensor] = None
        self._verification_output_buffer: Optional[torch.Tensor] = None
        self._copy_done_events: list[torch.cuda.Event] = []
        self._timing_events: dict[str, torch.cuda.Event] = {}
        self._nvtx = None
        self._nvtx_labels: dict[str, str] = {}
        self._payload_bytes = 0
        self._output_tolerance_override: Optional[tuple[float, float]] = None
        self.input_jitter_bounds = {
            "prompt": (0, int(self.cfg.vocab_size)),
            "decode_seed_token": (0, int(self.cfg.vocab_size)),
        }

        if self.cfg.prefetch_batches < 1:
            raise ValueError("prefetch_batches must be >= 1")
        if self.cfg.prefetch_batches > 2:
            raise NotImplementedError("prefetch_batches > 2 is not supported")
        if self.cfg.host_payload_mb < 0:
            raise ValueError("host_payload_mb must be >= 0")
        if self.cfg.use_fp4 and self.cfg.use_fp8:
            raise ValueError("use_fp4 and use_fp8 are mutually exclusive")
        if self.cfg.candidate_vocab_size < 0:
            raise ValueError("candidate_vocab_size must be >= 0")
        if self.cfg.candidate_vocab_size > self.cfg.vocab_size:
            raise ValueError("candidate_vocab_size cannot exceed vocab_size")
        if self.cfg.candidate_logits_only and self.cfg.candidate_vocab_size <= 0:
            raise ValueError("candidate_logits_only requires candidate_vocab_size > 0")
        if self.cfg.reuse_prefill_state and not self.cfg.reuse_device_prompt:
            raise ValueError("reuse_prefill_state requires reuse_device_prompt")
        if self.cfg.reuse_prefill_state and self.cfg.graph_full_iteration:
            raise ValueError("reuse_prefill_state is incompatible with graph_full_iteration")
        if self.cfg.use_te_mlp and not TE_AVAILABLE:
            raise RuntimeError(
                "SKIPPED: use_te_mlp requested but Transformer Engine is unavailable"
            )

        if self.cfg.use_fp4:
            if not TE_AVAILABLE:
                raise RuntimeError("SKIPPED: FP4 requested but Transformer Engine is unavailable")
            if not _is_blackwell_family():
                raise RuntimeError("SKIPPED: FP4 decode requires Blackwell-class hardware")
            if getattr(te_constants, "NVFP4_BLOCK_SCALING_SIZE", None) is None:
                raise RuntimeError(
                    "SKIPPED: FP4 decode requires NVFP4 support in Transformer Engine"
                )
            try:
                from transformer_engine.common.recipe import NVFP4BlockScaling
            except Exception as exc:
                raise RuntimeError(
                    "SKIPPED: FP4 decode requires NVFP4BlockScaling support"
                ) from exc
            # TE recipes silently drop unknown keyword arguments. Wrapping this
            # recipe in DelayedScaling would run FP8 under the FP4 label.
            self.fp8_recipe = NVFP4BlockScaling()
            self._fp4_enabled = True
        elif self.cfg.use_fp8:
            if not TE_AVAILABLE:
                raise RuntimeError("SKIPPED: FP8 requested but Transformer Engine is unavailable")
            try:
                # Prefer an inference-friendly FP8 recipe for perf stability.
                # Float8CurrentScaling avoids delayed amax reductions that can introduce
                # iteration-to-iteration jitter in short microbench loops.
                from transformer_engine.common.recipe import Float8CurrentScaling
            except Exception as exc:
                raise RuntimeError(
                    "SKIPPED: FP8 decode requires Float8CurrentScaling support"
                ) from exc
            self.fp8_recipe = Float8CurrentScaling()
            self._fp8_enabled = True
        self.register_workload_metadata(
            requests_per_iteration=float(self.cfg.batch_size * self.cfg.prefetch_batches),
            tokens_per_iteration=float(
                self.cfg.prefetch_batches
                * self.cfg.batch_size
                * (self.cfg.prompt_tokens + self.cfg.decode_tokens)
            ),
        )

    def _reset_lifecycle_collections(self) -> None:
        """Restore collection state before or after a reusable benchmark lifecycle."""
        self.host_prompts = []
        self.gpu_prompts = []
        self.gpu_prompt_last_tokens = []
        self.host_payloads = []
        self.gpu_payloads = []
        self._resident_prefill_states = []
        self._copy_done_events = []
        self._timing_events = {}
        self._timing_event_tuple = None
        self._pending_iteration_events = None

    def setup(self) -> None:
        setup_seed = int(torch.initial_seed())
        import gc

        # VerifyRunner intentionally reuses one benchmark object across seeded
        # lifecycles. Rebuild every mutable collection before setup appends to
        # it, including after teardown released the previous CUDA allocations.
        self._reset_lifecycle_collections()
        self._last_prefill_state = None
        self.output = None

        # CRITICAL: Clean up CUDA state from previous benchmarks
        # This prevents "Offset increment outside graph capture" errors
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

        try:
            if _GRAPH_POOL_TRIM is not None:
                _GRAPH_POOL_TRIM()
        except Exception:
            pass

        # Reset CUDA RNG state
        try:
            device_idx = torch.cuda.current_device()
            gen = torch.cuda.default_generators[device_idx]
            gen.set_offset(0)
            gen.manual_seed(setup_seed)
        except Exception:
            pass

        try:
            torch._dynamo.reset()
        except Exception:
            pass

        try:
            torch._inductor.cudagraph_trees.reset_cudagraph_trees()
        except Exception:
            pass

        if enable_tf32 is not None:
            enable_tf32(set_global_precision=True)
        else:
            torch.set_float32_matmul_precision("high")
        # Pin TF32 backend flags explicitly for deterministic verification payloads.
        try:
            if _HAS_CUDA_MATMUL_ALLOW_TF32:
                _CUDA_MATMUL_BACKEND.allow_tf32 = True
            if _HAS_CUDNN_ALLOW_TF32:
                _CUDNN_BACKEND.allow_tf32 = True
            self._tf32_enabled = (
                bool(_CUDA_MATMUL_BACKEND.allow_tf32)
                if _HAS_CUDA_MATMUL_ALLOW_TF32
                else True
            )
        except Exception:
            self._tf32_enabled = True
        if self.cfg.use_copy_stream:
            self.copy_stream = torch.cuda.Stream()
        if self.cfg.use_compute_stream:
            self.compute_stream = torch.cuda.Stream()
        if self.cfg.prefetch_batches > 1 and self.cfg.use_cuda_graphs:
            raise RuntimeError("prefetch_batches > 1 is incompatible with CUDA graphs")
        self._init_model()
        self._init_buffers()
        if torch.cuda.is_available():
            self._copy_done_events = [torch.cuda.Event() for _ in range(self.cfg.prefetch_batches)]
            self._timing_events = {
                name: torch.cuda.Event(enable_timing=True)
                for name in ("prefill_start", "prefill_end", "decode_start", "decode_end")
            }
            self._timing_event_tuple = (
                self._timing_events["prefill_start"],
                self._timing_events["prefill_end"],
                self._timing_events["decode_start"],
                self._timing_events["decode_end"],
            )
            self._nvtx = _cuda_nvtx()
            self._nvtx_labels = {
                "prefill": standardize_nvtx_label("compute_math:prefill"),
                "decode": standardize_nvtx_label("compute_math:decode"),
                "prefill_decode_0": standardize_nvtx_label("compute_math:prefill_decode_0"),
                "prefill_decode_1": standardize_nvtx_label("compute_math:prefill_decode_1"),
            }
        self._cache_te_weight_workspaces()
        # Default to eager math helpers; hot loops hoist inference/SDPA contexts.
        self.prefill_fn = self._run_prefill_math
        self.decode_fn = self._run_decode_step_math
        if self.cfg.use_torch_compile:
            self._maybe_compile()
        if self.cfg.use_cuda_graphs:
            self._capture_decode_graph()
        self._populate_resident_prefill_states()
        self._refresh_static_custom_metrics()
        total_tokens = (
            self.cfg.prefetch_batches
            * self.cfg.batch_size
            * (self.cfg.prompt_tokens + self.cfg.decode_tokens)
        )
        self.register_workload_metadata(
            requests_per_iteration=float(self.cfg.batch_size * self.cfg.prefetch_batches),
            tokens_per_iteration=float(total_tokens),
        )

    def _refresh_static_custom_metrics(self) -> None:
        metrics = self._custom_metrics
        metrics["tokens_per_iteration"] = float(
            self.cfg.prefetch_batches
            * self.cfg.batch_size
            * (self.cfg.prompt_tokens + self.cfg.decode_tokens)
        )
        metrics["prompt_tokens"] = float(self.cfg.prompt_tokens)
        metrics["decode_tokens"] = float(self.cfg.decode_tokens)
        metrics["hidden_size"] = float(self.cfg.hidden_size)
        metrics["prefetch_batches"] = float(self.cfg.prefetch_batches)
        metrics["host_payload_mb"] = float(self.cfg.host_payload_mb)
        metrics["use_pinned_host"] = float(self.cfg.use_pinned_host)
        metrics["use_copy_stream"] = float(self.cfg.use_copy_stream)
        metrics["use_compute_stream"] = float(self.cfg.use_compute_stream)
        metrics["use_cuda_graphs"] = float(self.decode_graph is not None)
        metrics["graph_full_iteration"] = float(self.graph_includes_prefill)
        metrics["use_torch_compile"] = float(
            self.cfg.use_torch_compile and not self._compile_error
        )
        metrics["torch_compile_fullgraph"] = float(
            self.cfg.use_torch_compile and self._compile_fullgraph is True
        )
        metrics["torch_compile_transformer_engine_partitioned"] = float(
            self.cfg.use_torch_compile and self._compile_te_partitioned
        )
        metrics["transformer_engine_modules"] = float(
            _uses_transformer_engine_modules(self.cfg)
        )
        metrics["reuse_device_prompt"] = float(self.cfg.reuse_device_prompt)
        metrics["reuse_prefill_state"] = float(self.cfg.reuse_prefill_state)
        metrics["prefill_computes_per_iteration"] = (
            0.0 if self.cfg.reuse_prefill_state else float(self.cfg.prefetch_batches)
        )
        prompt_copy_count = (
            0.0 if self.cfg.reuse_device_prompt else float(self.cfg.prefetch_batches)
        )
        metrics["prompt_copies_per_iteration"] = prompt_copy_count
        metrics["payload_copies_per_iteration"] = (
            prompt_copy_count if self.cfg.host_payload_mb else 0.0
        )
        metrics["candidate_vocab_size"] = float(self.cfg.candidate_vocab_size)
        metrics["candidate_logits_only"] = float(self.cfg.candidate_logits_only)
        metrics["effective_logits_vocab_size"] = float(
            self.cfg.candidate_vocab_size
            if self.cfg.candidate_logits_only and self.cfg.candidate_vocab_size
            else self.cfg.vocab_size
        )
        metrics["use_fp8"] = float(self._fp8_enabled)
        metrics["fp8_fallback"] = float(1.0 if (self.cfg.use_fp8 and not self._fp8_enabled) else 0.0)
        metrics["use_fp4"] = float(self._fp4_enabled)
        metrics["use_te_mlp"] = float(self.cfg.use_te_mlp)
        if self._compile_error:
            metrics["compile_error"] = 1.0
        else:
            metrics.pop("compile_error", None)
        if self._graph_error:
            metrics["graph_capture_failed"] = 1.0
        else:
            metrics.pop("graph_capture_failed", None)

    # Model + buffer init
    def _init_model(self) -> None:
        hs = self.cfg.hidden_size
        vs = self.cfg.vocab_size
        # Create embedding on CPU first to avoid CUDA RNG graph capture issues
        # then move to device. This ensures parameter init uses CPU RNG.
        self.embedding = nn.Embedding(vs, hs, dtype=self.dtype).to(self.device)

        use_te_modules = bool(TE_AVAILABLE and _uses_transformer_engine_modules(self.cfg))
        te_init_context = nullcontext()
        if use_te_modules and (self._fp8_enabled or self._fp4_enabled):
            if quantized_model_init is None or self.fp8_recipe is None:
                raise RuntimeError("FP8/FP4 requires Transformer Engine quantized_model_init")
            te_init_context = quantized_model_init(enabled=True, recipe=self.fp8_recipe)

        def _linear(
            in_features: int,
            out_features: int,
            *,
            bias: bool = True,
            bias_zero_offset: float = 0.0,
            weight_zero_offset: float = 0.0,
        ) -> nn.Module:
            """Create a Linear layer with deterministic CPU initialization.

            For Transformer Engine FP8/FP4 variants we still initialize weights on CPU
            (torch.nn.Linear) and then copy them into the TE module. This keeps
            baseline/optimized weights identical and ensures output verification is
            meaningful (differences reflect precision, not random init drift).
            """
            # Always create a CPU reference for deterministic initialization
            ref = nn.Linear(in_features, out_features, bias=bias, dtype=self.dtype)
            if bias_zero_offset != 0.0 or weight_zero_offset != 0.0:
                with torch.inference_mode():
                    if bias_zero_offset != 0.0 and ref.bias is not None and ref.bias.numel() > 0:
                        ref.bias[0].add_(bias_zero_offset)
                    if (
                        weight_zero_offset != 0.0
                        and ref.weight.shape[0] > 0
                        and ref.weight.shape[1] > 0
                    ):
                        ref.weight[0, 0].add_(weight_zero_offset)
            if not use_te_modules:
                return ref.to(self.device)

            # TE Linear must be created on device, then copy weights and bias from ref.
            te_linear = TELinear(
                in_features,
                out_features,
                bias=bias,
                params_dtype=self.dtype,
                device=self.device,
            )
            with torch.inference_mode():
                te_linear.weight.copy_(ref.weight.to(self.device))
                if bias and te_linear.bias is not None and ref.bias is not None:
                    te_linear.bias.copy_(ref.bias.to(self.device))
            return te_linear

        def _te_mlp(
            hidden_dim: int,
            ffn_dim: int,
            *,
            fc2_bias_zero_offset: float = 0.0,
        ) -> nn.Module:
            if TELayerNormMLP is None:
                raise RuntimeError("Transformer Engine LayerNormMLP unavailable")
            ref_ln = nn.LayerNorm(hidden_dim, dtype=self.dtype)
            ref_fc1 = nn.Linear(hidden_dim, ffn_dim, bias=True, dtype=self.dtype)
            ref_fc2 = nn.Linear(ffn_dim, hidden_dim, bias=True, dtype=self.dtype)
            if fc2_bias_zero_offset != 0.0 and ref_fc2.bias is not None and ref_fc2.bias.numel() > 0:
                with torch.inference_mode():
                    ref_fc2.bias[0].add_(fc2_bias_zero_offset)
            te_mlp = TELayerNormMLP(
                hidden_dim,
                ffn_dim,
                params_dtype=self.dtype,
                device=self.device,
            )
            with torch.inference_mode():
                te_mlp.layer_norm_weight.copy_(ref_ln.weight.to(self.device))
                te_mlp.layer_norm_bias.copy_(ref_ln.bias.to(self.device))
                te_mlp.fc1_weight.copy_(ref_fc1.weight.to(self.device))
                te_mlp.fc1_bias.copy_(ref_fc1.bias.to(self.device))
                te_mlp.fc2_weight.copy_(ref_fc2.weight.to(self.device))
                te_mlp.fc2_bias.copy_(ref_fc2.bias.to(self.device))
            return te_mlp

        # Condition autoregressive decode logits with a deterministic margin on
        # feature 0 so 1-ULP BF16 rounding differences between eager and
        # torch.compile kernels cannot flip near-tied random argmax tokens.
        apply_decode_margin = bool(self.cfg.decode_tokens > 0 and vs > 1)
        decode_bias_offset = 2.0 if apply_decode_margin else 0.0
        lm_head_weight_offset = 1.5 if apply_decode_margin else 0.0

        with te_init_context:
            if use_te_modules and self.cfg.use_te_mlp:
                self.prefill_mlp = _te_mlp(hs, hs * 2)
                self.decode_mlp = _te_mlp(hs, hs, fc2_bias_zero_offset=decode_bias_offset)
            else:
                self.prefill_mlp = nn.Sequential(
                    nn.LayerNorm(hs, dtype=self.dtype).to(self.device),
                    _linear(hs, hs * 2),
                    nn.GELU(),
                    _linear(hs * 2, hs),
                )
                self.decode_mlp = nn.Sequential(
                    nn.LayerNorm(hs, dtype=self.dtype).to(self.device),
                    _linear(hs, hs),
                    nn.GELU(),
                    _linear(hs, hs, bias_zero_offset=decode_bias_offset),
                )
            self.lm_head = _linear(
                hs,
                vs,
                bias=False,
                weight_zero_offset=lm_head_weight_offset,
            )
        if self.cfg.use_fp8 and TE_AVAILABLE and not self._fp4_enabled:
            self._fp8_enabled = True
        # Parameter count used for verification metadata
        modules = (self.embedding, self.prefill_mlp, self.decode_mlp, self.lm_head)
        self.parameter_count = sum(p.numel() for m in modules for p in m.parameters())

    def _cache_te_weight_workspaces(self) -> None:
        """Pre-quantize TE weights by running a warmup forward pass.

        The correct way to initialize FP8 workspaces is via forward passes under
        fp8_autocast, not by calling get_weight_workspace() manually.
        """
        if (
            not TE_AVAILABLE
            or not (self._fp8_enabled or self._fp4_enabled)
            or os.getenv("DECODE_SKIP_TE_CACHE") == "1"
        ):
            return

        # Warmup FP8 caches by running forward passes - this is the proper API
        # Use CPU randn + to(device) to avoid CUDA RNG graph capture issues
        bsz = self.cfg.batch_size
        hs = self.cfg.hidden_size
        dummy_hidden = torch.randn(bsz, hs, dtype=self.dtype).to(self.device)
        dummy_seq = torch.randn(bsz, self.cfg.prompt_tokens, hs, dtype=self.dtype).to(self.device)

        passes = 4 if self._fp4_enabled else 2
        with torch.inference_mode(), te.fp8_autocast(enabled=True, fp8_recipe=self.fp8_recipe):
            for _ in range(passes):
                # Warmup prefill MLP
                _ = self.prefill_mlp(dummy_seq)
                # Warmup decode MLP
                _ = self.decode_mlp(dummy_hidden)
                # Warmup lm_head
                _ = self.lm_head(dummy_hidden)

        torch.cuda.synchronize()

    def _init_buffers(self) -> None:
        bsz, prompt = self.cfg.batch_size, self.cfg.prompt_tokens
        self.host_prompts = []
        self.gpu_prompts = []
        self.gpu_prompt_last_tokens = []
        self.host_payloads = []
        self.gpu_payloads = []
        self.host_payload = None
        self.gpu_payload = None
        for _ in range(self.cfg.prefetch_batches):
            host_prompt = torch.randint(
                0, self.cfg.vocab_size, (bsz, prompt), dtype=torch.long, device="cpu"
            )
            if self.cfg.use_pinned_host:
                host_prompt = host_prompt.pin_memory()
            gpu_prompt = torch.empty_like(host_prompt, device=self.device)
            self.host_prompts.append(host_prompt)
            self.gpu_prompts.append(gpu_prompt)
            self.gpu_prompt_last_tokens.append(gpu_prompt.select(1, prompt - 1))
        self.host_prompt = self.host_prompts[0]
        self.gpu_prompt = self.gpu_prompts[0]
        self.gpu_prompt_last_token = self.gpu_prompt_last_tokens[0]
        if self.cfg.host_payload_mb:
            self._payload_bytes = int(self.cfg.host_payload_mb * 1024 * 1024)
            for _ in range(self.cfg.prefetch_batches):
                host_payload = torch.empty((self._payload_bytes,), dtype=torch.uint8, device="cpu")
                if self.cfg.use_pinned_host:
                    host_payload = host_payload.pin_memory()
                self.host_payloads.append(host_payload)
                self.gpu_payloads.append(torch.empty_like(host_payload, device=self.device))
            self.host_payload = self.host_payloads[0]
            self.gpu_payload = self.gpu_payloads[0]
        self.state_buffer = torch.empty(
            (bsz, self.cfg.hidden_size), device=self.device, dtype=self.dtype
        )
        self._decode_token_hidden = torch.empty_like(self.state_buffer)
        self._decode_combined = torch.empty_like(self.state_buffer)
        self.current_tokens = torch.empty((bsz,), device=self.device, dtype=torch.long)
        self._decode_next_token_values = torch.empty((bsz,), device=self.device, dtype=self.dtype)
        self._decode_next_token = torch.empty((bsz,), device=self.device, dtype=torch.long)
        self._verification_output_buffer = torch.empty(
            (2, bsz, self.cfg.hidden_size),
            device=self.device,
            dtype=torch.float32,
        )
        if self.cfg.candidate_vocab_size:
            candidate_count = int(self.cfg.candidate_vocab_size)
            self._candidate_token_ids = torch.arange(
                candidate_count,
                device=self.device,
                dtype=torch.long,
            )
            self._candidate_scores = torch.empty(
                (bsz, candidate_count),
                device=self.device,
                dtype=self.dtype,
            )
            self._candidate_positions = torch.empty(
                (bsz,),
                device=self.device,
                dtype=torch.long,
            )
            if self.cfg.candidate_logits_only and candidate_count == 1:
                self._forced_candidate_tokens = torch.zeros(
                    (bsz,),
                    device=self.device,
                    dtype=torch.long,
                )
            elif self.cfg.candidate_logits_only:
                self._candidate_lm_weight = (
                    self.lm_head.weight.index_select(0, self._candidate_token_ids).contiguous()
                )
                self._candidate_lm_weight_t = self._candidate_lm_weight.t()
        needs_full_vocab_logits = (
            self._candidate_token_ids is None or not self.cfg.candidate_logits_only
        )
        if (
            needs_full_vocab_logits
            and isinstance(self.lm_head, nn.Linear)
            and self.lm_head.bias is None
        ):
            self._lm_head_weight_t = self.lm_head.weight.t()
            self._logits_buffer = torch.empty(
                (bsz, self.cfg.vocab_size),
                device=self.device,
                dtype=self.dtype,
            )
        if self.cfg.reuse_device_prompt:
            self._populate_device_resident_inputs()

    def _populate_device_resident_inputs(self) -> None:
        """Seed static prompt/payload buffers once for prefix-cache-style serving."""
        for idx, gpu_prompt in enumerate(self.gpu_prompts):
            gpu_prompt.copy_(self.host_prompts[idx], non_blocking=False)
        for idx, gpu_payload in enumerate(self.gpu_payloads):
            gpu_payload.copy_(self.host_payloads[idx], non_blocking=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def _populate_resident_prefill_states(self) -> None:
        """Cache deterministic prefill outputs once for static-prefix serving."""
        self._resident_prefill_states = []
        self._resident_prefill_state = None
        if not self.cfg.reuse_prefill_state:
            return
        if self.state_buffer is None or not self.gpu_prompts:
            raise RuntimeError("Device buffers must be initialized before prefill caching")

        with self._get_fp8_context(), torch.inference_mode(), self.sdpa_ctx_factory():
            for gpu_prompt in self.gpu_prompts:
                cached_state = torch.empty_like(self.state_buffer)
                cached_state.copy_(self.prefill_fn(gpu_prompt))
                self._resident_prefill_states.append(cached_state)
        self._resident_prefill_state = self._resident_prefill_states[0]
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    # Compiled / graphed helpers
    def _maybe_compile(self) -> None:
        # NO FALLBACK - torch.compile must work
        # Keep the prefill result in ordinary Inductor-owned storage. The
        # reduce-overhead CUDA Graph tree reuses its output storage during the
        # later compiled decode calls, before post-timing verification can copy
        # the complete prefill state. Decode still uses reduce-overhead when an
        # explicit outer CUDA Graph is not active.
        prefill_compile_mode = "default"
        decode_compile_mode = "default" if self.cfg.use_cuda_graphs else "reduce-overhead"
        # Transformer Engine 2.9 marks module forwards with torch.compiler.disable.
        # Permit Dynamo to partition at those explicit TE boundaries while keeping
        # native PyTorch configurations strict and fully captured.
        self._compile_te_partitioned = _uses_transformer_engine_modules(self.cfg)
        self._compile_fullgraph = not self._compile_te_partitioned
        self.prefill_fn = torch.compile(
            self._run_prefill_math,
            mode=prefill_compile_mode,
            fullgraph=self._compile_fullgraph,
        )
        self.decode_fn = torch.compile(
            self._run_decode_step_math,
            mode=decode_compile_mode,
            fullgraph=self._compile_fullgraph,
        )
        self._compile_error = None

    def _capture_decode_graph(self) -> None:
        self.graph_stream = torch.cuda.Stream()
        # Ensure prompt buffer is initialized with valid tokens before capture
        self.gpu_prompt.copy_(self.host_prompt, non_blocking=False)

        def _prime_decode_state() -> None:
            prefill_state = self.prefill_fn(self.gpu_prompt)
            self._last_prefill_state = prefill_state
            self.state_buffer.copy_(prefill_state)
            self.current_tokens.copy_(self.gpu_prompt_last_token)

        # NO FALLBACK - CUDA graph capture must succeed
        # Warm up to populate kernels/caches prior to capture.
        with self._get_fp8_context(), torch.inference_mode(), self.sdpa_ctx_factory():
            with torch.cuda.stream(self.graph_stream):
                if not self.cfg.graph_full_iteration:
                    _prime_decode_state()
                for _ in range(2):
                    if self.cfg.graph_full_iteration:
                        _prime_decode_state()
                    self._run_decode_loop()
            torch.cuda.synchronize()
            self.decode_graph = torch.cuda.CUDAGraph()
            if not self.cfg.graph_full_iteration:
                with torch.cuda.stream(self.graph_stream):
                    _prime_decode_state()
            torch.cuda.synchronize()
            with torch.cuda.graph(self.decode_graph, stream=self.graph_stream):
                if self.cfg.graph_full_iteration:
                    _prime_decode_state()
                self._run_decode_loop()
            torch.cuda.synchronize()
        self.graph_includes_prefill = bool(self.cfg.graph_full_iteration)
        self._graph_error = None

    def _run_decode_loop(self) -> None:
        tokens = self.current_tokens
        for _ in self._decode_step_range:
            next_state, next_token = self.decode_fn(tokens, self.state_buffer)
            self.state_buffer.copy_(next_state)
            tokens = next_token

    # Core math - fp8_autocast, inference_mode, and SDPA contexts are hoisted by
    # benchmark loops to avoid per-token context-manager churn.
    def _run_prefill_math(self, tokens: torch.Tensor) -> torch.Tensor:
        """Prefill phase - fp8_autocast managed externally."""
        embeds = self.embedding(tokens)
        hidden = self.prefill_mlp(embeds)
        return hidden[:, -1, :]

    def _prefill(self, tokens: torch.Tensor) -> torch.Tensor:
        """Public prefill wrapper for direct calls outside the benchmark loop."""
        with self._get_fp8_context(), torch.inference_mode(), self.sdpa_ctx_factory():
            return self._run_prefill_math(tokens)

    def _decode_step(
        self, tokens: torch.Tensor, state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Public decode wrapper for direct calls outside the benchmark loop."""
        if (
            self._decode_combined is None
            or self._decode_token_hidden is None
            or self._decode_next_token_values is None
            or self._decode_next_token is None
        ):
            raise RuntimeError("Decode buffers must be initialized before _decode_step()")
        with self._get_fp8_context(), torch.inference_mode(), self.sdpa_ctx_factory():
            return self._run_decode_step_math(tokens, state)

    def _run_decode_step_math(
        self, tokens: torch.Tensor, state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single decode step - contexts and fp8_autocast managed externally."""
        token_hidden = torch.index_select(
            self.embedding.weight,
            0,
            tokens,
            out=self._decode_token_hidden,
        )
        torch.add(token_hidden, state, out=self._decode_combined)
        hidden = self.decode_mlp(self._decode_combined)
        if self._candidate_token_ids is not None:
            if self._candidate_scores is None or self._candidate_positions is None:
                raise RuntimeError("Candidate decode buffers must be initialized")
            if self._forced_candidate_tokens is not None:
                return hidden, self._forced_candidate_tokens
            if self.cfg.candidate_logits_only:
                if self._candidate_lm_weight_t is None:
                    raise RuntimeError("Candidate lm_head weight cache must be initialized")
                torch.mm(hidden, self._candidate_lm_weight_t, out=self._candidate_scores)
            else:
                if self._logits_buffer is not None and self._lm_head_weight_t is not None:
                    torch.mm(hidden, self._lm_head_weight_t, out=self._logits_buffer)
                    logits = self._logits_buffer
                else:
                    logits = self.lm_head(hidden)
                torch.index_select(
                    logits,
                    1,
                    self._candidate_token_ids,
                    out=self._candidate_scores,
                )
            torch.max(
                self._candidate_scores,
                dim=-1,
                out=(self._decode_next_token_values, self._candidate_positions),
            )
            torch.index_select(
                self._candidate_token_ids,
                0,
                self._candidate_positions,
                out=self._decode_next_token,
            )
            return hidden, self._decode_next_token
        if self._logits_buffer is not None and self._lm_head_weight_t is not None:
            torch.mm(hidden, self._lm_head_weight_t, out=self._logits_buffer)
            logits = self._logits_buffer
        else:
            logits = self.lm_head(hidden)
        torch.max(logits, dim=-1, out=(self._decode_next_token_values, self._decode_next_token))
        return hidden, self._decode_next_token

    def _get_fp8_context(self):
        """Return fp8_autocast context if FP8 is enabled, else nullcontext."""
        if (
            (self._fp8_enabled or self._fp4_enabled)
            and te is not None
            and self.fp8_recipe is not None
        ):
            return te.fp8_autocast(enabled=True, fp8_recipe=self.fp8_recipe)
        return nullcontext()

    # Execution helpers
    def _copy_prompts_to_device(
        self,
        *,
        wait_stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        non_blocking = bool(self.cfg.use_pinned_host)
        current_stream = torch.cuda.current_stream()
        active_stream = self.copy_stream or wait_stream or current_stream
        if self.cfg.reuse_device_prompt:
            if wait_stream is not None and active_stream is not wait_stream:
                wait_stream.wait_stream(active_stream)
            elif wait_stream is None and active_stream is not current_stream:
                current_stream.wait_stream(active_stream)
            return
        with torch.cuda.stream(active_stream):
            self.gpu_prompt.copy_(self.host_prompt, non_blocking=non_blocking)
            if self.host_payload is not None and self.gpu_payload is not None:
                self.gpu_payload.copy_(self.host_payload, non_blocking=non_blocking)
        if wait_stream is not None and active_stream is not wait_stream:
            wait_stream.wait_stream(active_stream)
        elif wait_stream is None and active_stream is not current_stream:
            current_stream.wait_stream(active_stream)

    def _copy_prompt_to_device_idx(
        self,
        idx: int,
        *,
        stream: Optional[torch.cuda.Stream],
        record_event: bool,
    ) -> Optional[torch.cuda.Event]:
        if idx < 0 or idx >= len(self.host_prompts):
            raise ValueError(f"prompt index {idx} out of range")
        non_blocking = bool(self.cfg.use_pinned_host)
        active_stream = stream or torch.cuda.current_stream()
        if self.cfg.reuse_device_prompt:
            if record_event:
                if idx >= len(self._copy_done_events):
                    raise RuntimeError("copy events not initialized")
                event = self._copy_done_events[idx]
                event.record(active_stream)
                return event
            return None
        with torch.cuda.stream(active_stream):
            self.gpu_prompts[idx].copy_(self.host_prompts[idx], non_blocking=non_blocking)
            if self.host_payloads and self.gpu_payloads:
                self.gpu_payloads[idx].copy_(self.host_payloads[idx], non_blocking=non_blocking)
            if record_event:
                if idx >= len(self._copy_done_events):
                    raise RuntimeError("copy events not initialized")
                event = self._copy_done_events[idx]
                event.record(active_stream)
                return event
        return None

    def _timing_event(self, name: str) -> torch.cuda.Event:
        try:
            return self._timing_events[name]
        except KeyError as exc:
            raise RuntimeError("Decode timing events were not initialized") from exc

    def _run_prefill_decode(
        self,
        prompt: torch.Tensor,
        prompt_last_token: torch.Tensor,
        stream: torch.cuda.Stream,
        cached_prefill_state: Optional[torch.Tensor] = None,
    ) -> None:
        with torch.cuda.stream(stream):
            prefill_state = cached_prefill_state
            if prefill_state is None:
                prefill_state = self.prefill_fn(prompt)
            self._last_prefill_state = prefill_state
            self.state_buffer.copy_(prefill_state)
            self.current_tokens.copy_(prompt_last_token)
            self._run_decode_loop()

    def _benchmark_prefetch_batches(self) -> None:
        if self.cfg.prefetch_batches != 2:
            raise RuntimeError("prefetch_batches must be 2 for pipelined decode")
        if self.decode_graph is not None:
            raise RuntimeError("prefetch_batches > 1 cannot run with CUDA graphs")

        # Timers via CUDA events
        if self._timing_event_tuple is None:
            raise RuntimeError("Decode timing events were not initialized")
        iter_start, batch0_end, _, iter_end = self._timing_event_tuple

        # Streams for copy/compute
        current_stream = torch.cuda.current_stream()
        prefill_stream = self.compute_stream or current_stream
        copy_stream = self.copy_stream or prefill_stream
        timing_stream = prefill_stream
        can_overlap_second_copy = bool(
            self.cfg.use_pinned_host and copy_stream is not prefill_stream
        )

        nvtx = self._nvtx

        iter_start.record(timing_stream)
        event0 = self._copy_prompt_to_device_idx(0, stream=copy_stream, record_event=True)
        event1 = (
            self._copy_prompt_to_device_idx(1, stream=copy_stream, record_event=True)
            if can_overlap_second_copy
            else None
        )
        if event0 is not None:
            prefill_stream.wait_event(event0)

        with self._get_fp8_context(), torch.inference_mode(), self.sdpa_ctx_factory():
            if nvtx:
                nvtx.range_push(self._nvtx_labels["prefill_decode_0"])
            self._run_prefill_decode(
                self.gpu_prompts[0],
                self.gpu_prompt_last_tokens[0],
                prefill_stream,
                self._resident_prefill_states[0] if self.cfg.reuse_prefill_state else None,
            )
            if nvtx:
                nvtx.range_pop()
            batch0_end.record(timing_stream)

            if event1 is None:
                event1 = self._copy_prompt_to_device_idx(1, stream=copy_stream, record_event=True)
            if event1 is not None:
                prefill_stream.wait_event(event1)

            if nvtx:
                nvtx.range_push(self._nvtx_labels["prefill_decode_1"])
            self._run_prefill_decode(
                self.gpu_prompts[1],
                self.gpu_prompt_last_tokens[1],
                prefill_stream,
                self._resident_prefill_states[1] if self.cfg.reuse_prefill_state else None,
            )
            if nvtx:
                nvtx.range_pop()
            iter_end.record(timing_stream)

        if self.compute_stream is not None:
            current_stream.wait_stream(self.compute_stream)

        self.gpu_prompt = self.gpu_prompts[1]
        self.gpu_prompt_last_token = self.gpu_prompt_last_tokens[1]
        self.host_prompt = self.host_prompts[1]
        if self.gpu_payloads:
            self.gpu_payload = self.gpu_payloads[1]
            self.host_payload = self.host_payloads[1]

        self._pending_iteration_events = (iter_start, batch0_end, batch0_end, iter_end)

    def benchmark_fn(self) -> None:
        if self.cfg.prefetch_batches > 1:
            self._benchmark_prefetch_batches()
            return
        # Timers via CUDA events
        if self._timing_event_tuple is None:
            raise RuntimeError("Decode timing events were not initialized")
        prefill_start, prefill_end, decode_start, decode_end = self._timing_event_tuple

        # Choose streams for work/timing
        current_stream = torch.cuda.current_stream()
        prefill_stream = self.compute_stream or current_stream
        decode_stream = self.graph_stream if self.decode_graph is not None else prefill_stream
        timing_stream = decode_stream

        nvtx = self._nvtx

        prefill_start.record(prefill_stream)
        if not self.cfg.reuse_device_prompt:
            copy_wait_stream = (
                decode_stream
                if self.decode_graph is not None and self.graph_includes_prefill
                else prefill_stream
            )
            self._copy_prompts_to_device(wait_stream=copy_wait_stream)
        if nvtx:
            nvtx.range_push(self._nvtx_labels["prefill"])

        # Single context stack for entire forward pass to avoid workspace churn.
        with self._get_fp8_context(), torch.inference_mode(), self.sdpa_ctx_factory():
            # Prefill unless the captured graph already contains the full iteration.
            if self.decode_graph is None or not self.graph_includes_prefill:
                prefill_state = self._resident_prefill_state
                if prefill_state is None:
                    prefill_state = self.prefill_fn(self.gpu_prompt)
                self._last_prefill_state = prefill_state
                self.state_buffer.copy_(prefill_state)
                self.current_tokens.copy_(self.gpu_prompt_last_token)
            prefill_end.record(prefill_stream)

            # Ensure decode stream waits for prefill when streams differ
            if decode_stream is not prefill_stream:
                decode_stream.wait_event(prefill_end)

            if nvtx:
                nvtx.range_pop()  # prefill
                nvtx.range_push(self._nvtx_labels["decode"])

            # Decode
            decode_start.record(timing_stream)
            if self.decode_graph is not None:
                # Replay once; graph already captures the decode loop
                if self.graph_stream is not None:
                    with torch.cuda.stream(self.graph_stream):
                        self.decode_graph.replay()
                    current_stream.wait_stream(self.graph_stream)
                else:
                    self.decode_graph.replay()
            else:
                with torch.cuda.stream(decode_stream):
                    self._run_decode_loop()
                if self.compute_stream is not None:
                    current_stream.wait_stream(self.compute_stream)
            decode_end.record(timing_stream)

        if nvtx:
            nvtx.range_pop()
        self._pending_iteration_events = (prefill_start, prefill_end, decode_start, decode_end)

    def finalize_iteration_metrics(self) -> Optional[Dict[str, list[float]]]:
        if not self._pending_iteration_events:
            return None

        prefill_start, prefill_end, decode_start, decode_end = self._pending_iteration_events
        self._pending_iteration_events = None

        ttft_ms = prefill_start.elapsed_time(prefill_end) if prefill_end.query() else 0.0
        decode_ms = decode_start.elapsed_time(decode_end) if decode_end.query() else 0.0
        total_ms = (
            prefill_start.elapsed_time(decode_end) if decode_end.query() else ttft_ms + decode_ms
        )

        eps_ms = 1e-6
        ttft_ms = max(ttft_ms, eps_ms)
        decode_ms = max(decode_ms, eps_ms)
        total_ms = max(total_ms, ttft_ms + decode_ms)

        tpot_ms = decode_ms / max(self.cfg.decode_tokens, 1)
        tokens_per_iter = float(
            self.cfg.prefetch_batches
            * self.cfg.batch_size
            * (self.cfg.prompt_tokens + self.cfg.decode_tokens)
        )
        tokens_per_s = tokens_per_iter / max(total_ms / 1000.0, 1e-6)

        metrics = self._custom_metrics
        metrics["tokens_per_iteration"] = tokens_per_iter
        metrics["ttft_ms"] = float(ttft_ms)
        metrics["decode_time_ms"] = float(decode_ms)
        metrics["tpot_mean_ms"] = float(tpot_ms)
        metrics["tokens_per_s"] = float(tokens_per_s)
        metrics["total_time_ms"] = float(total_ms)

        self._iteration_ttft_times[0] = ttft_ms
        tpot_times = self._iteration_tpot_times
        for idx in range(len(tpot_times)):
            tpot_times[idx] = tpot_ms
        return self._iteration_metric_payload

    def _finalize_output(self) -> None:
        """Copy complete prefill and final decode states after timed execution."""
        if self._last_prefill_state is None or self.state_buffer is None:
            raise RuntimeError("Prefill and decode states are not initialized")
        if self._verification_output_buffer is None:
            self._verification_output_buffer = torch.empty(
                (2, *self.state_buffer.shape),
                device=self.state_buffer.device,
                dtype=torch.float32,
            )
        self._verification_output_buffer[0].copy_(self._last_prefill_state)
        self._verification_output_buffer[1].copy_(self.state_buffer)
        self.output = self._verification_output_buffer

    def capture_verification_payload(self) -> None:
        if self.gpu_prompt is None or self.state_buffer is None:
            raise RuntimeError(
                "setup() and benchmark_fn() must be called before capture_verification_payload()"
            )
        self._finalize_output()
        # A pinned host input may still back an asynchronous H2D transfer when
        # live jitter returns from benchmark_fn(). Complete the measured work
        # and the post-timing output copy before the verifier restores that
        # host input. This synchronization is outside the timed benchmark path.
        self._synchronize()
        if self.output is None:
            raise RuntimeError(
                "benchmark_fn() must populate output before capture_verification_payload()"
            )
        inputs = self._verification_inputs()
        fp4_enabled = bool(getattr(self, "_fp4_enabled", False))
        fp8_enabled = bool(getattr(self, "_fp8_enabled", False))
        override_tol = getattr(self, "_output_tolerance_override", None)
        if override_tol is not None:
            output_tol = override_tol
        elif fp4_enabled:
            output_tol = (0.20, 0.22)
        elif fp8_enabled:
            output_tol = (0.15, 0.08)
        else:
            output_tol = (2e-2, 2e-2)
        self._set_verification_payload(
            inputs=inputs,
            output=self.output,
            batch_size=int(self.cfg.batch_size * self.cfg.prefetch_batches),
            parameter_count=int(self.parameter_count),
            precision_flags={
                "fp16": self.dtype == torch.float16,
                "bf16": self.dtype == torch.bfloat16,
                "fp8": fp8_enabled,
                "fp4": fp4_enabled,
                "tf32": bool(self._tf32_enabled),
            },
            output_tolerance=output_tol,
        )

    def _verification_inputs(self) -> Dict[str, torch.Tensor]:
        """Return the live tensors consumed by one measured iteration."""
        prompt_index = self.cfg.prefetch_batches - 1
        prompt_source = (
            self.gpu_prompts[prompt_index]
            if self.cfg.reuse_device_prompt
            else self.host_prompts[prompt_index]
        )
        inputs = {
            # Every path consumes this prompt. Prefix-state reuse skips prompt
            # prefill but still reads its last-token view to seed decode.
            "prompt": prompt_source,
            "decode_seed_token": prompt_source[:, -1:],
        }
        payload_sources = (
            self.gpu_payloads if self.cfg.reuse_device_prompt else self.host_payloads
        )
        if payload_sources:
            inputs["payload"] = payload_sources[prompt_index]
        return inputs

    def get_custom_streams(self) -> list[torch.cuda.Stream]:
        """Declare every side stream used by the timed decode path."""
        return [
            stream
            for stream in (self.copy_stream, self.compute_stream, self.graph_stream)
            if stream is not None
        ]

    def validate_result(self) -> Optional[str]:
        if torch.isnan(self.state_buffer).any():
            return "NaN detected in decode state"
        return None

    def teardown(self) -> None:
        # Release model buffers between variants to keep allocator usage low.
        # Explicitly clear CUDA graphs/streams to avoid teardown-time crashes in some
        # PyTorch/CUDA combinations (e.g., when the subprocess exits soon after replay).
        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
        self.decode_graph = None
        self.graph_stream = None
        self.copy_stream = None
        self.compute_stream = None

        for attr in (
            "embedding",
            "prefill_mlp",
            "decode_mlp",
            "lm_head",
            "host_prompt",
            "host_prompts",
            "gpu_prompt",
            "gpu_prompts",
            "gpu_prompt_last_token",
            "gpu_prompt_last_tokens",
            "_resident_prefill_state",
            "_resident_prefill_states",
            "host_payload",
            "gpu_payload",
            "host_payloads",
            "gpu_payloads",
            "state_buffer",
            "_last_prefill_state",
            "_decode_token_hidden",
            "_decode_combined",
            "_logits_buffer",
            "_lm_head_weight_t",
            "current_tokens",
            "_decode_next_token_values",
            "_decode_next_token",
            "_candidate_token_ids",
            "_candidate_lm_weight",
            "_candidate_lm_weight_t",
            "_candidate_scores",
            "_candidate_positions",
            "_forced_candidate_tokens",
            "_verification_output_buffer",
            "next_token_out",
            "_copy_done_events",
            "_timing_events",
            "_timing_event_tuple",
            "_pending_iteration_events",
        ):
            if hasattr(self, attr):
                setattr(self, attr, None)
        self._reset_lifecycle_collections()
        if torch.cuda.is_available():
            try:
                if _GRAPH_POOL_TRIM is not None:
                    _GRAPH_POOL_TRIM()
            except Exception:
                pass
            torch.cuda.empty_cache()
        self.output = None
        super().teardown()

    def get_config(self) -> BenchmarkConfig:
        # Decode variants mix CUDA graphs, torch.compile, custom streams, and TE state.
        # Running them in one long-lived interpreter is not robust: the labs minimal
        # sweep hit a teardown-time segfault after a graph variant completed timing.
        # Per-variant subprocess isolation is the correct benchmark-local fix.
        return BenchmarkConfig(
            iterations=self.cfg.iterations,
            warmup=self.cfg.warmup,
            percentiles=[50, 90, 99],
            use_subprocess=True,
        )

    def get_custom_metrics(self) -> Dict[str, float]:
        return self._custom_metrics
