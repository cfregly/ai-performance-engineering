#!/usr/bin/env python3
"""Serve the matched workload with CUDA Graph decode and prefix caching."""

from __future__ import annotations

import argparse
import gc
import importlib
import importlib.metadata
import random
import time
from collections.abc import Sequence
from typing import Any, Optional

import torch

from ch18.vllm_process_cleanup import shutdown_vllm_runtime
from core.benchmark.verification_mixin import VerificationPayloadMixin
from core.harness.benchmark_harness import BaseBenchmark, BenchmarkConfig, WorkloadMetadata
from core.harness.serving_stack import (
    ServingStackPins,
    configure_serving_stack_cache_env,
    configure_serving_stack_runtime_env,
    get_serving_stack_pins,
    is_vllm_native_extension_abi_error,
    load_vllm_native_extensions,
    preload_serving_stack_shared_libs,
)
from core.utils.logger import get_logger

logger = get_logger(__name__)
_TOKEN_PREVIEW_CAPACITY = 16


def _dist_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _assert_serving_stack_versions(serving_stack: ServingStackPins) -> None:
    if torch.__version__ != serving_stack.torch_version:
        raise RuntimeError(
            "FAIL FAST: Serving stack mismatch for torch "
            f"(expected {serving_stack.torch_version}, got {torch.__version__}). "
            f"Remediation: pin and reinstall {serving_stack.pinned_stack_str}."
        )
    vllm_version = _dist_version("vllm")
    if vllm_version != serving_stack.vllm_version:
        raise RuntimeError(
            "FAIL FAST: Serving stack mismatch for vllm "
            f"(expected {serving_stack.vllm_version}, got {vllm_version}). "
            f"Remediation: pin and reinstall {serving_stack.pinned_stack_str}."
        )
    flashinfer_version = _dist_version("flashinfer-python")
    if flashinfer_version != serving_stack.flashinfer_version:
        raise RuntimeError(
            "FAIL FAST: Serving stack mismatch for flashinfer-python "
            f"(expected {serving_stack.flashinfer_version}, got {flashinfer_version}). "
            f"Remediation: pin and reinstall {serving_stack.pinned_stack_str}."
        )


def _assert_vllm_runtime_ready(
    import_error: BaseException | None,
    serving_stack: ServingStackPins,
) -> None:
    _assert_serving_stack_versions(serving_stack)
    if import_error is not None:
        if is_vllm_native_extension_abi_error(import_error):
            raise RuntimeError(
                "FAIL FAST: vLLM ABI mismatch detected while importing vLLM. "
                f"Remediation: pin and reinstall {serving_stack.pinned_stack_str}. "
                "Then verify with: "
                '`python -c "import importlib, importlib.metadata as md, torch, vllm; '
                "importlib.import_module('vllm._C_stable_libtorch'); "
                "importlib.import_module('vllm._moe_C_stable_libtorch'); "
                "print(torch.__version__, md.version('vllm'), vllm.__version__)\"`. "
                f"Original error: {import_error}"
            )
        raise RuntimeError(
            "FAIL FAST: vLLM import failed during benchmark setup. "
            f"Remediation: pin and reinstall {serving_stack.pinned_stack_str}. "
            f"Original error: {import_error}"
        )
    try:
        load_vllm_native_extensions()
    except Exception as exc:
        if is_vllm_native_extension_abi_error(exc):
            raise RuntimeError(
                "FAIL FAST: vLLM ABI mismatch detected while loading the required "
                "stable-libTorch native extensions. "
                f"Remediation: pin and reinstall {serving_stack.pinned_stack_str}. "
                "Then verify with: "
                '`python -c "import importlib, importlib.metadata as md, torch, vllm; '
                "importlib.import_module('vllm._C_stable_libtorch'); "
                "importlib.import_module('vllm._moe_C_stable_libtorch'); "
                "print(torch.__version__, md.version('vllm'), vllm.__version__)\"`. "
                f"Original error: {exc}"
            ) from exc
        raise RuntimeError(
            "FAIL FAST: Required vLLM stable-libTorch native extensions failed to import. "
            f"Remediation: pin and reinstall {serving_stack.pinned_stack_str}. "
            f"Original error: {exc}"
        ) from exc


def _prepare_vllm_runtime() -> tuple[type[Any], type[Any], type[Any], ServingStackPins]:
    """Prepare the serving process immediately before importing vLLM."""
    serving_stack = get_serving_stack_pins()
    configure_serving_stack_runtime_env()
    configure_serving_stack_cache_env()
    preload_serving_stack_shared_libs()
    _assert_serving_stack_versions(serving_stack)

    try:
        vllm_module = importlib.import_module("vllm")
        llm_cls = vllm_module.LLM
        sampling_params_cls = vllm_module.SamplingParams
        tokens_prompt_cls = vllm_module.TokensPrompt
    except Exception as exc:
        _assert_vllm_runtime_ready(exc, serving_stack)
        raise AssertionError("unreachable") from exc

    _assert_vllm_runtime_ready(None, serving_stack)
    return llm_cls, sampling_params_cls, tokens_prompt_cls, serving_stack


def _fixed_kv_cache_memory_bytes() -> int:
    """Use a deterministic KV-cache budget to avoid unstable init profiling.

    vLLM's default startup path profiles available GPU memory and can fail when
    free memory changes mid-profile in shared/containerized environments.
    Supplying kv_cache_memory_bytes skips that fragile profiling path.
    """
    return 2 * 1024**3  # Fixed across paired runs and sized for the supported small-model target.


def _parse_target_overrides(
    argv: Sequence[str],
    *,
    default_model: str,
    default_max_model_len: int,
    max_tokens: int,
) -> tuple[str, int]:
    """Parse the model/context selectors supported by this benchmark pair."""
    parser = argparse.ArgumentParser(
        add_help=False,
        allow_abbrev=False,
        exit_on_error=False,
    )
    parser.add_argument("--model", default=default_model)
    parser.add_argument("--max-model-len", type=int, default=default_max_model_len)
    try:
        args, unknown = parser.parse_known_args(list(argv))
    except (argparse.ArgumentError, SystemExit) as exc:
        raise ValueError(
            "vLLM target overrides require --model NAME and "
            "--max-model-len INTEGER"
        ) from exc
    if unknown:
        raise ValueError(f"unsupported vLLM target override(s): {' '.join(unknown)}")
    model_name = str(args.model).strip()
    if not model_name:
        raise ValueError("--model must be a non-empty model ID or local path")
    max_model_len = int(args.max_model_len)
    if max_model_len <= max_tokens:
        raise ValueError(
            f"--max-model-len must be greater than max_tokens ({max_tokens})"
        )
    return model_name, max_model_len


class OptimizedVLLMV1Integration:
    """Optimized vLLM v1 with CUDA graphs and prefix caching."""

    def __init__(
        self,
        model_name: str = "facebook/opt-125m",
        max_model_len: int = 512,
        max_tokens: int = 128,
        batch_size: int = 8,
        use_vllm: bool = True,
        enable_chunked_prefill: bool = True,
    ):
        self.model_name, self.max_model_len = _parse_target_overrides(
            [],
            default_model=model_name,
            default_max_model_len=max_model_len,
            max_tokens=max_tokens,
        )
        self.max_tokens = max_tokens
        self.batch_size = batch_size
        if not use_vllm:
            raise RuntimeError(
                "FAIL FAST: OptimizedVLLMV1Integration requires vLLM execution "
                "(use_vllm=False is unsupported)."
            )
        self.use_vllm = True
        self.enable_chunked_prefill = enable_chunked_prefill
        self._runtime_mode = "cuda_graphs"
        self._llm_cls: type[Any] | None = None
        self._sampling_params_cls: type[Any] | None = None
        self._tokens_prompt_cls: type[Any] | None = None
        self._serving_stack: ServingStackPins | None = None
        self._token_id_preview: list[int] = []
        self._last_responses: list[Any] = []
        self._verify_live_prompts = False
        self._result_payload: dict[str, Any] = {
            "mean_latency_ms": 0.0,
            "throughput_tokens_per_sec": 0.0,
            "total_tokens": 0,
            "token_ids": self._token_id_preview,
            "runtime_mode": self._runtime_mode,
        }

    def _store_token_preview(self, token_ids: Sequence[int]) -> list[int]:
        preview_count = min(_TOKEN_PREVIEW_CAPACITY, len(token_ids))
        preview = self._token_id_preview
        if len(preview) < preview_count:
            preview.extend([0] * (preview_count - len(preview)))
        elif len(preview) > preview_count:
            del preview[preview_count:]
        for index in range(preview_count):
            preview[index] = int(token_ids[index])
        return preview

    def _new_llm(self) -> Any:
        llm_cls = self._llm_cls
        if llm_cls is None:
            raise RuntimeError("setup() must prepare the vLLM runtime before model creation")
        return llm_cls(
            model=self.model_name,
            enforce_eager=False,
            enable_prefix_caching=True,
            enable_chunked_prefill=self.enable_chunked_prefill,
            # Replay the same model operators as the eager arm during decode.
            # Mode 0 is vLLM CompilationMode.NONE.
            compilation_config={"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"},
            # Keep headroom for shared GPU environments; vLLM hard-gates init on this ratio.
            gpu_memory_utilization=0.15,
            kv_cache_memory_bytes=_fixed_kv_cache_memory_bytes(),
            dtype="bfloat16",
            tensor_parallel_size=1,
            max_model_len=self.max_model_len,
        )

    def setup(self) -> None:
        """Initialize optimized vLLM model."""
        # Capture the harness seed before model/runtime setup. Inputs deliberately restart
        # from that seed so paired implementations keep aligned stochastic data.
        setup_seed = int(torch.initial_seed())
        (
            self._llm_cls,
            self._sampling_params_cls,
            self._tokens_prompt_cls,
            self._serving_stack,
        ) = _prepare_vllm_runtime()
        random.seed(setup_seed)
        torch.manual_seed(setup_seed)
        torch.cuda.manual_seed_all(setup_seed)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        last_engine_error: RuntimeError | None = None
        for attempt in range(2):
            try:
                self.llm = self._new_llm()
                break
            except RuntimeError as err:
                err_msg = str(err)
                if "Engine core initialization failed" not in err_msg:
                    raise
                last_engine_error = err
                if attempt == 0:
                    logger.warning(
                        "Optimized CUDA-graphs vLLM init failed on first attempt. "
                        "Forcing cleanup and retrying once: %s",
                        err_msg,
                    )
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                        torch.cuda.synchronize()
                    continue
                raise RuntimeError(
                    "FAIL FAST: Optimized vLLM engine initialization failed in CUDA-graphs mode "
                    "after retry. Remediation: ensure the serving stack matches pinned versions "
                    "and rerun after clearing GPU state. "
                    f"Original error: {err_msg}"
                ) from err
        else:
            if last_engine_error is not None:
                raise RuntimeError(
                    "FAIL FAST: Optimized CUDA-graphs vLLM engine initialization "
                    "failed unexpectedly."
                ) from last_engine_error
            raise RuntimeError("FAIL FAST: Optimized CUDA-graphs vLLM engine did not initialize")

        serving_stack = self._serving_stack
        if serving_stack is None:
            raise RuntimeError("setup() did not prepare serving-stack metadata")
        logger.info(
            "Loaded model: %s (runtime_mode=%s, torch=%s, vllm=%s, flashinfer=%s)",
            self.model_name,
            self._runtime_mode,
            serving_stack.torch_version,
            serving_stack.vllm_version,
            serving_stack.flashinfer_version,
        )
        logger.info("Optimized config: CUDA Graph decode with warm prompt replay and chunked prefill")

        from ch18.vllm_v1_workload import _engine_prompts, _tokenized_requests
        from core.benchmark.verification import verification_input_seed

        tokenizer = self.llm.get_tokenizer()
        self._verify_live_prompts = verification_input_seed.get() is not None
        self.prompt_ids, self.prompt_lengths = _tokenized_requests(
            tokenizer, self.batch_size, self.max_model_len - self.max_tokens,
        )
        self.prompt_vocab_size = len(tokenizer)
        tokens_prompt_cls = self._tokens_prompt_cls
        if tokens_prompt_cls is None:
            raise RuntimeError("setup() did not prepare vLLM TokensPrompt")
        self.prompts = _engine_prompts(tokens_prompt_cls, self.prompt_ids, self.prompt_lengths)

        # Sampling parameters
        sampling_params_cls = self._sampling_params_cls
        if sampling_params_cls is None:
            raise RuntimeError("setup() did not prepare vLLM SamplingParams")
        self.sampling_params = sampling_params_cls(
            max_tokens=self.max_tokens,
            temperature=0.0,
            top_p=1.0,
            seed=42,
        )

    def run(self) -> dict[str, Any]:
        """Execute optimized vLLM inference."""
        prompts = self.prompts
        if self._verify_live_prompts:
            from ch18.vllm_v1_workload import _engine_prompts

            prompts = _engine_prompts(self._tokens_prompt_cls, self.prompt_ids, self.prompt_lengths)
        torch.cuda.synchronize()
        start = time.perf_counter()

        # Generate (CUDA graphs will be used after warmup)
        outputs = self.llm.generate(prompts, self.sampling_params, use_tqdm=False)

        torch.cuda.synchronize()
        end = time.perf_counter()

        elapsed = end - start
        self._last_responses = outputs

        # Calculate metrics
        total_tokens = sum(len(output.outputs[0].token_ids) for output in outputs)
        first_ids = outputs[0].outputs[0].token_ids if outputs else []
        token_ids = self._store_token_preview(first_ids)
        throughput = total_tokens / elapsed
        mean_latency_ms = (elapsed / len(self.prompts)) * 1000

        metrics = self._result_payload
        metrics["mean_latency_ms"] = mean_latency_ms
        metrics["throughput_tokens_per_sec"] = throughput
        metrics["total_tokens"] = total_tokens
        metrics["token_ids"] = token_ids
        metrics["runtime_mode"] = self._runtime_mode
        return metrics

    def report_metrics(self) -> None:
        """Log the last structured result after harness timing is complete."""
        logger.info(
            "Throughput: %.2f tokens/sec",
            self._result_payload["throughput_tokens_per_sec"],
        )
        logger.info(
            "Mean latency: %.2f ms",
            self._result_payload["mean_latency_ms"],
        )

    def cleanup(self) -> None:
        """Clean up resources."""
        if hasattr(self, "llm"):
            try:
                shutdown_vllm_runtime(self.llm, logger=logger.warning)
            finally:
                del self.llm
        torch.cuda.empty_cache()


class OptimizedVLLMV1IntegrationBenchmark(VerificationPayloadMixin, BaseBenchmark):
    """Benchmark wrapper for the optimized vLLM path."""

    allowed_benchmark_fn_antipatterns = ("sync",)
    story_metadata = {
        "timed_workload": "Repeat the same prompt batch after warmup",
        "prefix_cache_enabled": True,
        "cuda_graph_decode_enabled": True,
    }

    def __init__(self):
        super().__init__()
        self.runner = OptimizedVLLMV1Integration()
        # Profiling wrappers should teardown vLLM workers instead of hard-exiting.
        self.profile_require_teardown = True
        # vLLM kernels execute in worker subprocesses, so parent NVTX include
        # filters can hide all kernels from NCU capture.
        self.disable_ncu_nvtx_filter = True
        # Keep NCU replay scoped to kernel to avoid repeated full application
        # replays that can exceed benchmark timeout budgets.
        self.preferred_ncu_replay_mode = "kernel"
        self._metrics: dict[str, Any] = {}
        self.output: Optional[torch.Tensor] = None
        self._last_token_ids: Optional[torch.Tensor] = None
        self._token_id_buffer: Optional[torch.Tensor] = None
        self._batch_size_tensor: Optional[torch.Tensor] = None
        self._max_tokens_tensor: Optional[torch.Tensor] = None
        self._max_model_len_tensor: Optional[torch.Tensor] = None
        self._target_override_error: str | None = None
        self._verification_payload = None
        self.register_workload_metadata(
            requests_per_iteration=float(self.runner.batch_size),
            tokens_per_iteration=float(self.runner.batch_size * self.runner.max_tokens),
        )

    def apply_target_overrides(self, argv: list[str]) -> None:
        """Select the offline model and context bound before vLLM setup."""
        if hasattr(self.runner, "llm"):
            raise RuntimeError("vLLM target overrides must be applied before setup()")
        try:
            model_name, max_model_len = _parse_target_overrides(
                argv,
                default_model=self.runner.model_name,
                default_max_model_len=self.runner.max_model_len,
                max_tokens=self.runner.max_tokens,
            )
        except ValueError as exc:
            self._target_override_error = str(exc)
            raise
        self._target_override_error = None
        self.runner.model_name = model_name
        self.runner.max_model_len = max_model_len

    def setup(self) -> None:
        if self._target_override_error is not None:
            raise ValueError(f"Invalid target override: {self._target_override_error}")
        self.runner.setup()
        self.input_jitter_bounds = {"prompt_ids": (0, self.runner.prompt_vocab_size)}
        self._metrics = {}
        self.output = None
        self._last_token_ids = None
        self._token_id_buffer = torch.empty(_TOKEN_PREVIEW_CAPACITY, dtype=torch.int32)
        self._batch_size_tensor = torch.empty((), dtype=torch.int64)
        self._max_tokens_tensor = torch.empty((), dtype=torch.int64)
        self._max_model_len_tensor = torch.empty((), dtype=torch.int64)
        self._batch_size_tensor.fill_(int(self.runner.batch_size))
        self._max_tokens_tensor.fill_(int(self.runner.max_tokens))
        self._max_model_len_tensor.fill_(int(self.runner.max_model_len))

    def _materialize_token_ids(self, token_ids: Sequence[int]) -> torch.Tensor:
        num_ids = len(token_ids)
        token_buffer = self._token_id_buffer
        if token_buffer is None:
            raise RuntimeError("setup() must initialize the token ID buffer")
        if num_ids > token_buffer.numel():
            raise RuntimeError("Runner returned more token IDs than the preview buffer can hold")
        token_view = token_buffer.narrow(0, 0, num_ids)
        for index, token_id in enumerate(token_ids):
            token_view[index] = int(token_id)
        return token_view

    def benchmark_fn(self) -> None:
        """Entry point used by the harness warmup/iteration loops."""
        self._metrics = self.runner.run()
        token_ids = self._metrics.get("token_ids")
        if token_ids is None:
            raise RuntimeError("Runner did not return token_ids for verification")
        self._last_token_ids = self._materialize_token_ids(token_ids)
        self.output = self._last_token_ids

    def capture_verification_payload(self) -> None:
        if self._last_token_ids is None:
            raise RuntimeError("benchmark_fn() must run before capture_verification_payload()")
        if (
            self._batch_size_tensor is None
            or self._max_tokens_tensor is None
            or self._max_model_len_tensor is None
        ):
            raise RuntimeError("setup() must initialize verification metadata tensors")
        from ch18.vllm_v1_workload import _complete_token_output, _last_batch_cached_tokens

        self.output = _complete_token_output(
            self.runner._last_responses, self.runner.batch_size, self.runner.max_tokens,
        )
        cached_tokens = _last_batch_cached_tokens(self.runner._last_responses)
        if cached_tokens is not None:
            self._metrics["cached_prompt_tokens_last_batch"] = cached_tokens
        self._set_verification_payload(
            inputs={
                "prompt_ids": self.runner.prompt_ids,
                "prompt_lengths": self.runner.prompt_lengths,
                "batch_size": self._batch_size_tensor,
                "max_tokens": self._max_tokens_tensor,
                "max_model_len": self._max_model_len_tensor,
            },
            output=self.output,
            batch_size=self.runner.batch_size,
            parameter_count=0,
            precision_flags={
                "fp16": False,
                "bf16": True,
                "fp8": False,
                "tf32": torch.backends.cuda.matmul.allow_tf32,
            },
            output_tolerance=(0.0, 0.0),
        )

    def teardown(self) -> None:
        self.runner.cleanup()
        self._token_id_buffer = None
        self._batch_size_tensor = None
        self._max_tokens_tensor = None
        self._max_model_len_tensor = None
        super().teardown()

    def get_config(self) -> BenchmarkConfig:
        return BenchmarkConfig(
            iterations=3,
            warmup=1,
            use_subprocess=True,
            setup_timeout_seconds=600,
            measurement_timeout_seconds=600,
            timing_method="wall_clock",
        )

    def get_workload_metadata(self) -> WorkloadMetadata | None:
        return WorkloadMetadata(
            requests_per_iteration=float(self.runner.batch_size),
            tokens_per_iteration=float(
                self._metrics.get("total_tokens", self.runner.batch_size * self.runner.max_tokens)
            ),
        )

    def get_input_signature(self) -> dict:
        from ch18.vllm_v1_workload import _complete_token_signature

        return _complete_token_signature(
            self.runner.batch_size,
            self.runner.max_model_len - self.runner.max_tokens,
            self.runner.max_tokens,
        ).to_dict()

    def get_custom_metrics(self) -> dict[str, Any]:
        self.runner.report_metrics()
        return self._metrics


def get_benchmark() -> BaseBenchmark:
    return OptimizedVLLMV1IntegrationBenchmark()
