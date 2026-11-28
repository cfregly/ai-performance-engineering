"""Shared benchmark bases for the block scaling lab."""

from __future__ import annotations

from typing import Optional

import torch

from core.benchmark.verification_mixin import VerificationPayloadMixin
from core.harness.benchmark_harness import BaseBenchmark, BenchmarkConfig, WorkloadMetadata
from labs.block_scaling.block_scaling_common import (
    BLOCK_SCALING_SOURCE_URL,
    BlockScalingConfig,
    BlockScalingProblem,
    build_problem,
    load_lab_config_from_env,
    theoretical_flops,
    verification_inputs,
)


class BlockScalingBenchmarkBase(VerificationPayloadMixin, BaseBenchmark):
    """Common harness integration for the software and hardware block-scaling paths."""

    benchmark_path = ""
    nvtx_label = ""
    compile_hardware = False
    hardware_blockscaled = False

    def __init__(self) -> None:
        super().__init__()
        self.config: BlockScalingConfig = load_lab_config_from_env()
        self.problem: Optional[BlockScalingProblem] = None
        self.last_run_completed = False
        self.verification_summary: Optional[dict[str, float]] = None
        self.output: Optional[torch.Tensor] = None
        self._workload = WorkloadMetadata(
            requests_per_iteration=float(self.config.l),
            custom_units_per_iteration=theoretical_flops(self.config),
            custom_unit_name="FLOPs",
        )

    def setup(self) -> None:
        self.problem = build_problem(self.config, compile_hardware=self.compile_hardware)
        self.output = None
        self.last_run_completed = False
        self.verification_summary = None
        self._post_setup()

    def _post_setup(self) -> None:
        """Hook for subclasses that need additional setup-time work."""

    def _require_problem(self) -> BlockScalingProblem:
        if self.problem is None:
            raise RuntimeError("Block scaling problem is not initialized")
        return self.problem

    def benchmark_fn(self) -> None:
        problem = self._require_problem()
        with torch.inference_mode():
            with self._nvtx_range(self.nvtx_label):
                self._run_problem(problem)
        self.last_run_completed = True

    def prepare_timed_iteration(self) -> None:
        self.last_run_completed = False
        self.output = None

    def _run_problem(self, problem: BlockScalingProblem) -> None:
        raise NotImplementedError

    def _build_verification_output(self, problem: BlockScalingProblem) -> torch.Tensor:
        raise NotImplementedError

    def teardown(self) -> None:
        self.problem = None
        self.last_run_completed = False
        self.verification_summary = None
        self.output = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def get_config(self) -> BenchmarkConfig:
        return BenchmarkConfig(
            iterations=20,
            warmup=5,
            measurement_timeout_seconds=120,
        )

    def get_workload_metadata(self) -> Optional[WorkloadMetadata]:
        return self._workload

    def get_custom_metrics(self) -> Optional[dict[str, float]]:
        problem_metrics = {
            "block_scaling.hardware_blockscaled": float(self.hardware_blockscaled),
            "block_scaling.sf_vec_size": float(self.config.sf_vec_size),
        }
        if self.verification_summary is not None:
            problem_metrics["block_scaling.max_abs_error"] = self.verification_summary["max_abs_error"]
            problem_metrics["block_scaling.mean_abs_error"] = self.verification_summary["mean_abs_error"]
        return problem_metrics

    def get_story_metadata(self) -> Optional[dict[str, object]]:
        return {
            "block_scaling.path": self.benchmark_path,
            "block_scaling.mnkl": list(self.config.mnkl),
            "block_scaling.mma_tiler_mn": list(self.config.mma_tiler_mn),
            "block_scaling.cluster_shape_mn": list(self.config.cluster_shape_mn),
            "block_scaling.source": BLOCK_SCALING_SOURCE_URL,
        }

    def capture_verification_payload(self) -> None:
        problem = self._require_problem()
        if not self.last_run_completed:
            raise RuntimeError("The measured block scaling call did not complete")
        output = self._build_verification_output(problem)
        if output.shape != (self.config.m, self.config.n, self.config.l):
            raise RuntimeError("The measured block scaling call did not produce the complete output")
        inputs = verification_inputs(self.config)
        inputs.update({
            "a": problem.baseline_a,
            "b": problem.baseline_b,
            "scale_a": problem.baseline_sfa,
            "scale_b": problem.baseline_sfb,
        })
        self._set_verification_payload(
            inputs=inputs,
            output=output,
            batch_size=self.config.l,
            parameter_count=0,
            precision_flags={
                **self._verification_precision_flags(),
                "tf32": torch.backends.cuda.matmul.allow_tf32,
            },
            output_tolerance=(1e-2, self.config.tolerance),
            signature_overrides={"quantization_mode": "nvfp4_block_scaling"},
        )

    def validate_result(self) -> Optional[str]:
        if self.problem is None:
            return "Block scaling problem is not initialized"
        if not self.last_run_completed:
            return f"{self.benchmark_path} benchmark did not complete"
        return None

    def _verification_precision_flags(self) -> dict[str, bool]:
        return {}


class BaselineBlockScalingBenchmarkBase(BlockScalingBenchmarkBase):
    """Materialize scale factors in BF16 and then call matmul."""

    benchmark_path = "software_dequant_bf16"
    nvtx_label = "block_scaling_software_dequant"
    def _run_problem(self, problem: BlockScalingProblem) -> None:
        self.output = problem.run_software()

    def _build_verification_output(self, problem: BlockScalingProblem) -> torch.Tensor:
        if self.output is None:
            raise RuntimeError("The measured software matmul produced no output")
        return self.output.float()

    def _verification_precision_flags(self) -> dict[str, bool]:
        return {
            "fp16": self.config.software_dtype == torch.float16,
            "bf16": self.config.software_dtype == torch.bfloat16,
        }


class OptimizedBlockScalingBenchmarkBase(BlockScalingBenchmarkBase):
    """Compile once and measure only Blackwell's hardware blockscaled path."""

    benchmark_path = "hardware_blockscaled_cutlass"
    nvtx_label = "block_scaling_hardware_blockscaled"
    compile_hardware = True
    hardware_blockscaled = True

    def __init__(self) -> None:
        super().__init__()
        self._replay_graph: Optional[torch.cuda.CUDAGraph] = None

    def _post_setup(self) -> None:
        """Capture the compiled blockscaled launch in a CUDA graph for replay.

        The CuTeDSL host invoke costs ~8us per call; inside the harness's
        per-iteration timing frame (event bracket + full-device sync) that
        host time is exposed on the GPU timeline. Replaying a pre-captured
        graph (~2us launch) removes it. Inputs are static device buffers
        (identical to the eager path), so every replay re-executes the full
        GEMM on the same data. Verification reads the output produced by
        the measured launch. Set
        AISP_BLOCK_SCALING_DISABLE_GRAPH=1 to fall back to eager launches.
        """
        import os as _os

        if _os.getenv("AISP_BLOCK_SCALING_DISABLE_GRAPH", "").strip().lower() in {
            "1", "true", "yes", "on",
        }:
            self._replay_graph = None
            return
        problem = self._require_problem()
        if problem.compiled_gemm is None:
            self._replay_graph = None
            return
        try:
            import cuda.bindings.driver as _cuda_drv

            capture_stream = torch.cuda.Stream()
            with torch.cuda.stream(capture_stream):
                problem.compiled_gemm(
                    problem.a_tensor,
                    problem.b_tensor,
                    problem.sfa_tensor,
                    problem.sfb_tensor,
                    problem.c_tensor,
                    _cuda_drv.CUstream(capture_stream.cuda_stream),
                )
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=capture_stream):
                current = torch.cuda.current_stream()
                problem.compiled_gemm(
                    problem.a_tensor,
                    problem.b_tensor,
                    problem.sfa_tensor,
                    problem.sfb_tensor,
                    problem.c_tensor,
                    _cuda_drv.CUstream(current.cuda_stream),
                )
            torch.cuda.synchronize()
            self._replay_graph = graph
        except Exception:
            self._replay_graph = None

    def _run_problem(self, problem: BlockScalingProblem) -> None:
        if self._replay_graph is not None:
            self._replay_graph.replay()
        else:
            problem.run_hardware()

    def prepare_timed_iteration(self) -> None:
        super().prepare_timed_iteration()
        problem = self._require_problem()
        output_backing = problem.tensor_backings[-1]
        if not isinstance(output_backing, torch.Tensor) or not output_backing.is_floating_point():
            raise RuntimeError("The hardware output must have a floating-point tensor backing")
        output_backing.fill_(float("nan"))
        self._synchronize()

    def teardown(self) -> None:
        self._replay_graph = None
        super().teardown()

    def get_custom_metrics(self) -> Optional[dict[str, float]]:
        metrics = super().get_custom_metrics() or {}
        metrics["block_scaling.graph_replay"] = float(self._replay_graph is not None)
        return metrics

    def _build_verification_output(self, problem: BlockScalingProblem) -> torch.Tensor:
        self._synchronize()
        output = problem.extract_hardware_output()
        if not output.isfinite().all():
            raise RuntimeError("The hardware matmul did not overwrite every output element")
        return output

    def _verification_precision_flags(self) -> dict[str, bool]:
        return {"fp16": False, "bf16": True}
