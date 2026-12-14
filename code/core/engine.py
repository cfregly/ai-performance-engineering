"""
🚀 PerformanceEngine - The Unified Core of AI Systems Performance

This is THE single source of truth for all performance analysis functionality.
All interfaces (CLI, MCP, Web UI, Python API) should use this engine.

Architecture:
    PerformanceEngine (this file)
        ↓
    ┌───────┬───────┬───────┬────────┐
    │  CLI  │  MCP  │  Web  │ Python │
    │ aisp  │ Tools │  UI   │  API   │
    └───────┴───────┴───────┴────────┘

UNIFIED DOMAIN MODEL: 10 clean domains with consistent naming.

Domains:
    1. gpu        - Hardware info, topology, power, bandwidth
    2. system     - Software stack, dependencies, capabilities
    3. profile    - nsys/ncu profiling, flame graphs, HTA
    4. analyze    - Bottlenecks, pareto, scaling, memory patterns
    5. optimize   - Recommendations, ROI, techniques, compound effects
    6. distributed- Parallelism planning, NCCL, FSDP, tensor parallel
    7. inference  - vLLM config, quantization, deployment
    8. benchmark  - Run & track benchmarks, history, targets
    9. ai         - Ask questions, explain concepts, LLM analysis
   10. export     - CSV, PDF, HTML reports

Usage:
    from core.engine import get_engine
    
    engine = get_engine()
    
    # GPU info
    engine.gpu.info()
    engine.gpu.bandwidth()
    engine.gpu.topology()
    
    # System info
    engine.system.software()
    engine.system.dependencies()
    
    # Profiling
    engine.profile.flame_graph()
    engine.profile.compare(chapter="ch11")
    
    # Analysis
    engine.analyze.bottlenecks()
    engine.analyze.pareto()
    engine.analyze.whatif(max_vram_gb=24)
    
    # Optimization
    engine.optimize.recommend(model_size=70, gpus=8)
    engine.optimize.techniques()
    engine.optimize.roi()
    
    # Distributed training
    engine.distributed.plan(model_size=70, gpus=16, nodes=2)
    engine.distributed.nccl()
    
    # Inference
    engine.inference.vllm_config(model="meta-llama/Llama-3.1-70B", model_params_b=70)
    engine.inference.quantization()
    
    # Benchmarks
    engine.benchmark.run(targets=["ch07"])
    engine.benchmark.history()
    engine.benchmark.targets()
    
    # AI-powered
    engine.ai.ask("Why is my attention kernel slow?")
    engine.ai.explain("flash-attention")
    
    # Export
    engine.export.csv()
    engine.export.html()
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional, Dict, Any, List, Callable, Union


# Find code root
CODE_ROOT = Path(__file__).resolve().parent.parent


# =============================================================================
# LAZY LOADING - Don't import heavy modules until needed
# =============================================================================

_handler_instance = None
_analyzer_instance = None
_handler_lock = threading.Lock()
_analyzer_lock = threading.Lock()
_EXPECTED_SAFE_CALL_EXCEPTIONS = (AttributeError, FileNotFoundError, PermissionError, ValueError)


def _get_handler():
    """Lazy load the shared PerfCore facade to avoid import overhead."""
    global _handler_instance
    if _handler_instance is None:
        with _handler_lock:
            if _handler_instance is None:
                from core.perf_core import get_core

                _handler_instance = get_core()
    return _handler_instance


def _get_analyzer():
    """Shared analyzer for CLI/UI without HTTP handler."""
    global _analyzer_instance
    if _analyzer_instance is None:
        with _analyzer_lock:
            if _analyzer_instance is None:
                from core.analysis.performance_analyzer import (
                    PerformanceAnalyzer,
                    load_benchmark_data,
                )

                _analyzer_instance = PerformanceAnalyzer(load_benchmark_data)
    return _analyzer_instance


def _exception_type_name(exc: BaseException) -> str:
    name = type(exc).__name__
    s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1).lower()


def _error_result(exc: BaseException, **extra: Any) -> Dict[str, Any]:
    return {
        "success": False,
        "error": str(exc),
        "error_type": _exception_type_name(exc),
        **extra,
    }


def _safe_call(func: Callable, *args, **kwargs) -> Dict[str, Any]:
    """Call a function and adapt only expected user-facing failures.

    Unexpected exceptions are re-raised so tests and audits can see them.
    """
    try:
        return func(*args, **kwargs)
    except _EXPECTED_SAFE_CALL_EXCEPTIONS as exc:
        if isinstance(exc, AttributeError):
            exc = AttributeError(f"Method not available: {exc}")
        return _error_result(exc)


# =============================================================================
# DOMAIN MODEL SPECIFICATION
# =============================================================================

DOMAINS = {
    "gpu": {
        "description": "GPU hardware info, topology, power, bandwidth",
        "operations": ["info", "topology", "power", "bandwidth", "nvlink", "control"]
    },
    "system": {
        "description": "Software stack, dependencies, environment",
        "operations": ["software", "dependencies", "capabilities", "context", "parameters"]
    },
    "profile": {
        "description": "Profiling with nsys/ncu/torch, flame graphs, HTA",
        "operations": ["nsys", "ncu", "torch", "hta", "flame_graph", "compare", "kernels"]
    },
    "analyze": {
        "description": "Performance analysis and bottleneck detection",
        "operations": ["bottlenecks", "pareto", "scaling", "whatif", "stacking", "power", "memory"]
    },
    "optimize": {
        "description": "Optimization recommendations and techniques",
        "operations": ["recommend", "techniques", "roi", "compound", "playbooks"]
    },
    "distributed": {
        "description": "Distributed training: parallelism, NCCL, FSDP",
        "operations": ["plan", "nccl", "fsdp", "tensor_parallel", "pipeline", "slurm"]
    },
    "inference": {
        "description": "Inference optimization: vLLM, quantization, deployment",
        "operations": ["vllm_config", "quantization", "deploy", "estimate"]
    },
    "benchmark": {
        "description": "Run benchmarks, track history, list targets",
        "operations": ["run", "targets", "history", "data", "overview", "compare", "compare_runs"]
    },
    "ai": {
        "description": "LLM-powered analysis, questions, explanations",
        "operations": ["ask", "explain", "analyze_kernel", "suggest_tools", "status"]
    },
    "export": {
        "description": "Export reports in CSV, PDF, HTML formats",
        "operations": ["csv", "pdf", "html", "report"]
    },
}


# =============================================================================
# DOMAIN 1: GPU
# =============================================================================

class GPUDomain:
    """
    GPU hardware operations.
    
    Operations:
        info()          - Get GPU name, memory, temperature, power, utilization
        topology()      - Multi-GPU topology: NVLink, PCIe, P2P matrix
        power()         - Power draw, limits, thermal status, throttling
        bandwidth()     - Memory bandwidth test (actual vs theoretical)
        nvlink()        - NVLink status and bandwidth
        control()       - GPU control state (clocks, persistence)
    """
    
    def __init__(self, parent: 'PerformanceEngine'):
        self._parent = parent
    
    def info(self) -> Dict[str, Any]:
        """Get GPU information: name, memory, temperature, power, utilization."""
        return _get_handler().get_gpu_info()
    
    def topology(self) -> Dict[str, Any]:
        """Get GPU topology: NVLink/PCIe connections, P2P matrix, NUMA affinity."""
        return _get_handler().get_gpu_topology()
    
    def power(self) -> Dict[str, Any]:
        """Get power status: draw, limits, temperature, throttling state."""
        return _safe_call(_get_analyzer().get_power_efficiency)
    
    def bandwidth(self) -> Dict[str, Any]:
        """Run GPU memory bandwidth test (actual vs theoretical HBM bandwidth)."""
        from core.diagnostics import microbench

        return _safe_call(microbench.gpu_memory_bandwidth_test)
    
    def nvlink(self) -> Dict[str, Any]:
        """Get NVLink status: links per GPU, total bandwidth."""
        return _get_handler().get_nvlink_status()
    
    def control(self) -> Dict[str, Any]:
        """Get GPU control state: clock settings, persistence mode, and power limit."""
        from core.benchmark.run_manifest import get_gpu_state

        gpu_info = _get_handler().get_gpu_info()
        state = _safe_call(get_gpu_state, allow_telemetry_failures=True)
        return {
            "gpu_name": gpu_info.get("name"),
            "available": gpu_info.get("available", False),
            **(state if isinstance(state, dict) else {}),
        }
    
    def topology_matrix(self) -> Dict[str, Any]:
        """Get raw nvidia-smi topo -m output."""
        try:
            proc = subprocess.run(["nvidia-smi", "topo", "-m"], capture_output=True, text=True, timeout=5)
            return {"stdout": proc.stdout, "stderr": proc.stderr, "returncode": proc.returncode}
        except (subprocess.TimeoutExpired, FileNotFoundError, OSError) as exc:
            return _error_result(exc)


# =============================================================================
# DOMAIN 2: SYSTEM
# =============================================================================

class SystemDomain:
    """
    System and software stack operations.
    
    Operations:
        software()      - PyTorch, CUDA, Python versions
        dependencies()  - Check ML/AI dependency health
        capabilities()  - Hardware capabilities (TMA, FP8, tensor cores)
        context()       - Full system context for AI analysis
        parameters()    - Kernel parameters affecting performance
        container()     - Container/cgroup limits
        env()           - Environment snapshot (CUDA/torch/NCCL vars)
        network()       - Network + InfiniBand status
        clock_lock_check() - Validate harness GPU clock locking works
    """
    
    def __init__(self, parent: 'PerformanceEngine'):
        self._parent = parent
    
    def software(self) -> Dict[str, Any]:
        """Get software stack: PyTorch, CUDA, cuDNN, Python versions."""
        return _get_handler().get_software_info()
    
    def dependencies(self) -> Dict[str, Any]:
        """Check ML/AI dependency health: torch, triton, flash-attn, etc."""
        return _get_handler().get_dependency_health()
    
    def capabilities(self) -> Dict[str, Any]:
        """Get hardware capabilities: TMA, TMEM, tensor cores, FP8 support."""
        return _get_handler().get_hardware_capabilities()
    
    def context(self) -> Dict[str, Any]:
        """Get full system context for AI analysis."""
        return _get_handler().get_full_system_context()
    
    def parameters(self) -> Dict[str, Any]:
        """Get kernel parameters affecting performance (swappiness, etc.)."""
        return _get_handler().get_system_parameters()
    
    def container(self) -> Dict[str, Any]:
        """Get container/cgroup limits."""
        return _get_handler().get_container_limits()

    def env(self) -> Dict[str, Any]:
        """Get environment variables relevant to performance."""
        return _get_handler().get_system_env()

    def network(self) -> Dict[str, Any]:
        """Get network/InfiniBand status and NCCL env snapshot."""
        return _get_handler().get_network_status()
    
    def cpu_memory(self) -> Dict[str, Any]:
        """Analyze CPU/memory hierarchy: NUMA, caches, TLB."""
        return _get_handler().get_cpu_memory_analysis()

    def clock_lock_check(
        self,
        sm_clock_mhz: Optional[int] = None,
        mem_clock_mhz: Optional[int] = None,
        devices: Optional[List[int]] = None,
    ) -> Dict[str, Any]:
        """Validate GPU clock locking works via the harness (required for canonical benchmarks)."""
        from core.harness.clock_lock_check import clock_lock_check

        return _safe_call(
            clock_lock_check,
            sm_clock_mhz=sm_clock_mhz,
            mem_clock_mhz=mem_clock_mhz,
            devices=devices,
        )


# =============================================================================
# DOMAIN 3: PROFILE
# =============================================================================

class ProfileDomain:
    """
    Profiling operations with nsys, ncu, torch.profiler.
    
    Operations:
        nsys(command)       - Run Nsight Systems profiling
        ncu(command)        - Run Nsight Compute profiling
        torch(script)       - Run torch.profiler capture
        hta(command)        - Run HTA-friendly nsys capture + analysis
        flame_graph()       - Get flame graph visualization data
        compare(chapter)    - Compare baseline vs optimized profiles
        kernels()           - Get kernel execution breakdown
        list_profiles()     - List available profile pairs
        memory_timeline()   - Memory allocation timeline
        roofline()          - Roofline model data
        ncu_summary()       - Top-N kernel summary from an existing NCU report
    """
    
    def __init__(self, parent: 'PerformanceEngine'):
        self._parent = parent
    
    def flame_graph(self, trace_path: str | Path | None = None) -> Dict[str, Any]:
        """Sum complete events from one .json or .json.gz trace, or summarize the latest managed trace."""
        if trace_path is None:
            return _get_handler().get_flame_graph_data()
        from core.profile_artifacts import load_flame_graph_data

        return load_flame_graph_data(trace_path=trace_path)
    
    def kernels(self) -> Dict[str, Any]:
        """Get kernel execution breakdown."""
        return _get_handler().get_kernel_breakdown()
    
    def memory_timeline(self) -> Dict[str, Any]:
        """Get memory allocation timeline."""
        return _get_handler().get_memory_timeline()
    
    def hta(self) -> Dict[str, Any]:
        """Get Holistic Trace Analysis data."""
        return _get_handler().get_hta_analysis()
    
    def torch(self) -> Dict[str, Any]:
        """Get latest torch.profiler capture summary."""
        return _get_handler().get_torch_profiler()
    
    def compile_analysis(self) -> Dict[str, Any]:
        """Get torch.compile analysis."""
        return _get_handler().get_compile_analysis()
    
    def roofline(self) -> Dict[str, Any]:
        """Get roofline model data."""
        return _get_handler().get_roofline_data()
    
    def compare(self, chapter: str) -> Dict[str, Any]:
        """Compare baseline vs optimized profiles for a chapter."""
        return _get_handler().compare_profiles(chapter)
    
    def list_profiles(self) -> Dict[str, Any]:
        """List available profile pairs for comparison."""
        return _get_handler().list_deep_profile_pairs()
    
    def recommendations(self) -> Dict[str, Any]:
        """Get profiling recommendations."""
        return _get_handler().get_profile_recommendations()
    
    def nsys_summary(self, report_path: str) -> Dict[str, Any]:
        """Summarize an existing nsys report."""
        return _safe_call(_get_handler().summarize_nsys_report, report_path)

    def ncu_summary(
        self,
        report_path: str,
        top_k: int = 10,
        metrics: Optional[List[str]] = None,
        timeout_seconds: int = 60,
    ) -> Dict[str, Any]:
        """Summarize an existing ncu report (.ncu-rep, .ncu-repz or exported CSV)."""
        if not report_path:
            return {"success": False, "error": "report_path is required"}

        from core.profiling.ncu_summary import summarize_ncu_report

        return _safe_call(
            summarize_ncu_report,
            Path(report_path),
            top_k=top_k,
            metrics=metrics,
            timeout_seconds=timeout_seconds,
        )


# =============================================================================
# DOMAIN 4: ANALYZE
# =============================================================================

_BOTTLENECK_MODES = ("profile", "llm", "both")
_BOTTLENECK_FOCUS_AREAS = ("bottleneck", "memory", "compute")


def _profile_trace_bottlenecks() -> Dict[str, Any]:
    """Run rule-based bottleneck detection on the newest Chrome trace under the bench root."""
    from core import profile_artifacts, profile_insights

    selection = profile_artifacts.find_newest_chrome_trace(Path(_get_handler().bench_root))
    if selection.get("error"):
        return selection
    trace_path: Path = selection["trace_path"]
    events: List[Any] = selection["events"]
    skipped_json_lines: List[str] = selection["skipped_json_lines"]
    if not events:
        return {
            "success": False,
            "error": f"Chrome trace {trace_path} has no events.",
            "error_type": "empty_chrome_trace",
            "trace_path": str(trace_path),
            "skipped_json_lines": skipped_json_lines,
        }
    flame_data = profile_artifacts.flame_graph_from_trace_events(events, trace_path)
    kernel_data = profile_artifacts.load_kernel_breakdown(flame_data)
    # The trace may come from another host, so this host's capability probe is
    # not attached to the findings.
    result = profile_insights.detect_bottlenecks(flame_data, kernel_data, None)
    result["trace_path"] = str(trace_path)
    result["trace_event_count"] = len(events)
    result["skipped_json_lines"] = skipped_json_lines
    if not flame_data["value"]:
        result["message"] = (
            f"Chrome trace {trace_path} has {len(events)} event(s) but no complete ('ph': 'X') "
            f"event longer than {profile_artifacts.FLAME_MIN_EVENT_US} us, so there is no time to rank."
        )
    if flame_data.get("warnings"):
        result["warnings"] = flame_data["warnings"]
    return result


def _llm_bottleneck_analysis(profile_result: Dict[str, Any], focus: str) -> Dict[str, Any]:
    """Ask the configured LLM to explain rule-based findings from one trace."""
    from core.llm import PERF_EXPERT_SYSTEM, is_available, llm_call

    if not is_available():
        return {
            "success": False,
            "error": "LLM not configured. Set OPENAI_API_KEY or ANTHROPIC_API_KEY.",
            "error_type": "llm_unavailable",
        }
    if profile_result.get("error"):
        return {
            "success": False,
            "error": f"No profile findings to analyze: {profile_result['error']}",
            "error_type": "no_profile_bottlenecks",
            "profile_error_type": profile_result.get("error_type"),
        }
    findings = profile_result.get("bottlenecks") or []
    if not findings:
        reason = profile_result.get("message") or "no rule-based bottleneck crossed its threshold"
        return {
            "success": False,
            "error": f"No profile findings to analyze: {reason}",
            "error_type": "no_profile_bottlenecks",
            "trace_path": profile_result.get("trace_path"),
        }
    prompt = (
        f"Focus area: {focus}\n"
        f"Trace: {profile_result.get('trace_path')}\n"
        "Summed trace-event duration (us): "
        f"{profile_result.get('total_time_us')}\n"
        f"Rule-based findings:\n{json.dumps(findings, indent=2)}\n\n"
        "Explain the most likely root cause of these findings for the focus area. "
        "Name the next measurement or change to try, and say which finding supports it."
    )
    return {
        "success": True,
        "llm_response": llm_call(prompt, system=PERF_EXPERT_SYSTEM, json_mode=False),
        "focus": focus,
        "trace_path": profile_result.get("trace_path"),
        "finding_count": len(findings),
    }


class AnalyzeDomain:
    """
    Performance analysis and bottleneck detection.
    
    Operations:
        bottlenecks(mode, focus) - Rule-based trace bottlenecks, optional LLM explanation
        pareto()            - Pareto frontier analysis
        scaling()           - Scaling analysis (GPU count)
        whatif(params)      - What-if constraint analysis
        stacking()          - Optimization stacking compatibility
        power()             - Power efficiency analysis
        memory()            - Memory access pattern analysis
        warp_divergence()   - Warp divergence analysis
        bank_conflicts()    - Shared memory bank conflict analysis
        leaderboards()      - Categorized performance leaderboards
    """
    
    def __init__(self, parent: 'PerformanceEngine'):
        self._parent = parent
    
    def bottlenecks(self, mode: str = "both", focus: str = "bottleneck") -> Dict[str, Any]:
        """
        Identify performance bottlenecks in the newest Chrome trace under
        artifacts/runs/*/profiles.

        Args:
            mode: "profile" for rule-based trace analysis, "llm" for an LLM
                explanation of those findings, "both" for combined
            focus: "bottleneck", "memory", or "compute". Only the LLM
                analysis uses it, so profile mode accepts only "bottleneck".
        """
        if mode not in _BOTTLENECK_MODES:
            raise ValueError(f"mode must be one of {list(_BOTTLENECK_MODES)}, got {mode!r}")
        if focus not in _BOTTLENECK_FOCUS_AREAS:
            raise ValueError(
                f"focus must be one of {list(_BOTTLENECK_FOCUS_AREAS)}, got {focus!r}"
            )
        if mode == "profile" and focus != "bottleneck":
            raise ValueError("focus applies only to LLM analysis. Use mode='llm' or mode='both'.")

        profile_result = _profile_trace_bottlenecks()
        llm_result = None
        if mode != "profile":
            llm_result = _llm_bottleneck_analysis(profile_result, focus)

        return {
            "profile": profile_result if mode != "llm" else None,
            "llm": llm_result,
            "source": mode,
            "focus": focus,
        }
    
    def pareto(self) -> Dict[str, Any]:
        """Get Pareto frontier analysis (throughput vs latency vs memory)."""
        return _get_analyzer().get_pareto_frontier()
    
    def scaling(self) -> Dict[str, Any]:
        """Analyze scaling behavior with GPU count."""
        return _get_analyzer().get_scaling_analysis()
    
    def whatif(
        self, 
        max_vram_gb: Optional[float] = None,
        max_latency_ms: Optional[float] = None,
        min_throughput: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        What-if analysis: find optimizations meeting constraints.
        
        Args:
            max_vram_gb: Maximum VRAM budget in GB
            max_latency_ms: Maximum latency constraint in ms
            min_throughput: Minimum throughput requirement
        """
        params = {}
        if max_vram_gb is not None:
            params["vram"] = [str(max_vram_gb)]
        if max_latency_ms is not None:
            params["latency"] = [str(max_latency_ms)]
        if min_throughput is not None:
            params["throughput"] = [str(min_throughput)]
        return _get_analyzer().get_whatif_recommendations(params)
    
    def stacking(self) -> Dict[str, Any]:
        """Analyze optimization stacking compatibility."""
        return _get_analyzer().get_optimization_stacking()
    
    def power(self) -> Dict[str, Any]:
        """Power efficiency analysis."""
        return _get_analyzer().get_power_efficiency()
    
    def tradeoffs(self) -> Dict[str, Any]:
        """Trade-off analysis between metrics."""
        return _get_analyzer().get_tradeoff_analysis()
    
    def memory(self, stride: int = 1, element_size: int = 4) -> Dict[str, Any]:
        """Analyze memory access patterns for coalescing."""
        return _get_handler().get_memory_access_patterns(stride, element_size)
    
    def warp_divergence(self, code: str = "") -> Dict[str, Any]:
        """Analyze warp divergence patterns in kernel code."""
        return _get_handler().get_warp_divergence(code)
    
    def bank_conflicts(self, stride: int = 1, element_size: int = 4) -> Dict[str, Any]:
        """Analyze shared memory bank conflicts."""
        return _get_handler().get_bank_conflicts(stride, element_size)
    
    def leaderboards(self) -> Dict[str, Any]:
        """Get categorized performance leaderboards."""
        return _get_analyzer().get_categorized_leaderboards()
    
    def cost(self) -> Dict[str, Any]:
        """Cost analysis for benchmarks."""
        return _get_analyzer().get_cost_analysis()
    
    def predict_scaling(self, model_size: float, gpus: int) -> Dict[str, Any]:
        """Predict scaling behavior for model size and GPU count."""
        return _get_handler().predict_scaling({"model_size": model_size, "gpus": gpus})
    
    def comm_overlap(self, model: str = "llama-3.1-70b") -> Dict[str, Any]:
        """Analyze communication overlap opportunities."""
        return _get_handler().get_comm_overlap_analysis(model)
    
    def data_loading(self) -> Dict[str, Any]:
        """Analyze data loading pipeline."""
        return _get_handler().get_data_loading_analysis()
    
    def energy(self) -> Dict[str, Any]:
        """Energy efficiency analysis."""
        return _get_handler().get_energy_analysis()


# =============================================================================
# DOMAIN 5: OPTIMIZE
# =============================================================================

class OptimizeDomain:
    """
    Optimization recommendations and techniques.
    
    Operations:
        recommend(model_size, gpus, goal)  - Get recommendations
        techniques()                        - List all optimization techniques
        roi()                              - Calculate optimization ROI
        compound(techniques)               - Analyze compound effects
        playbooks()                        - Get optimization playbooks
        details(technique)                 - Get technique details
    """
    
    def __init__(self, parent: 'PerformanceEngine'):
        self._parent = parent
    
    def recommend(
        self, 
        model_size: float = 7, 
        gpus: int = 1, 
        goal: str = "throughput"
    ) -> Dict[str, Any]:
        """
        Get optimization recommendations for a model configuration.
        
        Args:
            model_size: Model size in billions of parameters
            gpus: Number of GPUs available
            goal: Optimization goal: "throughput", "latency", or "memory"
        """
        result = _safe_call(_get_analyzer().get_constraint_recommendations)
        
        # Add model-specific recommendations
        if model_size >= 70:
            techniques = ["Tensor Parallelism", "Pipeline Parallelism", "FP8 Training", 
                         "Flash Attention", "Gradient Checkpointing"]
            steps = [
                f"Use TP={min(8, gpus)} for 70B+ models",
                "Enable FP8 with Transformer Engine",
                "Use Flash Attention 2 for memory efficiency",
                "Enable gradient checkpointing for large batches",
            ]
        elif model_size >= 13:
            techniques = ["FSDP", "Flash Attention", "Mixed Precision", "Gradient Accumulation"]
            steps = [
                "Use FSDP with FULL_SHARD for memory efficiency",
                "Enable Flash Attention",
                "Use BF16 mixed precision",
            ]
        else:
            techniques = ["torch.compile", "Flash Attention", "Mixed Precision"]
            steps = [
                "Enable torch.compile for 2x speedup",
                "Use Flash Attention",
                "Enable BF16 precision",
            ]
        
        return {
            "model_size": model_size,
            "gpus": gpus,
            "goal": goal,
            "techniques": techniques,
            "estimated_speedup": (1.5, 3.0),
            "estimated_memory_reduction": 40 if model_size >= 70 else 20,
            "confidence": 0.8,
            "rationale": f"Recommendations for {model_size}B model on {gpus} GPUs optimizing for {goal}",
            "implementation_steps": steps,
            "success": True,
            **(result if isinstance(result, dict) else {})
        }
    
    def techniques(self) -> Dict[str, Any]:
        """Get list of all available optimization techniques."""
        return _get_handler().get_all_optimizations()
    
    def roi(self) -> Dict[str, Any]:
        """Calculate ROI for optimization techniques."""
        return _get_handler().get_optimization_roi()
    
    def compound(self, techniques: List[str]) -> Dict[str, Any]:
        """Analyze compound effects of multiple techniques together."""
        from core.analysis.advanced_analysis import CompoundOptimizationCalculator

        calculator = CompoundOptimizationCalculator()
        result = calculator.calculate_compound(list(techniques or []))
        return {"success": True, **asdict(result)}

    def playbooks(self) -> Dict[str, Any]:
        """Get optimization playbooks for common scenarios."""
        from core.analysis.advanced_analysis import get_all_playbooks

        items = get_all_playbooks()
        return {"success": True, "playbooks": items, "count": len(items)}

    def details(self, technique: str) -> Dict[str, Any]:
        """Get detailed information about a specific technique."""
        from core.analysis.advanced_analysis import get_all_optimizations

        needle = (technique or "").strip().lower().replace("-", "_").replace(" ", "_")
        if not needle:
            return {"success": False, "error": "technique is required"}
        for item in get_all_optimizations():
            name = str(item.get("name", ""))
            norm = name.lower().replace("-", "_").replace(" ", "_")
            if norm == needle or needle in norm:
                return {"success": True, "technique": item}
        return {
            "success": False,
            "error": f"Unknown optimization technique: {technique}",
        }


# =============================================================================
# DOMAIN 6: DISTRIBUTED
# =============================================================================

class DistributedDomain:
    """
    Distributed training: parallelism planning, NCCL, FSDP.
    
    Operations:
        plan(model_size, gpus, nodes)  - Plan parallelism strategy
        nccl(nodes, gpus)              - NCCL tuning recommendations
        fsdp(model)                    - FSDP configuration
        tensor_parallel(model)         - Tensor parallelism config
        pipeline(model)                - Pipeline parallelism config
        slurm(model, nodes, gpus)      - Generate SLURM script
        cost_estimate(gpu_type, num_gpus, hours_per_day) - Estimate cloud costs
    """
    
    def __init__(self, parent: 'PerformanceEngine'):
        self._parent = parent
    
    def plan(
        self, 
        model_size: float = 7, 
        gpus: int = 8, 
        nodes: int = 1
    ) -> Dict[str, Any]:
        """
        Plan parallelism strategy for distributed training.
        
        Args:
            model_size: Model size in billions of parameters
            gpus: Total number of GPUs
            nodes: Number of nodes
        """
        return _safe_call(
            _get_handler().get_parallelism_recommendations,
            {"model_size": model_size, "gpus": gpus, "nodes": nodes},
        )
    
    def nccl(self, nodes: int = 1, gpus: int = 8, diagnose: bool = False) -> Dict[str, Any]:
        """
        Get NCCL tuning recommendations.
        
        Args:
            nodes: Number of nodes
            gpus: GPUs per node
            diagnose: If True, run diagnostics
        """
        return _get_handler().get_nccl_recommendations(nodes, gpus, diagnose)
    
    @staticmethod
    def _parse_model_size_b(model: str, default: float = 7.0) -> float:
        import re

        match = re.search(r"(\d+(?:\.\d+)?)\s*[bB]\b", str(model or ""))
        if match:
            return float(match.group(1))
        try:
            return float(model)
        except (TypeError, ValueError):
            return default

    def fsdp(self, model: str = "7b", gpus: int = 8) -> Dict[str, Any]:
        """Get FSDP/ZeRO sharding recommendations for a model."""
        from core.optimization.parallelism_planner import ModelAnalyzer
        from core.optimization.parallelism_planner.sharding_strategies import ShardingOptimizer

        size_b = self._parse_model_size_b(model, default=7.0)
        known = {7.0: "llama-7b", 8.0: "llama-3.1-8b", 13.0: "llama-13b", 70.0: "llama-70b", 405.0: "llama-3.1-405b"}
        preset = known[min(known, key=lambda c: abs(c - size_b))]
        analyzed = ModelAnalyzer().analyze(preset)
        recs = ShardingOptimizer().recommend(model=analyzed, dp_size=gpus, gpu_memory_gb=80.0)
        return {
            "success": True,
            "model": model,
            "model_preset": preset,
            "gpus": gpus,
            "recommendations": [item.to_dict() for item in recs],
        }

    def tensor_parallel(self, model: str = "70b", gpus: int = 8) -> Dict[str, Any]:
        """Get tensor parallelism recommendations."""
        size_b = self._parse_model_size_b(model, default=70.0)
        plan = self.plan(model_size=size_b, gpus=gpus, nodes=1)
        return {"success": True, "strategy": "tensor_parallel", "model": model, "plan": plan}

    def pipeline(self, model: str = "70b", gpus: int = 8, nodes: int = 1) -> Dict[str, Any]:
        """Get pipeline parallelism recommendations."""
        size_b = self._parse_model_size_b(model, default=70.0)
        plan = self.plan(model_size=size_b, gpus=gpus, nodes=nodes)
        return {"success": True, "strategy": "pipeline_parallel", "model": model, "plan": plan}
    
    def slurm(
        self, 
        model: str = "7b", 
        nodes: int = 1, 
        gpus: int = 8, 
        framework: str = "pytorch"
    ) -> Dict[str, Any]:
        """Generate SLURM job script for distributed training."""
        return _get_handler().generate_slurm_script(model, nodes, gpus, framework)
    
    def cost_estimate(
        self,
        gpu_type: str = "h100",
        num_gpus: int = 8,
        hours_per_day: float = 8,
    ) -> Dict[str, Any]:
        """
        Estimate cloud GPU costs for a fixed GPU fleet.

        Args:
            gpu_type: GPU type (e.g., "h100", "a100-80")
            num_gpus: Number of GPUs
            hours_per_day: Usage hours per day
        """
        params = {
            "gpu_type": gpu_type,
            "num_gpus": num_gpus,
            "hours_per_day": hours_per_day,
        }
        return _get_handler().get_cloud_cost_estimate(params)
    
    def topology(self) -> Dict[str, Any]:
        """Get parallelism topology info."""
        from core.optimization.parallelism_planner import TopologyDetector

        def _detect() -> Dict[str, Any]:
            result = TopologyDetector().detect().to_dict()
            result["available"] = True
            return result

        return _safe_call(_detect)


# =============================================================================
# DOMAIN 7: INFERENCE
# =============================================================================

class InferenceDomain:
    """
    Inference optimization: vLLM, quantization, deployment.
    
    Operations:
        vllm_config(model, target)   - Generate vLLM configuration
        quantization(model_size)     - Quantization recommendations (FP8, INT8, INT4)
        deploy(params)               - Generate deployment configuration
        estimate(params)             - Estimate inference performance
    """
    
    def __init__(self, parent: 'PerformanceEngine'):
        self._parent = parent
    
    def vllm_config(
        self,
        model: str,
        model_params_b: Optional[float],
        num_gpus: int = 1,
        gpu_memory_gb: float = 80,
        target: str = "throughput",
        max_seq_length: int = 8192,
        quantization: Optional[str] = None,
        compare: bool = False,
    ) -> Dict[str, Any]:
        """
        Generate vLLM configuration (explicit model size required).
        
        Args:
            model: Model name (e.g., "meta-llama/Llama-3.1-70B")
            model_params_b: Model size in billions (required)
            num_gpus: Number of GPUs available
            gpu_memory_gb: VRAM per GPU in GB
            target: Optimization target: "throughput" or "latency"
            max_seq_length: Max sequence length
            quantization: Optional quantization mode (awq/gptq/fp8/int8)
            compare: If True, compare inference engines instead of config
        """
        return _get_handler().get_vllm_config(
            model=model,
            model_params_b=model_params_b,
            num_gpus=num_gpus,
            gpu_memory_gb=gpu_memory_gb,
            target=target,
            max_seq_length=max_seq_length,
            quantization=quantization,
            compare=compare,
        )
    
    def quantization(
        self,
        model_size: Optional[float] = None,
        target_memory: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Get quantization recommendations (FP8, INT8, INT4, FP4).

        Args:
            model_size: Model size in billions of parameters
            target_memory: Optional VRAM budget per GPU in GB
        """
        params: Dict[str, Any] = {}
        if model_size is not None:
            params["params"] = model_size * 1e9
        result = _get_handler().get_quantization_comparison(params)
        if target_memory is not None and isinstance(result, dict):
            result = dict(result)
            result["target_memory_gb"] = float(target_memory)
            precisions = result.get("precisions") or result.get("formats") or result.get("comparison")
            if isinstance(precisions, dict):
                fitting = [
                    name
                    for name, info in precisions.items()
                    if isinstance(info, dict)
                    and isinstance(info.get("memory_gb"), (int, float))
                    and float(info["memory_gb"]) <= float(target_memory)
                ]
                result["fits_target_memory"] = fitting
            elif isinstance(precisions, list):
                fitting = [
                    item.get("name") or item.get("precision")
                    for item in precisions
                    if isinstance(item, dict)
                    and isinstance(item.get("memory_gb"), (int, float))
                    and float(item["memory_gb"]) <= float(target_memory)
                ]
                result["fits_target_memory"] = [name for name in fitting if name]
        return result
    
    def deploy(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Generate deployment configuration."""
        return _safe_call(_get_handler().generate_deploy_config, params)
    
    def estimate(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Estimate inference performance."""
        return _safe_call(_get_handler().get_inference_estimate, params)


# =============================================================================
# DOMAIN 8: BENCHMARK
# =============================================================================

class BenchmarkDomain:
    """
    Benchmark execution and history tracking.
    
    Operations:
        run(targets)        - Run benchmarks on specified targets
        targets()           - List available benchmark targets
        history()           - Get historical benchmark runs
        data()              - Load benchmark results data
        overview()          - Summarize latest benchmark results
        compare(params)     - Compare two benchmark runs (baseline vs candidate)
        compare_runs(a, b)  - Compare two benchmark runs
        available()         - Get available benchmarks with details
    """
    
    def __init__(self, parent: 'PerformanceEngine'):
        self._parent = parent
    
    def run(
        self,
        targets: List[str],
        profile: str = "minimal",
        llm_analysis: bool = True,
        dry_run: bool = False
    ) -> Dict[str, Any]:
        """
        Build or preview a benchmark run command for specified targets.

        Args:
            targets: List of targets (e.g., ["ch07", "ch11:streams"])
            profile: Profile preset: "none", "minimal", "deep_dive", or "roofline"
            llm_analysis: Whether to include LLM analysis
            dry_run: If True, return the preview command
        """
        if dry_run:
            return {
                "dry_run": True,
                "targets": targets,
                "profile": profile,
                "llm_analysis": llm_analysis,
                "command": f"aisp bench run -t {' -t '.join(targets)} --profile {profile}",
            }

        return {
            "targets": targets,
            "profile": profile,
            "note": "Use CLI or MCP run_benchmarks for subprocess execution: aisp bench run -t <target>",
        }

    def targets(self, chapter: Optional[str] = None) -> Dict[str, Any]:
        """
        List available benchmark targets.

        Args:
            chapter: Optional chapter or lab filter (e.g. "ch10", "labs/flashattention4")
        """
        result = _get_handler().list_benchmark_targets()
        if not chapter or not isinstance(result, dict):
            return result
        needle = chapter.strip().lower()
        targets_list = result.get("targets")
        if isinstance(targets_list, list):
            filtered = [
                item
                for item in targets_list
                if (
                    isinstance(item, str)
                    and (item.lower().startswith(f"{needle}:") or item.lower() == needle)
                )
                or (
                    isinstance(item, dict)
                    and str(item.get("chapter", "")).lower() == needle
                )
            ]
            out = dict(result)
            out["targets"] = filtered
            out["count"] = len(filtered)
            out["filter"] = chapter
            return out
        return result
    
    def history(self) -> Dict[str, Any]:
        """Get historical benchmark runs with trends."""
        return _get_handler().get_history_runs()

    def trends(self) -> Dict[str, Any]:
        """Get performance trends over time."""
        return _get_handler().get_performance_trends()

    def tier1_history(self) -> Dict[str, Any]:
        """Get canonical tier-1 history runs and latest-run details."""
        return _get_handler().get_tier1_history_runs()

    def tier1_trends(self) -> Dict[str, Any]:
        """Get canonical tier-1 trend data."""
        return _get_handler().get_tier1_trends()

    def tier1_target_history(self, *, key: Optional[str] = None, target: Optional[str] = None) -> Dict[str, Any]:
        """Get canonical tier-1 history for a single benchmark target."""
        return _get_handler().get_tier1_target_history(key=key, target=target)
    
    def data(self) -> Dict[str, Any]:
        """Load current benchmark results data."""
        return _get_handler().load_benchmark_data()

    def overview(self) -> Dict[str, Any]:
        """Summarize the latest benchmark results (top speedups, status counts)."""
        from core.api import handlers
        return handlers.benchmark_overview({})

    def opportunities(self, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Rank benchmark evidence by next optimization opportunity."""
        from core.api import handlers
        return handlers.benchmark_opportunities(params or {})

    def compare(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Compare two benchmark runs (baseline vs candidate)."""
        from core.api import handlers
        return handlers.benchmark_compare(params)

    def compare_runs(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Compare two benchmark runs (baseline vs candidate)."""
        from core.api import handlers
        return handlers.benchmark_compare(params)
    
    def available(self) -> Dict[str, Any]:
        """Get available benchmarks with detailed info."""
        return _get_handler().get_available_benchmarks()
    
    def speed_test(self) -> Dict[str, Any]:
        """Run quick speed tests (memory bandwidth and tensor-core GEMM)."""
        from core.diagnostics import microbench

        return {
            "memory_bandwidth": _safe_call(microbench.gpu_memory_bandwidth_test),
            "tensor_core": _safe_call(microbench.tensor_core_bench),
        }
    
    def network_test(self) -> Dict[str, Any]:
        """Run a localhost TCP loopback throughput diagnostic."""
        from core.diagnostics import microbench

        return _safe_call(microbench.network_loopback_test)


# =============================================================================
# DOMAIN 9: AI
# =============================================================================

class AIDomain:
    """
    AI/LLM-powered analysis and questions.
    
    Operations:
        ask(question)           - Ask a performance question
        explain(concept)        - Explain a concept with citations
        analyze_kernel(code)    - Analyze CUDA kernel code
        suggest_tools(query)    - Suggest tools for a task
        status()                - Check AI/LLM availability
        troubleshoot(issue)     - Diagnose common performance issues
    """
    
    def __init__(self, parent: 'PerformanceEngine'):
        self._parent = parent
    
    def ask(self, question: str, include_citations: bool = True) -> Dict[str, Any]:
        """
        Ask a performance question with optional book citations.
        
        Args:
            question: Your performance question
            include_citations: Whether to include book citations
        """
        result = {"question": question, "success": False}
        
        # Get book citations
        if include_citations:
            from core.book import get_citations

            result["citations"] = [
                asdict(citation) for citation in get_citations(question, max_results=3)
            ]
        
        # Get LLM response
        try:
            from core.llm import llm_call, is_available, PERF_EXPERT_SYSTEM
            
            if not is_available():
                result["error"] = "LLM not configured. Set OPENAI_API_KEY or ANTHROPIC_API_KEY."
                result["error_type"] = "llm_unavailable"
                return result
            
            # Build context
            context = _get_handler().get_full_system_context()
            gpu_name = context.get("gpu_info", {}).get("name", "Unknown GPU")
            context_str = f"System: {gpu_name}"
            
            prompt = f"Context: {context_str}\n\nQuestion: {question}"
            response = llm_call(prompt, system=PERF_EXPERT_SYSTEM)
            result["answer"] = response
            result["success"] = True
            
        except _EXPECTED_SAFE_CALL_EXCEPTIONS as exc:
            result.update(_error_result(exc))
        
        return result
    
    def explain(self, concept: str, include_citations: bool = True) -> Dict[str, Any]:
        """
        Explain a GPU/AI performance concept with optional book citations.

        Args:
            concept: The concept to explain (e.g., "flash-attention", "tensor parallelism")
            include_citations: Whether to include book citations in the response
        """
        if not concept or not concept.strip():
            return {"success": False, "error": "concept is required"}
        try:
            import re
            from core.book import TECHNIQUE_CHAPTERS, get_citations

            citations = get_citations(concept, max_results=3)
            if not citations:
                return {
                    "success": False,
                    "concept": concept,
                    "error": "No relevant book citations found.",
                }

            def _summary(text: str) -> str:
                sentences = re.split(r"(?<=[.!?])\s+", text.strip())
                return " ".join(sentences[:2]).strip()

            def _key_points(text: str) -> List[str]:
                bullets = re.findall(r"^(?:[-*]|\d+\.)\s+(.*)$", text, flags=re.MULTILINE)
                if bullets:
                    return [bp.strip() for bp in bullets[:5] if bp.strip()]
                summary = _summary(text)
                return [summary] if summary else []

            top_citation = citations[0]
            key_points: List[str] = []
            for citation in citations:
                key_points.extend(_key_points(citation.content))
            key_points = [kp for kp in key_points if kp]
            if not key_points:
                key_points = _key_points(top_citation.content)

            chapters = {citation.chapter for citation in citations}
            related_concepts: List[str] = []
            for technique, tech_chapters in TECHNIQUE_CHAPTERS.items():
                if technique.lower() == concept.lower():
                    continue
                if chapters.intersection(set(tech_chapters)):
                    related_concepts.append(technique)
            related_concepts = related_concepts[:6]

            citation_payload = (
                [
                    {
                        "chapter": citation.chapter,
                        "chapter_title": citation.chapter_title,
                        "section": citation.section,
                        "content": citation.content,
                        "relevance_score": citation.relevance_score,
                        "line_number": citation.line_number,
                    }
                    for citation in citations
                ]
                if include_citations
                else []
            )

            return {
                "success": True,
                "concept": concept,
                "explanation": _summary(top_citation.content),
                "key_points": key_points[:5],
                "citations": citation_payload,
                "related_concepts": related_concepts,
            }
        except _EXPECTED_SAFE_CALL_EXCEPTIONS as exc:
            return _error_result(exc, concept=concept)

    def analyze_kernel(self, code: str) -> Dict[str, Any]:
        """
        Analyze CUDA kernel code with AI.

        Args:
            code: CUDA kernel code to analyze
        """
        if not code or not code.strip():
            return {"success": False, "error": "code is required"}
        try:
            from core.llm import PERF_EXPERT_SYSTEM, is_available, llm_call

            if not is_available():
                return {
                    "success": False,
                    "error": "LLM not configured. Set OPENAI_API_KEY or ANTHROPIC_API_KEY.",
                    "error_type": "llm_unavailable",
                }
            prompt = (
                "Analyze this CUDA kernel for memory coalescing, shared-memory bank conflicts, "
                "occupancy, warp divergence, and Blackwell SM100 optimization opportunities.\n\n"
                f"```cuda\n{code}\n```"
            )
            analysis = llm_call(prompt, system=PERF_EXPERT_SYSTEM)
            return {"success": True, "analysis": analysis}
        except _EXPECTED_SAFE_CALL_EXCEPTIONS as exc:
            return _error_result(exc)
    
    def suggest_tools(
        self,
        query: str,
        llm_routing: bool = True,
        max_suggestions: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Suggest relevant tools based on user intent.

        Args:
            query: User intent (e.g., "I keep OOMing on 24GB VRAM")
            llm_routing: If True, use LLM-based routing (requires configured LLM backend)
            max_suggestions: Optional cap on the number of suggestions returned
        """
        from core.analysis.tool_router import DEFAULT_SUGGEST_RULES, suggest_tools_auto

        try:
            routing_result = suggest_tools_auto(
                query,
                llm_routing=llm_routing,
                rules=DEFAULT_SUGGEST_RULES,
                max_suggestions=max_suggestions,
            )
        except ValueError as exc:
            return {
                "query": query,
                "success": False,
                "error": str(exc),
            }

        result = {
            "query": query,
            "suggestions": routing_result.get("suggestions", []),
            "routing": routing_result.get("routing"),
            "llm_available": routing_result.get("llm_available"),
            "note": "Call suggested tools in order for best results",
            "success": True,
        }
        if routing_result.get("warning"):
            result["warning"] = routing_result["warning"]
        return result

    def troubleshoot(
        self,
        issue: str,
        symptoms: Optional[List[str]] = None,
        config: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Diagnose common performance/distributed errors."""
        try:
            from core.optimization.parallelism_planner.troubleshooting import diagnose_error

            return diagnose_error(error_message=issue, symptoms=symptoms, config=config)
        except _EXPECTED_SAFE_CALL_EXCEPTIONS as exc:
            return _error_result(exc, issue=issue)
    
    def status(self) -> Dict[str, Any]:
        """Check AI/LLM backend availability."""
        try:
            from core.llm import get_llm_status
            status = get_llm_status()
            result = {
                "llm_available": status.get("available", False),
                "provider": status.get("provider"),
                "model": status.get("model"),
                "book_available": True,
            }
            # Include warning if LLM is unavailable
            if not status.get("available", False):
                result["warning"] = status.get("warning", "LLM backend not configured")
                result["setup_required"] = status.get("setup_required", False)
            return result
        except _EXPECTED_SAFE_CALL_EXCEPTIONS as exc:
            return {
                "llm_available": False,
                "provider": None,
                "model": None,
                "book_available": True,
                "warning": f"Error checking LLM status: {exc}",
                "setup_required": True,
                **_error_result(exc),
            }


# =============================================================================
# DOMAIN 10: EXPORT
# =============================================================================

class ExportDomain:
    """
    Export reports in various formats.
    
    Operations:
        csv()           - Export benchmarks to CSV
        csv_detailed()  - Export detailed CSV with all metrics
        pdf()           - Generate PDF report
        html()          - Generate HTML report
        report(params)  - Generate custom report
    """
    
    def __init__(self, parent: 'PerformanceEngine'):
        self._parent = parent
    
    def csv(self, detailed: bool = False) -> str:
        """
        Export benchmarks to CSV.
        
        Args:
            detailed: If True, include all metrics
        """
        if detailed:
            return _get_handler().export_detailed_csv()
        return _get_handler().export_benchmarks_csv()

    def csv_detailed(self) -> str:
        """Export benchmarks to detailed CSV with all metrics."""
        return self.csv(detailed=True)
    
    def pdf(self) -> bytes:
        """Generate PDF report bytes from the current benchmark data."""
        import tempfile

        from core.analysis.reporting.generator import ReportGenerator, load_benchmark_data

        generator = ReportGenerator()
        if not generator.pdf_method:
            return b""
        data = _get_handler().load_benchmark_data()
        benchmarks = load_benchmark_data(data) if isinstance(data, dict) else []
        with tempfile.TemporaryDirectory(prefix="aisp-pdf-") as tmpdir:
            out_path = Path(tmpdir) / "report.pdf"
            generator.generate_pdf(benchmarks, str(out_path))
            return out_path.read_bytes() if out_path.exists() else b""

    def html(self) -> str:
        """Generate HTML report."""
        try:
            return _get_handler().generate_html_report()
        except AttributeError:
            return "<html><body>Report not available</body></html>"

    def report(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Generate custom report with specified parameters."""
        import base64

        fmt = str((params or {}).get("format", "html")).strip().lower()
        if fmt == "csv":
            detailed = bool((params or {}).get("detailed", False))
            return {"success": True, "format": "csv", "content": self.csv(detailed=detailed)}
        if fmt == "pdf":
            pdf_bytes = self.pdf()
            if not pdf_bytes:
                return {
                    "success": False,
                    "format": "pdf",
                    "error": "PDF backend unavailable (install reportlab or weasyprint).",
                }
            return {
                "success": True,
                "format": "pdf",
                "pdf_base64": base64.b64encode(pdf_bytes).decode("ascii"),
                "size_bytes": len(pdf_bytes),
            }
        return {"success": True, "format": "html", "content": self.html()}


class HuggingFaceDomain:
    """HuggingFace Hub search, trending, and download helpers."""

    def __init__(self, parent: 'PerformanceEngine'):
        self._parent = parent

    @staticmethod
    def _api():
        try:
            from huggingface_hub import HfApi
        except ImportError as exc:
            raise ValueError(
                "huggingface_hub is required for HuggingFace Hub operations."
            ) from exc
        return HfApi()

    def search(self, query: str = "", limit: int = 10) -> Dict[str, Any]:
        """Search models on HuggingFace Hub."""
        api = self._api()
        models = list(api.list_models(search=query or None, sort="downloads", direction=-1, limit=int(limit)))
        return {
            "success": True,
            "query": query,
            "count": len(models),
            "models": [
                {
                    "id": getattr(m, "id", None),
                    "downloads": getattr(m, "downloads", None),
                    "likes": getattr(m, "likes", None),
                    "pipeline_tag": getattr(m, "pipeline_tag", None),
                }
                for m in models
            ],
        }

    def trending(self, limit: int = 10) -> Dict[str, Any]:
        """Return trending models on HuggingFace Hub."""
        api = self._api()
        models = list(api.list_models(sort="trendingScore", direction=-1, limit=int(limit)))
        return {
            "success": True,
            "count": len(models),
            "models": [
                {
                    "id": getattr(m, "id", None),
                    "downloads": getattr(m, "downloads", None),
                    "likes": getattr(m, "likes", None),
                    "pipeline_tag": getattr(m, "pipeline_tag", None),
                }
                for m in models
            ],
        }

    def download(self, repo_id: str) -> Dict[str, Any]:
        """Download a model repository snapshot from HuggingFace Hub."""
        if not repo_id or not str(repo_id).strip():
            return {"success": False, "error": "repo_id is required"}
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise ValueError(
                "huggingface_hub is required for HuggingFace Hub downloads."
            ) from exc
        local_dir = snapshot_download(repo_id=str(repo_id).strip())
        return {"success": True, "repo_id": repo_id, "local_dir": str(local_dir)}


# =============================================================================
# MAIN ENGINE
# =============================================================================

class PerformanceEngine:
    """
    🚀 The Unified Core of AI Systems Performance
    
    This is THE single source of truth for all performance analysis.
    All interfaces (CLI, MCP, Web UI) should use this engine.
    
    UNIFIED DOMAIN MODEL: 10 clean domains with consistent naming.
    
    Domains:
        engine.gpu          GPU hardware info, topology, power, bandwidth
        engine.system       Software stack, dependencies, capabilities
        engine.profile      nsys/ncu profiling, flame graphs, HTA
        engine.analyze      Bottlenecks, pareto, scaling, memory patterns
        engine.optimize     Recommendations, ROI, techniques, compound
        engine.distributed  Parallelism planning, NCCL, FSDP
        engine.inference    vLLM config, quantization, deployment
        engine.benchmark    Run & track benchmarks, history, targets
        engine.ai           Ask questions, explain concepts, LLM analysis
        engine.export       CSV, PDF, HTML reports
    
    Usage:
        engine = get_engine()
        
        # Quick status
        engine.status()
        
        # GPU info
        engine.gpu.info()
        engine.gpu.bandwidth()
        
        # Analysis
        engine.analyze.bottlenecks()
        engine.analyze.pareto()
        
        # Optimization
        engine.optimize.recommend(model_size=70, gpus=8)
        
        # AI-powered
        engine.ai.ask("Why is my kernel slow?")
        engine.ai.explain("flash-attention")
    """
    
    # Class-level domain specification for introspection
    DOMAINS = DOMAINS
    
    def __init__(self):
        # Lazy-initialized domain instances
        self._gpu = None
        self._system = None
        self._profile = None
        self._analyze = None
        self._optimize = None
        self._distributed = None
        self._inference = None
        self._benchmark = None
        self._ai = None
        self._export = None
        self._hf = None
    
    # -------------------------------------------------------------------------
    # Domain Properties (10 clean domains)
    # -------------------------------------------------------------------------
    
    @property
    def gpu(self) -> GPUDomain:
        """GPU hardware info, topology, power, bandwidth."""
        if self._gpu is None:
            self._gpu = GPUDomain(self)
        return self._gpu
    
    @property
    def system(self) -> SystemDomain:
        """Software stack, dependencies, capabilities."""
        if self._system is None:
            self._system = SystemDomain(self)
        return self._system
    
    @property
    def profile(self) -> ProfileDomain:
        """nsys/ncu profiling, flame graphs, HTA."""
        if self._profile is None:
            self._profile = ProfileDomain(self)
        return self._profile
    
    @property
    def analyze(self) -> AnalyzeDomain:
        """Performance analysis and bottleneck detection."""
        if self._analyze is None:
            self._analyze = AnalyzeDomain(self)
        return self._analyze
    
    @property
    def optimize(self) -> OptimizeDomain:
        """Optimization recommendations and techniques."""
        if self._optimize is None:
            self._optimize = OptimizeDomain(self)
        return self._optimize
    
    @property
    def distributed(self) -> DistributedDomain:
        """Distributed training: parallelism, NCCL, FSDP."""
        if self._distributed is None:
            self._distributed = DistributedDomain(self)
        return self._distributed
    
    @property
    def inference(self) -> InferenceDomain:
        """Inference optimization: vLLM, quantization."""
        if self._inference is None:
            self._inference = InferenceDomain(self)
        return self._inference
    
    @property
    def benchmark(self) -> BenchmarkDomain:
        """Run & track benchmarks, history, targets."""
        if self._benchmark is None:
            self._benchmark = BenchmarkDomain(self)
        return self._benchmark
    
    @property
    def ai(self) -> AIDomain:
        """AI/LLM-powered analysis and questions."""
        if self._ai is None:
            self._ai = AIDomain(self)
        return self._ai
    
    @property
    def export(self) -> ExportDomain:
        """Export reports in CSV, PDF, HTML formats."""
        if self._export is None:
            self._export = ExportDomain(self)
        return self._export

    @property
    def hf(self) -> HuggingFaceDomain:
        """HuggingFace Hub search, trending, and snapshot download helpers."""
        if self._hf is None:
            self._hf = HuggingFaceDomain(self)
        return self._hf
    
    # -------------------------------------------------------------------------
    # Convenience Methods
    # -------------------------------------------------------------------------
    
    def status(self) -> Dict[str, Any]:
        """
        Quick system status check.
        
        Returns GPU info, software versions, and AI availability.
        """
        return {
            "gpu": self.gpu.info(),
            "software": self.system.software(),
            "ai": self.ai.status(),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
    
    def triage(self) -> Dict[str, Any]:
        """
        Quick triage: status + context summary.
        
        Use as a first call before other tools.
        """
        return {
            "status": self.status(),
            "context": self.system.context(),
            "next_steps": [
                "Use engine.analyze.bottlenecks() to identify issues",
                "Use engine.optimize.recommend() for optimization tips",
                "Use engine.ai.ask() for specific questions",
            ],
        }
    
    def ask(self, question: str) -> Dict[str, Any]:
        """Quick AI question (shortcut to engine.ai.ask)."""
        return self.ai.ask(question)
    
    def recommend(self, model_size: float = 7, gpus: int = 1) -> Dict[str, Any]:
        """Quick recommendations (shortcut to engine.optimize.recommend)."""
        return self.optimize.recommend(model_size, gpus)
    
    def list_domains(self) -> Dict[str, Any]:
        """List all available domains and their operations."""
        return {
            "domains": DOMAINS,
            "count": len(DOMAINS),
            "usage": "engine.<domain>.<operation>()",
        }


# =============================================================================
# SINGLETON ACCESS
# =============================================================================

_engine_instance: Optional[PerformanceEngine] = None


def get_engine() -> PerformanceEngine:
    """Get the singleton PerformanceEngine instance."""
    global _engine_instance
    if _engine_instance is None:
        _engine_instance = PerformanceEngine()
    return _engine_instance


def reset_engine() -> None:
    """Reset the singleton engine (useful for testing)."""
    global _engine_instance, _handler_instance, _analyzer_instance
    _engine_instance = None
    _handler_instance = None
    _analyzer_instance = None
