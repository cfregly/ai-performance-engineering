"""Demonstrate a ProofWright-style workflow with sampled GELU comparisons.

The memory and thread analyses are illustrative steps. Numerical comparisons
exercise concrete tensors against PyTorch's tanh GELU implementation.
"""

from __future__ import annotations

import torch
from typing import Optional, List, Tuple, Dict, Any, Callable
from dataclasses import dataclass, field
from enum import Enum

from ch20.kernel_verification_tool import gelu_reference

from core.benchmark.utils import scalar_tensor_to_float
from core.benchmark.verification_mixin import VerificationPayloadMixin
from core.harness.benchmark_harness import (
    BaseBenchmark,
    BenchmarkConfig,
    WorkloadMetadata,
)


class VerificationStatus(Enum):
    """Outcome of a simulated property analysis or numerical check."""
    PROVEN = "proven"
    REFUTED = "refuted"
    UNKNOWN = "unknown"
    SAMPLED_PASS = "sampled_pass"
    TIMEOUT = "timeout"


@dataclass
class VerificationProof:
    """Record the evidence available for a verification property."""
    property_name: str
    status: VerificationStatus
    proof_steps: List[str] = field(default_factory=list)
    counterexample: Optional[Dict[str, Any]] = None
    verification_time_ms: float = 0.0
    evidence: str = "simulation"
    sample_count: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "property": self.property_name,
            "status": self.status.value,
            "steps": len(self.proof_steps),
            "has_counterexample": self.counterexample is not None,
            "time_ms": self.verification_time_ms,
            "evidence": self.evidence,
            "sample_count": self.sample_count,
        }


@dataclass
class KernelSpec:
    """Formal specification for a CUDA kernel."""
    name: str
    preconditions: List[str]
    postconditions: List[str]
    invariants: List[str]
    memory_bounds: Dict[str, str]
    thread_safety_requirements: List[str]


class ProofWrightAgent:
    """Walk through an illustrative kernel verification workflow.
    
    In a real implementation, this would:
    1. Parse CUDA kernel source code
    2. Generate formal specifications from natural language
    3. Translate to verification conditions (VCs)
    4. Dispatch to SMT solvers (Z3, CVC5)
    5. Interpret results and generate proofs
    
    This simulation demonstrates the workflow and expected outputs.
    """
    
    def __init__(self, device: str = "cuda"):
        self.device = device
        self.proofs: List[VerificationProof] = []
        self._verification_cache: Dict[str, VerificationProof] = {}
        self._report_summary: Dict[str, int] = {
            "total_properties": 0,
            "proven": 0,
            "refuted": 0,
            "unknown": 0,
            "simulated": 0,
            "sampled_passed": 0,
        }
        self._report_proofs: List[Dict[str, Any]] = []
        self._report_payload: Dict[str, Any] = {
            "summary": self._report_summary,
            "proofs": self._report_proofs,
            "verification_complete": False,
            "formal_proof": False,
            "sampled_comparison_passed": False,
        }
    
    def _generate_spec_from_kernel(self, kernel_source: str) -> KernelSpec:
        """LLM agent generates formal spec from kernel source.
        
        In ProofWright, an LLM would analyze the kernel and produce:
        - Preconditions (what must be true before kernel runs)
        - Postconditions (what must be true after)
        - Memory access bounds
        - Thread safety requirements
        """
        # Simulate LLM-generated specification
        return KernelSpec(
            name="example_kernel",
            preconditions=[
                "input != nullptr",
                "output != nullptr",
                "size > 0",
                "blockDim.x * gridDim.x >= size",
            ],
            postconditions=[
                "forall i in [0, size): output[i] == gelu(input[i])",
                "no writes outside output[0:size]",
            ],
            invariants=[
                "tid = threadIdx.x + blockIdx.x * blockDim.x",
                "tid < size implies valid memory access",
            ],
            memory_bounds={
                "input": "[0, size * sizeof(float))",
                "output": "[0, size * sizeof(float))",
            },
            thread_safety_requirements=[
                "no shared memory bank conflicts",
                "no race conditions on output writes",
                "each thread writes unique index",
            ],
        )
    
    def verify_memory_safety(
        self,
        kernel_source: str,
        spec: KernelSpec,
    ) -> VerificationProof:
        """Outline the checks a memory-safety proof would require."""
        import time
        start = time.perf_counter()
        proof_steps = [
            "Identify memory accesses and their index ranges.",
            "Check whether the bounds guard covers each access.",
            "Check pointer alignment and integer overflow assumptions.",
        ]
        proof = VerificationProof(
            property_name="memory_safety",
            status=VerificationStatus.UNKNOWN,
            proof_steps=proof_steps,
            verification_time_ms=(time.perf_counter() - start) * 1000,
        )

        self.proofs.append(proof)
        return proof
    
    def verify_thread_safety(
        self,
        kernel_source: str,
        spec: KernelSpec,
    ) -> VerificationProof:
        """Outline the checks a thread-safety proof would require."""
        import time
        start = time.perf_counter()
        proof_steps = [
            "Identify writes that can overlap across threads.",
            "Check synchronization and barrier participation.",
            "Check for cycles in inter-thread dependencies.",
        ]
        proof = VerificationProof(
            property_name="thread_safety",
            status=VerificationStatus.UNKNOWN,
            proof_steps=proof_steps,
            verification_time_ms=(time.perf_counter() - start) * 1000,
        )

        self.proofs.append(proof)
        return proof
    
    def verify_semantic_correctness(
        self,
        kernel_fn: Callable,
        reference_fn: Callable,
        input_shapes: List[Tuple[int, ...]],
        device: str = "cuda",
    ) -> VerificationProof:
        """Compare concrete input samples against an independent reference."""
        import time
        start = time.perf_counter()
        errors = []
        test_cases_run = 0
        
        for shape in input_shapes:
            edge_cases = [
                torch.zeros(*shape, device=device),
                torch.ones(*shape, device=device),
                torch.randn(*shape, device=device),
                torch.full(shape, 1e-6, device=device),
                torch.full(shape, -1e-6, device=device),
            ]
            
            for x in edge_cases:
                test_cases_run += 1
                try:
                    kernel_out = kernel_fn(x)
                    ref_out = reference_fn(x)
                    
                    if (
                        kernel_out.shape != ref_out.shape
                        or kernel_out.device != ref_out.device
                        or kernel_out.dtype != ref_out.dtype
                    ):
                        errors.append({"shape": shape, "error": "Output shape, device, or dtype differs"})
                    elif not torch.allclose(kernel_out, ref_out, rtol=1e-3, atol=1e-3):
                        max_diff = scalar_tensor_to_float((kernel_out - ref_out).abs().max())
                        errors.append({
                            "shape": shape,
                            "input_type": "edge_case",
                            "max_diff": max_diff,
                        })
                except Exception as e:
                    errors.append({
                        "shape": shape,
                        "error": str(e),
                    })
        
        if errors:
            status = VerificationStatus.REFUTED
        elif test_cases_run:
            status = VerificationStatus.SAMPLED_PASS
        else:
            status = VerificationStatus.UNKNOWN
        proof = VerificationProof(
            property_name="semantic_correctness",
            status=status,
            proof_steps=[
                f"Compared {test_cases_run} concrete input samples.",
                f"Found {len(errors)} discrepancies.",
            ],
            counterexample=errors[0] if errors else None,
            verification_time_ms=(time.perf_counter() - start) * 1000,
            evidence="sampled",
            sample_count=test_cases_run,
        )

        self.proofs.append(proof)
        return proof
    
    def discover_edge_cases(
        self,
        kernel_source: str,
        spec: KernelSpec,
    ) -> List[Dict[str, Any]]:
        """Return illustrative edge cases for a verifier to consider."""
        discovered_cases = [
            {"name": "zero_size", "condition": "size == 0", "risk": "division by zero in mean calculation"},
            {"name": "single_element", "condition": "size == 1", "risk": "reduction edge case"},
            {"name": "non_power_of_2", "condition": "size % blockDim.x != 0", "risk": "boundary threads"},
            {"name": "max_grid", "condition": "gridDim.x == 65535", "risk": "grid dimension limits"},
            {"name": "denormal_input", "condition": "input contains denormals", "risk": "FP precision"},
            {"name": "mixed_inf_nan", "condition": "input contains inf and nan", "risk": "propagation"},
        ]
        return discovered_cases
    
    def generate_verification_report(self) -> Dict[str, Any]:
        """Generate comprehensive verification report."""
        proven = 0
        refuted = 0
        unknown = 0
        simulated = 0
        sampled_passed = 0
        sampled_results = 0
        verification_complete = bool(self.proofs)
        proof_dicts = self._report_proofs
        while len(proof_dicts) < len(self.proofs):
            proof_dicts.append(
                {
                    "property": "",
                    "status": "",
                    "steps": 0,
                    "has_counterexample": False,
                    "time_ms": 0.0,
                    "evidence": "",
                    "sample_count": 0,
                }
            )
        del proof_dicts[len(self.proofs):]

        for index, proof in enumerate(self.proofs):
            proof_payload = proof_dicts[index]
            proof_payload["property"] = proof.property_name
            proof_payload["status"] = proof.status.value
            proof_payload["steps"] = len(proof.proof_steps)
            proof_payload["has_counterexample"] = proof.counterexample is not None
            proof_payload["time_ms"] = proof.verification_time_ms
            proof_payload["evidence"] = proof.evidence
            proof_payload["sample_count"] = proof.sample_count
            if proof.evidence == "simulation":
                simulated += 1
            elif proof.evidence == "sampled":
                sampled_results += 1
            if proof.status == VerificationStatus.PROVEN:
                proven += 1
            elif proof.status == VerificationStatus.REFUTED:
                refuted += 1
                verification_complete = False
            elif proof.status == VerificationStatus.SAMPLED_PASS:
                sampled_passed += 1
                verification_complete = False
            elif proof.status == VerificationStatus.UNKNOWN:
                unknown += 1
                verification_complete = False
            else:
                verification_complete = False

        summary = self._report_summary
        summary["total_properties"] = len(self.proofs)
        summary["proven"] = proven
        summary["refuted"] = refuted
        summary["unknown"] = unknown
        summary["simulated"] = simulated
        summary["sampled_passed"] = sampled_passed
        report = self._report_payload
        report["verification_complete"] = verification_complete
        report["sampled_comparison_passed"] = sampled_results > 0 and sampled_passed == sampled_results
        return report


class OptimizedProofwrightBenchmark(VerificationPayloadMixin, BaseBenchmark):
    """Time the simulation and concrete GELU verification workflow."""

    # Timing includes generation and evaluation of the concrete samples.
    allowed_benchmark_fn_antipatterns = (
        "allocation",
        "host_transfer",
        "random_input_regeneration",
    )
    
    def __init__(self):
        super().__init__()
        self.agent: Optional[ProofWrightAgent] = None
        self.test_kernel = None
        self.reference_fn = None
        self.shape = (1024, 1024)
        self._semantic_input_shapes: List[Tuple[int, ...]] = [self.shape, (512, 512), (2048, 128)]
        self._kernel_spec: Optional[KernelSpec] = None
        self._edge_case_count: int = 0
        self._verify_input: Optional[torch.Tensor] = None
        self.output: Optional[torch.Tensor] = None
        self._workload = WorkloadMetadata(
            requests_per_iteration=1.0,
            tokens_per_iteration=float(self.shape[0] * self.shape[1]),
        )
        self._verification_report: Dict[str, Any] = {}
        self._specification_payload: Dict[str, int] = {
            "preconditions": 0,
            "postconditions": 0,
            "invariants": 0,
        }
    
    def setup(self) -> None:
        """Setup: Initialize verification agent and test functions."""
        self.agent = ProofWrightAgent(device=str(self.device))
        
        def test_gelu_kernel(x):
            # GELU with tanh approximation (common in transformers)
            return x * 0.5 * (1.0 + torch.tanh(
                0.7978845608028654 * (x + 0.044715 * x.pow(3))
            ))
        
        self.test_kernel = test_gelu_kernel
        self.reference_fn = gelu_reference
        self._verify_input = torch.arange(
            self.shape[0] * self.shape[1],
            device=self.device,
            dtype=torch.float32,
        ).reshape(self.shape)
        
        # Simulated kernel source for analysis
        self.kernel_source = '''
        __global__ void gelu_kernel(float* input, float* output, int size) {
            int tid = threadIdx.x + blockIdx.x * blockDim.x;
            if (tid < size) {
                float x = input[tid];
                float x3 = x * x * x;
                float inner = 0.7978845608f * (x + 0.044715f * x3);
                output[tid] = 0.5f * x * (1.0f + tanhf(inner));
            }
        }
        '''
        spec = self.agent._generate_spec_from_kernel(self.kernel_source)
        self._kernel_spec = spec
        self._edge_case_count = len(self.agent.discover_edge_cases(self.kernel_source, spec))
        specification = self._specification_payload
        specification["preconditions"] = len(spec.preconditions)
        specification["postconditions"] = len(spec.postconditions)
        specification["invariants"] = len(spec.invariants)
        
        torch.cuda.synchronize(self.device)
    
    def benchmark_fn(self) -> None:
        """Run the simulated analyses and sampled comparison."""
        if self.agent is None or self._kernel_spec is None:
            raise RuntimeError("setup() must initialize ProofWright verification state")
        with torch.inference_mode(), self._nvtx_range("optimized_proofwright_verify"):
            # Clear previous proofs for this iteration
            self.agent.proofs = []
            
            # Step 1: Reuse generated formal specification
            spec = self._kernel_spec
            
            self.agent.verify_memory_safety(self.kernel_source, spec)
            self.agent.verify_thread_safety(self.kernel_source, spec)
            self.agent.verify_semantic_correctness(
                self.test_kernel,
                self.reference_fn,
                input_shapes=self._semantic_input_shapes,
                device=str(self.device),
            )
            
            # Step 6: Generate report
            self._verification_report = self.agent.generate_verification_report()
            self._verification_report["discovered_edge_cases"] = self._edge_case_count
            self._verification_report["specification"] = self._specification_payload

            if self._verify_input is None:
                raise RuntimeError("setup() must initialize verification input")
            if self.test_kernel is None:
                raise RuntimeError("setup() must initialize test kernel")
            self.output = self.test_kernel(self._verify_input)[:32, :32]

    def capture_verification_payload(self) -> None:
        if self._verify_input is None or self.output is None:
            raise RuntimeError("benchmark_fn() must run before capture_verification_payload()")
        self._set_verification_payload(
            inputs={"input": self._verify_input},
            output=self.output.contiguous(),
            batch_size=int(self.shape[0]),
            parameter_count=0,
            precision_flags={
                "fp16": False,
                "bf16": False,
                "fp8": False,
                "tf32": torch.backends.cuda.matmul.allow_tf32 if torch.cuda.is_available() else False,
            },
        )
    
    def teardown(self) -> None:
        """Teardown: Clean up resources."""
        self.agent = None
        self.test_kernel = None
        self.reference_fn = None
        self._kernel_spec = None
        self._edge_case_count = 0
        torch.cuda.empty_cache()
    
    def get_config(self) -> BenchmarkConfig:
        """Return benchmark configuration."""
        return BenchmarkConfig(
            iterations=10,
            warmup=5,
        )
    
    def get_workload_metadata(self) -> Optional[WorkloadMetadata]:
        return self._workload
    
    def get_custom_metrics(self) -> Optional[dict]:
        """Return verification-specific metrics."""
        report = self._verification_report
        summary = report.get("summary", {})
        
        # Count unique property types
        proven = summary.get("proven", 0)
        refuted = summary.get("refuted", 0)
        total = summary.get("total_properties", 0)
        
        return {
            "verification_approach": "proofwright_simulation",
            "total_properties_verified": proven,
            "properties_simulated": summary.get("simulated", 0),
            "sampled_checks_passed": summary.get("sampled_passed", 0),
            "properties_proven": proven,
            "properties_refuted": refuted,
            "discovered_edge_cases": report.get("discovered_edge_cases", 0),
            "coverage_guaranteed": proven == total and total > 0,
            "memory_safety_proven": any(
                p.get("property") == "memory_safety" and p.get("status") == "proven"
                for p in report.get("proofs", [])
            ),
            "thread_safety_proven": any(
                p.get("property") == "thread_safety" and p.get("status") == "proven"
                for p in report.get("proofs", [])
            ),
            "formal_proof": False,
            "llm_assisted": False,
        }

    def validate_result(self) -> Optional[str]:
        """Validate verification results."""
        if not self._verification_report:
            return "Verification not completed"
        if not self._verification_report.get("sampled_comparison_passed", False):
            return "Sampled GELU comparisons failed"
        return None

    def finalize_iteration_metrics(self) -> None:
        error = self.validate_result()
        if error is not None:
            raise RuntimeError(error)


def get_benchmark() -> BaseBenchmark:
    """Factory function for harness discovery."""
    return OptimizedProofwrightBenchmark()


def main() -> int:
    """Run the chapter tool through the shared standalone benchmark helper."""
    if not torch.cuda.is_available():
        print("SKIPPED: CUDA required for ch20 ProofWright verification tool")
        return 3

    from core.harness.benchmark_harness import benchmark_main

    print("Memory and thread safety analysis is simulated. GELU outputs are sampled against PyTorch.")
    benchmark_main(
        get_benchmark,
        iterations=10,
        warmup=5,
        name="ch20_proofwright_verify_tool",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
