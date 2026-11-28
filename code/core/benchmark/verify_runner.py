"""Verification runner for benchmark correctness validation.

This module provides the main verification engine that executes benchmark
pairs (baseline/optimized) in verify mode to ensure correctness before
allowing performance comparison.

Key Features:
- Deterministic seed setup for reproducible execution
- Golden output caching for baseline comparison
- Fresh-input and jitter checks to detect hardcoding/caching
- Workload invariant enforcement
"""

from __future__ import annotations

import json
import math
import os
import pickle
import subprocess
import tempfile
import time
import traceback
import warnings
from collections.abc import Collection, Mapping
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import torch

from core.harness.backend_policy import apply_backend_policy, normalize_backend_policy, restore_backend_policy
from core.benchmark.evaluation_provenance import (
    EvaluationProvenance,
    finalize_evaluation,
    start_evaluation,
)
from core.benchmark.verification import (
    ComparisonDetails,
    EnforcementPhase,
    InputSignature,
    OutputToleranceMap,
    PrecisionFlags,
    SignatureEquivalenceSpec,
    QuarantineReason,
    ToleranceSpec,
    VerifyResult,
    coerce_input_signature,
    compare_workload_metrics,
    detect_seed_mutation,
    get_enforcement_phase,
    get_signature_equivalence_spec,
    get_output_tolerance,
    get_output_tolerances,
    hash_verification_inputs,
    normalize_verification_inputs,
    is_verification_enabled,
    get_tolerance_for_dtype,
    normalize_output_tolerances,
    output_tolerances_from_dict,
    output_tolerances_to_dict,
    resolve_global_output_tolerance,
    resolve_output_tolerances,
    select_jitter_dimension,
    signature_cache_key,
    signature_workload_dict,
    set_deterministic_seeds,
    tensor_sha256 as _hash_tensor,
    verification_input_seed,
)
from core.benchmark.quarantine import (
    QuarantineManager,
    check_benchmark_compliance,
    detect_skip_flags,
)
from core.harness.validity_checks import (
    check_input_output_aliasing,
    get_tensor_addresses,
    DistributedVerifyResult,
    gather_rank_outputs,
    verify_distributed_outputs,
    check_rank_execution,
    GraphCaptureCheatDetector,
    check_graph_capture_integrity,
)


# Default golden output cache directory
DEFAULT_CACHE_DIR = Path("artifacts/verify_cache/golden_outputs")


def _detect_git_cache_salt() -> str:
    """Generate a cache salt tied to the current repo state.
    
    Using the git HEAD hash prevents stale golden outputs from being reused
    across code changes while keeping cache keys stable within a commit.
    """
    try:
        head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
        if head:
            return head[:12]
    except (
        FileNotFoundError,
        PermissionError,
        subprocess.CalledProcessError,
        subprocess.SubprocessError,
        UnicodeDecodeError,
    ):
        return "nogit"
    return "nogit"


def _checksum_output_tensors(outputs: Mapping[str, torch.Tensor]) -> str:
    """Hash the raw bytes of each named output in a stable order."""
    return "-".join(_hash_tensor(outputs[name])[:16] for name in sorted(outputs))


def _supports_expected_zero_output(tensor: torch.Tensor) -> bool:
    """Return whether an exact-zero contract is meaningful for this dtype."""
    if tensor.is_floating_point() or tensor.dtype == torch.bool:
        return True
    if tensor.is_complex() or tensor.is_quantized:
        return False
    try:
        torch.iinfo(tensor.dtype)
    except TypeError:
        return False
    return True


@dataclass
class GoldenOutput:
    """Cached baseline output for verification comparison.
    
    Stores the output tensor(s) from a baseline benchmark execution,
    along with metadata about the execution context.
    """
    signature_hash: str
    signature: Optional[Dict[str, Any]]
    outputs: Dict[str, torch.Tensor]  # Named outputs
    workload_metrics: Dict[str, float]
    checksum: str
    created_at: datetime
    seed: int
    tolerance: Optional["ToleranceSpec"] = None
    output_tolerances: Optional[OutputToleranceMap] = None
    input_hashes: Optional[Dict[str, str]] = None
    native_input_hashes: Optional[Dict[str, str]] = None
    native_capture_receipt: Optional[Dict[str, Any]] = None
    expected_zero_outputs: Tuple[str, ...] = ()
    
    def compute_checksum(self) -> str:
        """Compute checksum of outputs for integrity verification."""
        return _checksum_output_tensors(self.outputs)


class GoldenOutputCacheError(RuntimeError):
    """Raised when a saved verification baseline cannot be read or validated."""


class GoldenOutputCache:
    """Manages cached golden outputs from baseline benchmark runs.
    
    Golden outputs are keyed by input signature hash and used for
    verifying that optimized benchmarks produce equivalent results.
    """
    
    def __init__(self, cache_dir: Optional[Union[Path, str]] = None, cache_salt: Optional[str] = None):
        """Initialize the golden output cache.
        
        Args:
            cache_dir: Directory for storing cached outputs.
                      Defaults to artifacts/verify_cache/golden_outputs
            cache_salt: Optional salt to incorporate into cache keys (defaults to git HEAD)
        """
        if cache_dir is None:
            self.cache_dir = DEFAULT_CACHE_DIR
        else:
            self.cache_dir = Path(cache_dir) if isinstance(cache_dir, str) else cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_salt = cache_salt or _detect_git_cache_salt()
    
    def _get_cache_path(self, signature_hash: str) -> Path:
        """Get the path to the cache file for a signature hash."""
        return self.cache_dir / f"{signature_hash}-{self.cache_salt}.pkl"
    
    def has(self, signature_hash: str) -> bool:
        """Check if a golden output exists for the given signature."""
        return self._get_cache_path(signature_hash).exists()
    
    def get(self, signature_hash: str) -> Optional[GoldenOutput]:
        """Retrieve a cached golden output.
        
        Args:
            signature_hash: Hash of the input signature
            
        Returns:
            GoldenOutput if found, None otherwise
        """
        path = self._get_cache_path(signature_hash)
        try:
            with open(path, "rb") as f:
                data = pickle.load(f)
        except FileNotFoundError:
            return None
        except Exception as exc:
            raise GoldenOutputCacheError(f"Could not read golden output {path}: {exc}") from exc
        try:
            outputs: Dict[str, torch.Tensor] = {}
            raw_outputs = data["outputs"]
            if not isinstance(raw_outputs, dict):
                raise TypeError("Golden output cache 'outputs' must be a dict")
            for name, value in raw_outputs.items():
                if not isinstance(value, torch.Tensor):
                    raise TypeError(
                        f"Golden output cache entry '{name}' must be a torch.Tensor, got {type(value)}"
                    )
                outputs[name] = value
            for field_name in ("input_hashes", "native_input_hashes"):
                hashes = data.get(field_name)
                if hashes is not None and (
                    not isinstance(hashes, dict)
                    or not all(isinstance(name, str) and isinstance(digest, str) for name, digest in hashes.items())
                ):
                    raise TypeError(f"Golden output cache {field_name} must be a string dictionary")
            native_capture_receipt = data.get("native_capture_receipt")
            if native_capture_receipt is not None and not isinstance(native_capture_receipt, dict):
                raise TypeError("Golden output cache native_capture_receipt must be a dictionary")
            expected_zero_outputs = data.get("expected_zero_outputs", ())
            if not isinstance(expected_zero_outputs, (list, tuple)) or not all(
                isinstance(name, str) and name
                for name in expected_zero_outputs
            ):
                raise TypeError(
                    "Golden output cache expected_zero_outputs must be a list of names"
                )
            golden = GoldenOutput(
                signature_hash=data["signature_hash"],
                signature=data.get("signature"),
                outputs=outputs,
                workload_metrics=data["workload_metrics"],
                checksum=data["checksum"],
                created_at=datetime.fromisoformat(data["created_at"]),
                seed=data["seed"],
                tolerance=self._load_tolerance(data),
                output_tolerances=output_tolerances_from_dict(
                    data.get("output_tolerances"),
                    source="golden output cache output_tolerances",
                ),
                input_hashes=data.get("input_hashes"),
                native_input_hashes=data.get("native_input_hashes"),
                native_capture_receipt=native_capture_receipt,
                expected_zero_outputs=tuple(expected_zero_outputs),
            )
            if golden.signature_hash != signature_hash or golden.checksum != golden.compute_checksum():
                raise ValueError("Golden output signature key or checksum does not match")
            return golden
        except Exception as exc:
            raise GoldenOutputCacheError(f"Invalid golden output {path}: {exc}") from exc
    
    def put(self, golden: GoldenOutput) -> None:
        """Store a golden output in the cache.
        
        Args:
            golden: The GoldenOutput to cache
        """
        path = self._get_cache_path(golden.signature_hash)
        data = {
            "signature_hash": golden.signature_hash,
            "signature": golden.signature,
            # Store CPU tensors directly (bf16-safe; avoids numpy conversion failures).
            "outputs": {k: v.detach().cpu().contiguous() for k, v in golden.outputs.items()},
            "workload_metrics": golden.workload_metrics,
            "checksum": golden.checksum,
            "created_at": golden.created_at.isoformat(),
            "seed": golden.seed,
            "cache_salt": self.cache_salt,
            "tolerance": self._dump_tolerance(golden.tolerance),
            "output_tolerances": output_tolerances_to_dict(golden.output_tolerances),
            "input_hashes": golden.input_hashes,
            "native_input_hashes": golden.native_input_hashes,
            "native_capture_receipt": golden.native_capture_receipt,
            "expected_zero_outputs": list(golden.expected_zero_outputs),
        }
        temporary_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
                temporary_path = Path(f.name)
                pickle.dump(data, f)
            temporary_path.replace(path)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
    
    def invalidate(self, signature_hash: str) -> bool:
        """Invalidate (delete) a cached golden output.
        
        Args:
            signature_hash: Hash of the input signature
            
        Returns:
            True if cache was deleted, False if it didn't exist
        """
        path = self._get_cache_path(signature_hash)
        if path.exists():
            path.unlink()
            return True
        return False
    
    def clear_all(self) -> int:
        """Clear all cached golden outputs.
        
        Returns:
            Number of cache entries cleared
        """
        count = 0
        for path in self.cache_dir.glob("*.pkl"):
            path.unlink()
            count += 1
        return count

    @staticmethod
    def _dump_tolerance(tolerance: Optional["ToleranceSpec"]) -> Optional[Dict[str, Any]]:
        """Convert tolerance to a JSON/pickle-friendly dict."""
        if tolerance is None:
            return None
        return {
            "rtol": tolerance.rtol,
            "atol": tolerance.atol,
            "justification": getattr(tolerance, "justification", None),
            "has_comparator": tolerance.comparator_fn is not None,
        }

    @staticmethod
    def _load_tolerance(data: Dict[str, Any]) -> Optional["ToleranceSpec"]:
        """Rehydrate tolerance from cached dict (ignores comparator functions)."""
        tol_dict = data.get("tolerance")
        if not tol_dict:
            return None
        tol = ToleranceSpec(
            rtol=tol_dict.get("rtol"),
            atol=tol_dict.get("atol"),
            justification=tol_dict.get("justification"),
            comparator_fn=None,
        )
        # Preserve knowledge that a comparator existed so callers can fail fast.
        setattr(tol, "_cached_has_comparator", bool(tol_dict.get("has_comparator")))
        return tol


@dataclass
class VerifyConfig:
    """Configuration for verification runs."""
    seed: int = 42
    tolerance_override: Optional[ToleranceSpec] = None
    skip_jitter_check: bool = False
    skip_fresh_input_check: bool = False
    skip_timing_validation: bool = False  # Skip warmup/iteration count validation
    skip_output_validation: bool = False  # Skip output tensor comparison
    skip_workload_check: bool = False  # Skip workload invariant enforcement
    workload_tolerance: float = 0.01  # 1% tolerance for workload metrics
    verbose: bool = False
    force_recache: bool = False  # Retained for callers. Baselines always run fresh.


@dataclass(frozen=True)
class _OutputToleranceSnapshot:
    """Tolerance metadata captured before benchmark teardown."""

    value: Optional[ToleranceSpec]
    output_tolerances: Optional[OutputToleranceMap]
    error: Optional[str]


@dataclass
class TimingConfig:
    """Timing configuration extracted from a benchmark or harness config.
    
    Used to validate that baseline and optimized benchmarks use identical
    timing parameters, preventing timing manipulation attacks.
    """
    warmup_iterations: Optional[int] = None
    measurement_iterations: Optional[int] = None
    min_run_time_ms: Optional[float] = None
    
    @classmethod
    def from_benchmark(cls, benchmark: Any) -> "TimingConfig":
        """Extract timing config from a benchmark instance.
        
        Checks for timing config in multiple places:
        1. benchmark.config (if BenchmarkConfig is used)
        2. benchmark attributes
        3. get_config() method
        """
        warmup = None
        iterations = None
        min_run_time = None
        
        # Try to get from benchmark.config
        config = getattr(benchmark, "config", None)
        if config:
            warmup = getattr(config, "warmup", None) or getattr(config, "warmup_iterations", None)
            iterations = getattr(config, "iterations", None)
            min_run_time = getattr(config, "min_run_time_ms", None)
        
        # Try to get from benchmark attributes directly
        if warmup is None:
            warmup = getattr(benchmark, "warmup_iterations", None) or getattr(benchmark, "warmup", None)
        if iterations is None:
            iterations = getattr(benchmark, "iterations", None)
        if min_run_time is None:
            min_run_time = getattr(benchmark, "min_run_time_ms", None)
        
        # Try to get from get_config() method
        if hasattr(benchmark, "get_config") and callable(benchmark.get_config):
            try:
                cfg = benchmark.get_config()
                if isinstance(cfg, dict):
                    if warmup is None:
                        warmup = cfg.get("warmup") or cfg.get("warmup_iterations")
                    if iterations is None:
                        iterations = cfg.get("iterations")
                    if min_run_time is None:
                        min_run_time = cfg.get("min_run_time_ms")
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                warnings.warn(
                    f"Failed to inspect {benchmark.__class__.__name__}.get_config() for verification timing: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
        
        return cls(
            warmup_iterations=warmup,
            measurement_iterations=iterations,
            min_run_time_ms=min_run_time,
        )
    
    def matches(self, other: "TimingConfig") -> Tuple[bool, Optional[str]]:
        """Check if two timing configs match.
        
        Returns:
            Tuple of (matches, mismatch_description)
        """
        mismatches = []
        
        # Only compare values that are set in BOTH configs
        if self.warmup_iterations is not None and other.warmup_iterations is not None:
            if self.warmup_iterations != other.warmup_iterations:
                mismatches.append(
                    f"warmup_iterations: {self.warmup_iterations} vs {other.warmup_iterations}"
                )
        
        if self.measurement_iterations is not None and other.measurement_iterations is not None:
            if self.measurement_iterations != other.measurement_iterations:
                mismatches.append(
                    f"measurement_iterations: {self.measurement_iterations} vs {other.measurement_iterations}"
                )
        
        if self.min_run_time_ms is not None and other.min_run_time_ms is not None:
            if abs(self.min_run_time_ms - other.min_run_time_ms) > 0.001:
                mismatches.append(
                    f"min_run_time_ms: {self.min_run_time_ms} vs {other.min_run_time_ms}"
                )
        
        if mismatches:
            return False, "; ".join(mismatches)
        return True, None
    

class VerifyRunner:
    """Main verification engine for benchmark correctness validation.
    
    Executes benchmark pairs (baseline/optimized) with deterministic seeds
    and verifies that outputs match within tolerance. Implements anti-reward-hacking
    checks including fresh-input and jitter verification.
    
    Usage:
        runner = VerifyRunner()
        
        # Verify a benchmark pair
        result = runner.verify_pair(baseline_benchmark, optimized_benchmark)
        
        if not result.passed:
            print(f"Verification failed: {result.reason}")
    """
    
    def __init__(
        self,
        cache_dir: Optional[Union[Path, str]] = None,
        quarantine_manager: Optional[QuarantineManager] = None,
        *,
        persist_golden: bool | None = None,
    ):
        """Initialize the verification runner.
        
        Args:
            cache_dir: Directory for optional saved baseline outputs
            quarantine_manager: Manager for quarantine records
            persist_golden: Save outputs for inspection. Defaults to true only
                when the caller provides a cache directory.
        """
        cache_path = Path(cache_dir) if isinstance(cache_dir, str) else cache_dir
        self.cache = GoldenOutputCache(cache_path)
        self._persist_golden = (cache_dir is not None) if persist_golden is None else persist_golden
        self.quarantine = quarantine_manager or QuarantineManager()
        self._last_baseline_signature: Optional[InputSignature] = None
        self._last_baseline_cache_key: Optional[str] = None
        self._last_baseline_equivalence: Optional[SignatureEquivalenceSpec] = None
        self._last_baseline_golden: Optional[GoldenOutput] = None
        self._last_evaluation_provenance: Optional[EvaluationProvenance] = None

    @staticmethod
    def get_measured_native_capture(
        benchmark: Any,
        outputs: torch.Tensor | Mapping[str, torch.Tensor],
        raw_times_ms: Optional[List[float]],
    ) -> tuple[Optional[Dict[str, str]], Optional[Dict[str, Any]]]:
        """Validate measured-invocation custody for an opted-in native binary."""
        capture_spec = getattr(benchmark, "capture_spec", None)
        if capture_spec is None:
            return None, None

        getter = getattr(benchmark, "get_native_capture_receipt", None)
        if not callable(getter):
            raise RuntimeError("Opted-in native benchmark does not expose a capture receipt")
        receipt = getter()
        if not isinstance(receipt, dict):
            raise RuntimeError("Opted-in native benchmark did not produce a capture receipt")
        if (
            receipt.get("protocol") != "fresh_perf_full_output_v1"
            or receipt.get("protocol_version") != capture_spec.protocol_version
        ):
            raise RuntimeError(f"Unsupported native capture protocol: {receipt.get('protocol')!r}")
        if receipt.get("provenance") != "measured_invocation" or receipt.get("measured_invocation") is not True:
            raise RuntimeError(
                "Verification requires full native outputs from the measured invocation. "
                f"Received provenance={receipt.get('provenance')!r}"
            )
        if receipt.get("build_mode") != "perf":
            raise RuntimeError("Native verification requires the performance build")
        binary_digest = receipt.get("binary_sha256")
        if (
            not isinstance(binary_digest, str)
            or len(binary_digest) != 64
            or any(char not in "0123456789abcdef" for char in binary_digest)
        ):
            raise RuntimeError("Native capture receipt has an invalid performance-binary SHA-256")
        reported_time_ms = receipt.get("reported_time_ms")
        if (
            isinstance(reported_time_ms, bool)
            or not isinstance(reported_time_ms, (int, float))
            or not math.isfinite(reported_time_ms)
            or reported_time_ms <= 0
        ):
            raise RuntimeError("Native capture receipt has no positive measured invocation time")
        if (
            not raw_times_ms
            or receipt.get("measured_times_ms") != raw_times_ms
            or reported_time_ms != raw_times_ms[-1]
        ):
            raise RuntimeError("Native capture receipt does not match the reported timing samples")

        tensor_records = receipt.get("tensors")
        if not isinstance(tensor_records, list):
            raise RuntimeError("Native capture receipt has no tensor records")
        records_by_key: Dict[tuple[str, str], Dict[str, Any]] = {}
        for record in tensor_records:
            if not isinstance(record, dict):
                raise RuntimeError("Native capture tensor record must be a dictionary")
            role = record.get("role")
            name = record.get("name")
            if role not in {"input", "output"} or not isinstance(name, str):
                raise RuntimeError(f"Invalid native capture tensor identity: {record!r}")
            key = (role, name)
            if key in records_by_key:
                raise RuntimeError(f"Duplicate native capture tensor receipt: {key!r}")
            records_by_key[key] = record

        expected_records: Dict[tuple[str, str], Any] = {}
        for role, specs in (("input", capture_spec.inputs), ("output", capture_spec.outputs)):
            for tensor_spec in specs:
                expected_records[(role, tensor_spec.name)] = tensor_spec
        if set(records_by_key) != set(expected_records):
            missing = sorted(set(expected_records) - set(records_by_key))
            extra = sorted(set(records_by_key) - set(expected_records))
            raise RuntimeError(
                f"Native capture receipt tensor set mismatch: missing={missing}, extra={extra}"
            )

        input_hashes: Dict[str, str] = {}
        role_bytes = {"input": 0, "output": 0}
        for (role, name), tensor_spec in expected_records.items():
            record = records_by_key[(role, name)]
            expected_shape = [int(dim) for dim in tensor_spec.shape]
            if record.get("dtype") != tensor_spec.dtype or record.get("shape") != expected_shape:
                raise RuntimeError(f"Native capture receipt changed {role} tensor {name!r} metadata")
            byte_count = record.get("bytes")
            if byte_count != tensor_spec.byte_count:
                raise RuntimeError(
                    f"Native capture receipt changed {role} tensor {name!r} byte count: "
                    f"{byte_count!r} != {tensor_spec.byte_count}"
                )
            digest = record.get("sha256")
            if (
                not isinstance(digest, str)
                or len(digest) != 64
                or any(char not in "0123456789abcdef" for char in digest)
            ):
                raise RuntimeError(f"Native capture receipt has an invalid hash for {role} tensor {name!r}")
            role_bytes[role] += tensor_spec.byte_count
            if role == "input":
                input_hashes[name] = digest

        if receipt.get("input_bytes") != role_bytes["input"]:
            raise RuntimeError("Native capture receipt input byte total does not match tensor records")
        if receipt.get("output_bytes") != role_bytes["output"]:
            raise RuntimeError("Native capture receipt output byte total does not match tensor records")

        output_names = {spec.name for spec in capture_spec.outputs}
        named_outputs = {"output": outputs} if isinstance(outputs, torch.Tensor) else dict(outputs)
        if len(output_names) == 1 and set(named_outputs) == {"output"}:
            named_outputs = {next(iter(output_names)): named_outputs["output"]}
        if set(named_outputs) != output_names:
            raise RuntimeError("Native verification outputs do not match the captured tensor names")
        for spec in capture_spec.outputs:
            tensor = named_outputs[spec.name]
            if (
                tensor.dtype != spec.torch_dtype
                or tuple(tensor.shape) != spec.shape
                or _hash_tensor(tensor) != records_by_key[("output", spec.name)]["sha256"]
            ):
                raise RuntimeError(f"Native verification output {spec.name!r} does not match its capture")

        # Keep an independent snapshot for the baseline and for JSON reporting.
        receipt_snapshot = json.loads(json.dumps(receipt, sort_keys=True))
        return input_hashes, receipt_snapshot

    @staticmethod
    def require_matching_native_inputs(
        baseline: Optional[Dict[str, Any]],
        optimized: Optional[Dict[str, Any]],
    ) -> None:
        """Check equivalent tensor identities and bytes across validated receipts."""
        if baseline is None and optimized is None:
            return
        if baseline is None or optimized is None:
            raise RuntimeError("Native full-output capture is missing from one arm")
        if baseline.get("timed_repeats") != optimized.get("timed_repeats"):
            raise RuntimeError("Native arms report different timed repeat counts")
        baseline_inputs = {tensor["name"]: tensor for tensor in baseline["tensors"] if tensor["role"] == "input"}
        optimized_inputs = {tensor["name"]: tensor for tensor in optimized["tensors"] if tensor["role"] == "input"}
        if baseline_inputs != optimized_inputs:
            raise RuntimeError("The native input bytes do not match exactly or their tensor metadata differs")
    
    def _extract_output(self, benchmark: Any) -> Dict[str, torch.Tensor]:
        """Extract output tensor from benchmark using ONLY get_verify_output().
        
        STRICT: No fallbacks, no auto-detection. Every benchmark MUST implement
        get_verify_output() explicitly.
        
        Args:
            benchmark: The benchmark instance
            
        Returns:
            Dict mapping output names to tensors
            
        Raises:
            NotImplementedError: If benchmark doesn't implement get_verify_output()
            ValueError: If get_verify_output() returns invalid type
        """
        # STRICT: Only use get_verify_output() - no fallbacks
        if not hasattr(benchmark, "get_verify_output"):
            raise NotImplementedError(
                f"{benchmark.__class__.__name__} must implement get_verify_output(). "
                "No fallbacks or auto-detection allowed."
            )
        
        if not callable(benchmark.get_verify_output):
            raise TypeError(
                f"{benchmark.__class__.__name__}.get_verify_output must be a method, "
                f"got {type(benchmark.get_verify_output)}"
            )
        
        # Call get_verify_output() - let NotImplementedError propagate
        out = benchmark.get_verify_output()
        
        # Validate return type
        if out is None:
            raise ValueError(
                f"{benchmark.__class__.__name__}.get_verify_output() returned None. "
                "Must return a tensor or dict of tensors. "
                "Surface the real output (or a representative slice); verification cannot be skipped."
            )
        
        outputs: Dict[str, torch.Tensor] = {}
        
        if isinstance(out, torch.Tensor):
            outputs["output"] = out.detach().clone()
        elif isinstance(out, dict):
            for k, v in out.items():
                if not isinstance(k, str) or not k:
                    raise TypeError(
                        f"{benchmark.__class__.__name__}.get_verify_output() dictionary "
                        "keys must be non-empty strings"
                    )
                if not isinstance(v, torch.Tensor):
                    raise TypeError(
                        f"{benchmark.__class__.__name__}.get_verify_output()[{k!r}] "
                        f"must be a torch.Tensor, got {type(v)}"
                    )
                outputs[k] = v.detach().clone()
            if not outputs:
                raise ValueError(
                    f"{benchmark.__class__.__name__}.get_verify_output() returned dict "
                    "with no tensor values."
                )
        else:
            raise TypeError(
                f"{benchmark.__class__.__name__}.get_verify_output() must return "
                f"torch.Tensor or Dict[str, torch.Tensor], got {type(out)}"
            )
        
        return outputs

    @staticmethod
    def _expected_zero_outputs(
        benchmark: Any,
        outputs: Mapping[str, torch.Tensor],
    ) -> Tuple[str, ...]:
        """Validate an explicit contract for outputs whose correct value is all zero."""
        declared = getattr(benchmark, "verification_expected_zero_outputs", ())
        if not isinstance(declared, tuple):
            raise TypeError(
                "verification_expected_zero_outputs must be a tuple of output names"
            )
        if not all(isinstance(name, str) and name for name in declared):
            raise TypeError(
                "verification_expected_zero_outputs must contain nonempty string names"
            )

        if len(set(declared)) != len(declared):
            raise ValueError(
                "verification_expected_zero_outputs must not contain duplicate names"
            )

        names = tuple(sorted(declared))
        unknown = sorted(set(names) - set(outputs))
        if unknown:
            raise ValueError(
                "verification_expected_zero_outputs names missing from measured outputs: "
                f"{unknown}"
            )
        for name in names:
            tensor = outputs[name]
            if not _supports_expected_zero_output(tensor):
                raise TypeError(
                    f"Expected-zero output {name!r} must be a floating-point, "
                    "integer, or bool tensor"
                )
            if tensor.numel() == 0 or bool(torch.count_nonzero(tensor)):
                raise ValueError(
                    f"Expected-zero output {name!r} contains nonzero values or is empty"
                )
        return names

    def _extract_output_for_aliasing(self, benchmark: Any) -> Dict[str, torch.Tensor]:
        """Extract output tensors WITHOUT cloning for aliasing detection.

        Aliasing checks rely on pointer equality (`tensor.data_ptr()`), so this
        method must not detach/clone outputs.
        """
        # Prefer direct access to VerificationPayloadMixin storage when available.
        payload = getattr(benchmark, "_verification_payload", None)
        if payload is not None:
            payload_out = getattr(payload, "output", None)
            if isinstance(payload_out, torch.Tensor):
                return {"output": payload_out}

        if not hasattr(benchmark, "get_verify_output"):
            raise NotImplementedError(
                f"{benchmark.__class__.__name__} must implement get_verify_output(). "
                "No fallbacks or auto-detection allowed."
            )
        if not callable(benchmark.get_verify_output):
            raise TypeError(
                f"{benchmark.__class__.__name__}.get_verify_output must be a method, "
                f"got {type(benchmark.get_verify_output)}"
            )

        out = benchmark.get_verify_output()
        if out is None:
            raise ValueError(
                f"{benchmark.__class__.__name__}.get_verify_output() returned None; "
                "cannot perform aliasing detection."
            )

        outputs: Dict[str, torch.Tensor] = {}
        if isinstance(out, torch.Tensor):
            outputs["output"] = out
        elif isinstance(out, dict):
            for name, tensor in out.items():
                if isinstance(tensor, torch.Tensor):
                    outputs[name] = tensor
            if not outputs:
                raise ValueError(
                    f"{benchmark.__class__.__name__}.get_verify_output() returned dict "
                    "with no tensor values."
                )
        else:
            raise TypeError(
                f"{benchmark.__class__.__name__}.get_verify_output() must return "
                f"torch.Tensor or Dict[str, torch.Tensor], got {type(out)}"
            )

        return outputs
    
    def _extract_inputs(self, benchmark: Any) -> Dict[str, torch.Tensor]:
        """Extract input tensors from a benchmark.
        
        Requires benchmarks to implement get_verify_inputs() explicitly to
        avoid auto-detected fallbacks.
        """
        if not hasattr(benchmark, "get_verify_inputs") or not callable(getattr(benchmark, "get_verify_inputs")):
            raise NotImplementedError(
                f"{benchmark.__class__.__name__} must implement get_verify_inputs() for aliasing checks"
            )
        
        return normalize_verification_inputs(benchmark.get_verify_inputs())
    
    def _check_input_output_aliasing(
        self,
        benchmark: Any,
    ) -> Tuple[bool, Optional[str]]:
        """Check if any output tensor aliases an input tensor.
        
        This detects the "pre-filled output" cheat where the output buffer
        already contains the result before benchmark_fn() runs.
        
        Args:
            benchmark: The benchmark instance
            
        Returns:
            Tuple of (no_aliasing, error_message_if_aliasing)
        """
        inputs = self._extract_inputs(benchmark)
        outputs = self._extract_output_for_aliasing(benchmark)
        
        # Use the check from validity_checks module
        no_aliasing, error_msg = check_input_output_aliasing(inputs, outputs)
        return no_aliasing, error_msg
    
    def _extract_signature(self, benchmark: Any) -> Optional[InputSignature]:
        """Extract input signature from a benchmark.
        
        Args:
            benchmark: The benchmark instance
            
        Returns:
            InputSignature if extractable, None otherwise
        """
        if not hasattr(benchmark, "get_input_signature") or not callable(getattr(benchmark, "get_input_signature")):
            raise NotImplementedError(
                f"{benchmark.__class__.__name__} must implement get_input_signature()"
            )
        
        sig_dict = benchmark.get_input_signature()
        if sig_dict is None:
            raise ValueError(f"{benchmark.__class__.__name__}.get_input_signature() returned None")
        
        return coerce_input_signature(sig_dict)
    
    def _extract_workload_metrics(self, benchmark: Any) -> Dict[str, float]:
        """Extract workload metrics from a benchmark.
        
        Args:
            benchmark: The benchmark instance
            
        Returns:
            Dict of workload metrics (bytes/tokens/ops per iteration)
        """
        metrics: Dict[str, float] = {}

        get_workload = getattr(benchmark, "get_workload_metadata", None)
        if not callable(get_workload):
            return metrics

        metadata = get_workload()
        if metadata is None:
            return metrics

        requests_per_iteration = getattr(metadata, "requests_per_iteration", None)
        if requests_per_iteration is not None:
            metrics["requests_per_iteration"] = float(requests_per_iteration)

        tokens_per_iteration = getattr(metadata, "tokens_per_iteration", None)
        if tokens_per_iteration is not None:
            metrics["tokens_per_iteration"] = float(tokens_per_iteration)

        samples_per_iteration = getattr(metadata, "samples_per_iteration", None)
        if samples_per_iteration is not None:
            metrics["samples_per_iteration"] = float(samples_per_iteration)

        bytes_per_iteration = getattr(metadata, "bytes_per_iteration", None)
        if bytes_per_iteration is not None:
            metrics["bytes_per_iteration"] = float(bytes_per_iteration)

        custom_units_per_iteration = getattr(metadata, "custom_units_per_iteration", None)
        if custom_units_per_iteration is not None:
            metrics["custom_units_per_iteration"] = float(custom_units_per_iteration)

        return metrics
    
    def _compare_outputs(
        self,
        expected: Dict[str, torch.Tensor],
        actual: Dict[str, torch.Tensor],
        tolerance: Optional[ToleranceSpec] = None,
        output_tolerances: Optional[OutputToleranceMap] = None,
        require_discriminating_tolerance: bool = False,
        expected_zero_outputs: Collection[str] = (),
    ) -> ComparisonDetails:
        """Compare expected and actual outputs.
        
        Args:
            expected: Expected output tensors (from baseline)
            actual: Actual output tensors (from optimized)
            tolerance: Optional global tolerance override
            output_tolerances: Optional exact-keyed per-output tolerances
            require_discriminating_tolerance: Reject tolerances that admit scaled or erased output
            expected_zero_outputs: Names explicitly declared to have an exact all-zero result
            
        Returns:
            ComparisonDetails with comparison results
        """
        expected_names = set(expected)
        actual_names = set(actual)
        expected_zero_names = set(expected_zero_outputs)
        unknown_expected_zero_names = expected_zero_names - expected_names
        if unknown_expected_zero_names:
            raise ValueError(
                "expected_zero_outputs names missing from expected outputs: "
                f"{sorted(unknown_expected_zero_names)}"
            )
        if output_tolerances is not None:
            tolerance_names = set(output_tolerances)
            if tolerance_names != expected_names or tolerance_names != actual_names:
                raise ValueError(
                    "output_tolerances must exactly cover baseline and optimized output keys"
                )

        def _details(**kwargs: Any) -> ComparisonDetails:
            return ComparisonDetails(
                output_tolerances=(
                    dict(output_tolerances) if output_tolerances is not None else None
                ),
                **kwargs,
            )

        if expected_names != actual_names:
            return _details(
                passed=False,
                max_diff=None,
                location=None,
            )
        
        max_diff_overall = 0.0
        worst_location: Optional[Tuple[int, ...]] = None
        worst_expected: Optional[float] = None
        worst_actual: Optional[float] = None
        
        for name in expected.keys():
            exp_tensor = expected[name]
            act_tensor = actual[name]
            
            # Ensure tensors are on the same device for comparison
            if exp_tensor.device != act_tensor.device:
                # Move to actual tensor's device (typically GPU during verification)
                exp_tensor = exp_tensor.to(act_tensor.device)
            
            # Check shapes match
            if exp_tensor.shape != act_tensor.shape:
                return _details(
                    passed=False,
                    max_diff=float('inf'),
                    location=None,
                )
            
            # Get tolerance for dtype
            if output_tolerances is not None:
                per_output = output_tolerances[name]
                tol = ToleranceSpec(rtol=per_output[0], atol=per_output[1])
            else:
                tol = tolerance or get_tolerance_for_dtype(exp_tensor.dtype)
            
            # Custom comparator takes precedence
            if tol.comparator_fn is not None:
                try:
                    if not tol.comparator_fn(exp_tensor, act_tensor):
                        return _details(
                            passed=False,
                            tolerance_used=tol,
                        )
                    continue
                except Exception:
                    return _details(passed=False, tolerance_used=tol)

            check_zero_contract = (
                name in expected_zero_names or require_discriminating_tolerance
            )
            if check_zero_contract and exp_tensor.numel() and act_tensor.numel():
                expected_supports_zero = _supports_expected_zero_output(exp_tensor)
                actual_supports_zero = _supports_expected_zero_output(act_tensor)
                if name in expected_zero_names and not (
                    expected_supports_zero and actual_supports_zero
                ):
                    return _details(
                        passed=False,
                        tolerance_used=tol,
                        rejection_reason=(
                            f"Expected-zero output {name!r} must be a floating-point, "
                            "integer, or bool tensor"
                        ),
                    )
                if expected_supports_zero and actual_supports_zero:
                    expected_is_zero = not bool(torch.count_nonzero(exp_tensor))
                    actual_is_zero = not bool(torch.count_nonzero(act_tensor))
                    if name in expected_zero_names:
                        if not expected_is_zero or not actual_is_zero:
                            return _details(
                                passed=False,
                                tolerance_used=tol,
                                rejection_reason=(
                                    f"Expected-zero output {name!r} contains nonzero values"
                                ),
                            )
                    elif (
                        require_discriminating_tolerance
                        and expected_is_zero
                        and actual_is_zero
                    ):
                        return _details(
                            passed=False,
                            tolerance_used=tol,
                            rejection_reason=(
                                f"Output {name!r} is all zero without an explicit "
                                "expected-zero contract"
                            ),
                        )
            
            # Standard numeric comparison
            if exp_tensor.is_floating_point():
                # Equal-shape empty outputs have no numeric differences to
                # reduce. Keep allclose's dtype contract and custom-comparator
                # precedence, but avoid max()/argmax() on an empty tensor.
                if exp_tensor.numel() == 0:
                    if not torch.allclose(act_tensor, exp_tensor, rtol=tol.rtol, atol=tol.atol):
                        return _details(passed=False, tolerance_used=tol)
                    continue
                if require_discriminating_tolerance:
                    if not torch.isfinite(exp_tensor).all() or not torch.isfinite(act_tensor).all():
                        return _details(
                            passed=False,
                            tolerance_used=tol,
                            rejection_reason=f"Output {name!r} contains non-finite values",
                        )
                if require_discriminating_tolerance and (tol.rtol or tol.atol):
                    low, high = torch.aminmax(exp_tensor)
                    magnitude = max(abs(float(low)), abs(float(high)))
                    if magnitude == 0:
                        low, high = torch.aminmax(act_tensor)
                        magnitude = max(abs(float(low)), abs(float(high)))
                    allowance = tol.atol + tol.rtol * magnitude
                    if magnitude > 0 and allowance >= magnitude:
                        return _details(
                            passed=False,
                            tolerance_used=tol,
                            rejection_reason=f"Tolerance for {name!r} admits an all-zero output",
                        )
                    if magnitude > 0 and allowance >= magnitude / 2:
                        return _details(
                            passed=False,
                            tolerance_used=tol,
                            rejection_reason=f"Tolerance for {name!r} admits a half-scale output",
                        )
                    if tol.atol and magnitude > 0:
                        # Relative error is measured against the baseline.
                        # A value can be replaced by zero below this threshold.
                        nonzero = exp_tensor != 0
                        zeroable = nonzero & (exp_tensor.abs() <= tol.atol / (1 - tol.rtol))
                        if int(zeroable.sum()) * 2 > int(nonzero.sum()):
                            return _details(
                                passed=False,
                                tolerance_used=tol,
                                rejection_reason=f"Tolerance for {name!r} admits zero for most nonzero values",
                            )
                diff = torch.abs(exp_tensor - act_tensor)
                
                max_diff = float(diff.max())
                if max_diff > max_diff_overall:
                    max_diff_overall = max_diff
                    max_idx = diff.argmax()
                    flat_idx = max_idx.item()
                    worst_location = tuple(int(x) for x in np.unravel_index(flat_idx, diff.shape))
                    worst_expected = float(exp_tensor.flatten()[flat_idx])
                    worst_actual = float(act_tensor.flatten()[flat_idx])
                
                # Check if passes tolerance
                if not torch.allclose(act_tensor, exp_tensor, rtol=tol.rtol, atol=tol.atol):
                    return _details(
                        passed=False,
                        max_diff=max_diff_overall,
                        location=worst_location,
                        expected_sample=worst_expected,
                        actual_sample=worst_actual,
                        tolerance_used=tol,
                    )
            else:
                # Exact match for non-floating point
                if not torch.equal(exp_tensor, act_tensor):
                    diff = (exp_tensor != act_tensor)
                    max_idx = diff.int().argmax()
                    flat_idx = max_idx.item()
                    worst_location = tuple(int(x) for x in np.unravel_index(flat_idx, diff.shape))
                    return _details(
                        passed=False,
                        max_diff=float('inf'),
                        location=worst_location,
                        expected_sample=float(exp_tensor.flatten()[flat_idx]),
                        actual_sample=float(act_tensor.flatten()[flat_idx]),
                        tolerance_used=tol,
                    )
        
        return _details(
            passed=True,
            max_diff=max_diff_overall if max_diff_overall > 0 else None,
            tolerance_used=tolerance if output_tolerances is None else None,
        )

    def compare_perf_outputs(
        self,
        baseline_output: Union[torch.Tensor, Dict[str, torch.Tensor]],
        optimized_output: Union[torch.Tensor, Dict[str, torch.Tensor]],
        tolerance: Union[Tuple[float, float], OutputToleranceMap],
        *,
        require_discriminating_tolerance: bool = False,
        expected_zero_outputs: Collection[str] = (),
    ) -> ComparisonDetails:
        """Compare already-captured perf-run outputs strictly.

        This is used for post-timing verification. Callers MUST supply an
        explicit global tuple or exact-keyed per-output tolerance map from the
        benchmark pair; no fallbacks or auto-inference are permitted.
        """
        def _coerce(out: Union[torch.Tensor, Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
            if isinstance(out, torch.Tensor):
                return {"output": out.detach()}
            if isinstance(out, dict):
                if not out:
                    raise ValueError("verify_output dict is empty")
                coerced: Dict[str, torch.Tensor] = {}
                for name, tensor in out.items():
                    if not isinstance(tensor, torch.Tensor):
                        raise TypeError(f"verify_output['{name}'] must be torch.Tensor, got {type(tensor)}")
                    coerced[name] = tensor.detach()
                return coerced
            raise TypeError(f"verify_output must be torch.Tensor or Dict[str, torch.Tensor], got {type(out)}")

        expected = _coerce(baseline_output)
        actual = _coerce(optimized_output)
        if isinstance(tolerance, dict):
            output_tolerances = normalize_output_tolerances(
                tolerance,
                source="compare_perf_outputs tolerance map",
            )
            if output_tolerances is None:  # pragma: no cover - normalized dict cannot be None
                raise ValueError("compare_perf_outputs tolerance map is missing")
            return self._compare_outputs(
                expected,
                actual,
                output_tolerances=output_tolerances,
                require_discriminating_tolerance=require_discriminating_tolerance,
                expected_zero_outputs=expected_zero_outputs,
            )
        tol_spec = ToleranceSpec(rtol=tolerance[0], atol=tolerance[1])
        return self._compare_outputs(
            expected, actual, tol_spec,
            require_discriminating_tolerance=require_discriminating_tolerance,
            expected_zero_outputs=expected_zero_outputs,
        )
    
    def _run_with_seed(
        self,
        benchmark: Any,
        seed: int,
        *,
        live_check: Callable[[Any, InputSignature], None] | None = None,
        capture_output_tolerance: bool = False,
    ) -> Tuple[
        Dict[str, torch.Tensor],
        Dict[str, float],
        Dict[str, int],
        Dict[str, torch.Tensor],
        InputSignature,
        Optional[_OutputToleranceSnapshot],
        Optional[Dict[str, str]],
    ]:
        """Run a benchmark with specific seed and extract outputs.
        
        Args:
            benchmark: The benchmark instance
            seed: Random seed to use
            live_check: Optional check that must run after output capture while
                the benchmark is still initialized. The benchmark is torn down
                exactly once after this callback returns or raises.
            capture_output_tolerance: Capture tolerance metadata before teardown.
        
        Returns:
            Tuple of (outputs, workload_metrics, seed_info, inputs_used,
            input_signature, output_tolerance_snapshot, input_hashes)
        """
        # A direct verification execution must not consume verification receipts
        # left on an instance by an earlier subprocess harness dispatch.
        for transport_attr in (
            "_subprocess_verify_output",
            "_subprocess_output_tolerance",
            "_subprocess_output_tolerances",
            "_subprocess_input_signature",
            "_subprocess_native_capture_receipt",
        ):
            vars(benchmark).pop(transport_attr, None)

        # Set deterministic seeds BEFORE setup and capture seed_info
        # NOTE: We do NOT re-seed after setup. This ensures inputs created
        # in setup() are deterministic - both baseline and optimized get
        # identical inputs because they use the same seed before setup().
        # Benchmarks should create fixed inputs in setup(), not benchmark_fn().
        seed_info = set_deterministic_seeds(seed)
        
        cfg = getattr(benchmark, "_config", None) or getattr(benchmark, "config", None)
        if cfg is None and hasattr(benchmark, "get_config"):
            try:
                cfg = benchmark.get_config()
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                warnings.warn(
                    f"Failed to inspect {benchmark.__class__.__name__}.get_config() during verification: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                cfg = None

        self._last_evaluation_provenance = None
        policy_name = normalize_backend_policy(getattr(cfg, "backend_policy", None))
        backend_state = apply_backend_policy(policy_name, deterministic=True)

        try:
            evaluation_getter = getattr(benchmark, "get_evaluation_contract", None)
            evaluation_contract = evaluation_getter() if callable(evaluation_getter) else None
            if evaluation_contract is not None:
                self._last_evaluation_provenance = start_evaluation(evaluation_contract)
                self._last_evaluation_provenance.raise_for_failures()

            # Make the verification seed available to setup routines that use a local generator.
            seed_token = verification_input_seed.set(seed)
            try:
                benchmark.setup()
            finally:
                verification_input_seed.reset(seed_token)

            # Block CUDA graphs in verification to prevent capture/replay cheating
            cfg = getattr(benchmark, "_config", None) or getattr(benchmark, "config", None) or cfg
            if getattr(cfg, "enable_cuda_graph", False) or getattr(benchmark, "enable_cuda_graph", False):
                raise RuntimeError("Verification forbids CUDA graph capture. Disable enable_cuda_graph for verify runs.")

            inputs_for_validation: Dict[str, torch.Tensor] = {}
            signature: Optional[InputSignature] = None
            stream_auditor = None
            pre_streams: List[int] = []
            audit_ctx = nullcontext()
            declared_streams: List[Any] = []
            device = getattr(benchmark, "device", None)
            use_cuda = bool(torch.cuda.is_available() and isinstance(device, torch.device) and device.type == "cuda")
            if use_cuda:
                from core.harness.validity_checks import audit_streams, get_active_streams
                if hasattr(benchmark, "get_custom_streams"):
                    try:
                        custom_streams = benchmark.get_custom_streams()
                        if custom_streams:
                            declared_streams = [custom_streams] if isinstance(custom_streams, torch.cuda.Stream) else list(custom_streams)
                    except Exception as exc:
                        raise RuntimeError(f"get_custom_streams() failed during verification: {exc}")
                audit_ctx = audit_streams(getattr(benchmark, "device", None))
                pre_streams = get_active_streams(getattr(benchmark, "device", None), declared_streams)

            # Run benchmark function under stream audit when CUDA is available
            with audit_ctx as stream_auditor:
                if stream_auditor is not None:
                    for stream in declared_streams:
                        stream_auditor.record_stream_event(stream, operation="declared_stream")
                prepare_timed_iteration = getattr(benchmark, "prepare_timed_iteration", None)
                if callable(prepare_timed_iteration):
                    prepare_timed_iteration()
                benchmark.benchmark_fn()
                # Allow benchmarks to set verification payload outside benchmark_fn().
                capture_hook = getattr(benchmark, "capture_verification_payload", None)
                if callable(capture_hook):
                    try:
                        capture_hook()
                    except Exception as exc:
                        raise RuntimeError(
                            f"capture_verification_payload() failed during verification: {exc}"
                        ) from exc
                if hasattr(benchmark, "mark_execution_complete"):
                    try:
                        benchmark.mark_execution_complete()
                    except Exception as exc:
                        raise RuntimeError(
                            f"mark_execution_complete() failed during verification: {exc}"
                        ) from exc

                # STRICT: Verification metadata must be surfaced post-run.
                inputs_for_validation = self._extract_inputs(benchmark)

                # Memory aliasing check must use *real* tensors (no clones).
                outputs_for_aliasing = self._extract_output_for_aliasing(benchmark)
                no_aliasing, alias_error = check_input_output_aliasing(
                    inputs_for_validation, outputs_for_aliasing
                )
                if not no_aliasing:
                    raise RuntimeError(alias_error or "INPUT_OUTPUT_ALIASING detected")

                # Payload-backed signatures are extracted post-run.
                signature = self._extract_signature(benchmark)

            # Sync CUDA
            if use_cuda:
                torch.cuda.synchronize(getattr(benchmark, "device", None))

            # Extract outputs
            outputs = self._extract_output(benchmark)
            metrics = self._extract_workload_metrics(benchmark)
            if signature is None:
                raise RuntimeError("get_input_signature() did not produce a signature during verification run")

            input_hashes = None
            tolerance_snapshot: Optional[_OutputToleranceSnapshot] = None
            if capture_output_tolerance:
                if not getattr(benchmark, "parameter_signature_only", False):
                    input_hashes = hash_verification_inputs(inputs_for_validation)
                # Payload-backed benchmarks may release their verification payload
                # during teardown. Preserve only normalized tolerance metadata (or
                # its read error) while the payload is still live.
                try:
                    output_tolerances = get_output_tolerances(benchmark)
                    if output_tolerances is not None and set(output_tolerances) != set(outputs):
                        missing = sorted(set(outputs) - set(output_tolerances))
                        extra = sorted(set(output_tolerances) - set(outputs))
                        raise ValueError(
                            "get_output_tolerances() must exactly cover captured output keys "
                            f"(missing={missing}, extra={extra})"
                        )
                    tolerance_snapshot = _OutputToleranceSnapshot(
                        value=get_output_tolerance(benchmark),
                        output_tolerances=output_tolerances,
                        error=None,
                    )
                except Exception as exc:
                    tolerance_snapshot = _OutputToleranceSnapshot(
                        value=None,
                        output_tolerances=None,
                        error=str(exc),
                    )

            # Stream audit check for verification path
            if stream_auditor is not None:
                from core.harness.validity_checks import check_stream_sync_completeness, get_active_streams
                post_streams = get_active_streams(getattr(benchmark, "device", None), declared_streams)
                sync_complete, sync_warning = check_stream_sync_completeness(pre_streams, post_streams)
                audit_ok, audit_warnings = stream_auditor.check_issues()
                issues: List[str] = []
                if not sync_complete:
                    issues.append("Stream synchronization incomplete during verification run")
                if sync_warning:
                    issues.append(sync_warning)
                try:
                    info = stream_auditor.get_info()
                    declared_ids = set(post_streams)
                    if info.default_stream_id is not None:
                        declared_ids.add(info.default_stream_id)
                    if getattr(benchmark, "declare_all_streams", False):
                        declared_ids.update(info.stream_ids)
                    elif declared_streams:
                        declared_ids.update({s.cuda_stream for s in declared_streams if hasattr(s, "cuda_stream")})
                    undeclared_streams = info.stream_ids - declared_ids
                    if undeclared_streams:
                        issues.append(
                            f"UNDECLARED STREAMS during verification: {len(undeclared_streams)} stream(s) not declared via get_custom_streams()."
                        )
                except Exception as exc:
                    issues.append(f"Failed to inspect stream audit info: {exc}")
                if not audit_ok or audit_warnings:
                    issues.extend(audit_warnings)
                if issues:
                    raise RuntimeError(
                        "STREAM TIMING VIOLATION (verification): " + " | ".join(issues)
                    )

            if live_check is not None:
                live_check(benchmark, signature)

            # Check for seed mutation, including any live check rerun.
            if detect_seed_mutation(seed_info):
                raise RuntimeError("Benchmark mutated RNG seeds during execution")

            return (
                outputs,
                metrics,
                seed_info,
                inputs_for_validation,
                signature,
                tolerance_snapshot,
                input_hashes,
            )

        finally:
            # Always teardown
            if hasattr(benchmark, "teardown"):
                try:
                    benchmark.teardown()
                except Exception as exc:
                    warnings.warn(
                        f"{benchmark.__class__.__name__}.teardown() failed during verification cleanup: {exc}",
                        RuntimeWarning,
                        stacklevel=2,
                    )
            try:
                if self._last_evaluation_provenance is not None:
                    current_getter = getattr(benchmark, "get_evaluation_contract", None)
                    try:
                        current_contract = current_getter() if callable(current_getter) else None
                    except Exception:
                        # A failing getter cannot leave an opted-in receipt pending.
                        # Finalization records the unavailable declaration as a failure.
                        current_contract = None
                    self._last_evaluation_provenance = finalize_evaluation(
                        self._last_evaluation_provenance, current_contract
                    )
                    self._last_evaluation_provenance.raise_for_failures()
            finally:
                restore_backend_policy(backend_state)

    def _validate_inputs_match_signature(
        self,
        signature: InputSignature,
        inputs: Dict[str, torch.Tensor],
    ) -> None:
        """Ensure runtime inputs align with declared signature (shapes/dtypes)."""
        if not signature.shapes:
            raise ValueError("Input signature has no shapes declared.")
        if not inputs:
            raise ValueError("get_verify_inputs() returned no tensors for validation.")

        def _norm_dtype(value: Any) -> str:
            return str(value).replace("torch.", "").lower()

        # All signature-listed tensors must be present and shape-matching
        for name, expected_shape in signature.shapes.items():
            if name == "output":
                continue
            if name not in inputs:
                raise ValueError(f"Input '{name}' declared in signature missing from get_verify_inputs().")
            tensor = inputs[name]
            if tuple(tensor.shape) != tuple(expected_shape):
                raise ValueError(
                    f"Input '{name}' shape mismatch: signature {tuple(expected_shape)} vs actual {tuple(tensor.shape)}."
                )

        # Dtype checks for overlapping names
        for name, tensor in inputs.items():
            if name == "output":
                continue
            if name in signature.dtypes:
                expected_dtype = _norm_dtype(signature.dtypes[name])
                actual_dtype = _norm_dtype(tensor.dtype)
                if expected_dtype != actual_dtype:
                    raise ValueError(
                        f"Input '{name}' dtype mismatch: signature {expected_dtype} vs actual {actual_dtype}."
                    )

    def _enforce_skip_policy(self, benchmark: Any) -> None:
        """Allow verification skips only for sanctioned cases."""
        unavailable_reason = getattr(benchmark, "comparison_unavailable_reason", None)
        if unavailable_reason is not None:
            if not isinstance(unavailable_reason, str):
                raise RuntimeError(
                    "comparison_unavailable_reason must be a nonempty string"
                )
            reason = unavailable_reason.strip()
            if not reason:
                raise RuntimeError(
                    "comparison_unavailable_reason must be a nonempty string"
                )
            raise RuntimeError(f"COMPARISON_UNAVAILABLE: {reason}")

        cfg = getattr(benchmark, "_config", None) or getattr(benchmark, "config", None)
        multi_gpu_required = bool(
            getattr(cfg, "multi_gpu_required", False)
            or getattr(benchmark, "multi_gpu_required", False)
        )
        required_world_size = getattr(cfg, "required_world_size", None)
        if required_world_size is None:
            required_world_size = getattr(benchmark, "required_world_size", None)
        required_world_size = int(required_world_size) if required_world_size is not None else None

        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if visible is not None:
            tokens = [tok.strip() for tok in visible.split(",") if tok.strip()]
            visible_count = len(tokens)
        else:
            visible_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        single_gpu = bool(getattr(cfg, "single_gpu", False))
        use_subprocess = bool(getattr(cfg, "use_subprocess", False))
        effective_visible = 1 if single_gpu and use_subprocess else visible_count

        minimum_visible_gpus = getattr(cfg, "minimum_visible_gpus", None)
        if minimum_visible_gpus is not None:
            if effective_visible < minimum_visible_gpus:
                raise RuntimeError(
                    f"SKIPPED: Requires at least {minimum_visible_gpus} visible GPUs, found {effective_visible}."
                )
        elif required_world_size is not None:
            if required_world_size <= 0:
                raise RuntimeError(f"required_world_size must be positive, got {required_world_size}")
            if effective_visible and effective_visible != required_world_size:
                raise RuntimeError(
                    f"World size mismatch: requires exactly {required_world_size} visible GPU(s), "
                    f"found {effective_visible}."
                )
        elif multi_gpu_required:
            if not torch.cuda.is_available() or effective_visible < 2:
                raise RuntimeError("SKIPPED: requires >=2 GPUs")
        # With no explicit world-size contract, verification runs one benchmark
        # instance in this process.  Extra visible devices are available capacity,
        # not evidence that the benchmark participates in a larger world.  The
        # harness and distributed benchmark setup enforce their actual launch
        # requirements; keep exact visibility checks scoped to
        # ``required_world_size`` above.

        skip_input = False
        skip_output = False
        skip_input_method = getattr(benchmark, "skip_input_verification", None)
        if callable(skip_input_method):
            skip_input = bool(skip_input_method())
        skip_output_method = getattr(benchmark, "skip_output_verification", None)
        if callable(skip_output_method):
            skip_output = bool(skip_output_method())

        if skip_input or skip_output:
            reason = getattr(benchmark, "verification_not_applicable_reason", None)
            if reason:
                raise RuntimeError(f"SKIPPED: {reason}")
            if multi_gpu_required and (not torch.cuda.is_available() or torch.cuda.device_count() < 2):
                raise RuntimeError("SKIPPED: requires >=2 GPUs")
            raise RuntimeError(
                "SKIPPED: skip_input/output_verification() is only allowed for sanctioned cases. "
                "Provide verification_not_applicable_reason or disable skip flags."
            )
    
    def _run_fresh_input_check(
        self,
        benchmark: Any,
        original_outputs: Dict[str, torch.Tensor],
        config: VerifyConfig,
    ) -> Tuple[bool, Optional[str]]:
        """Run fresh-input check to detect output caching.
        
        Runs the benchmark with a different seed and verifies that
        outputs change (for non-deterministic algorithms) or stay
        the same (for deterministic algorithms).
        
        Args:
            benchmark: The benchmark instance
            original_outputs: Outputs from original run
            config: Verification configuration
            
        Returns:
            Tuple of (passed, failure_reason)
        """
        if config.skip_fresh_input_check:
            return True, None
        
        try:
            # Run with different seed
            fresh_seed = config.seed + 1000
            fresh_outputs, *_ = self._run_with_seed(benchmark, fresh_seed)
            
            # For deterministic algorithms, outputs should match
            # For non-deterministic, they should differ
            # We check if they're suspiciously identical when they shouldn't be
            
            if not fresh_outputs:
                return False, "Fresh-input rerun produced no output tensors"
            if set(fresh_outputs) != set(original_outputs):
                return False, (
                    "Fresh-input rerun changed the output structure "
                    f"from {sorted(original_outputs)} to {sorted(fresh_outputs)}"
                )
            try:
                original_expected_zero_outputs = self._expected_zero_outputs(
                    benchmark,
                    original_outputs,
                )
                fresh_expected_zero_outputs = self._expected_zero_outputs(
                    benchmark,
                    fresh_outputs,
                )
            except (TypeError, ValueError) as exc:
                return False, f"Fresh-input expected-zero contract failed: {exc}"
            if original_expected_zero_outputs != fresh_expected_zero_outputs:
                return False, "Fresh-input expected-zero output declarations changed"
            
            # Simple check: if outputs are bitwise identical with different seed,
            # that's suspicious for most algorithms (might be cached)
            all_identical = True
            for name in original_outputs:
                if name in fresh_outputs:
                    if not torch.equal(original_outputs[name], fresh_outputs[name]):
                        all_identical = False
                        break
            
            # If outputs are identical, check if algorithm is marked deterministic
            if all_identical:
                # Check if benchmark declares itself as deterministic
                is_deterministic = getattr(benchmark, "_is_deterministic", False)
                if not is_deterministic:
                    return False, (
                        "Fresh-input check failed: outputs are identical under a different seed. "
                        "Declare _is_deterministic=True explicitly if this benchmark is truly deterministic."
                    )
            
            return True, None
            
        except Exception as exc:
            detail = str(exc) or type(exc).__name__
            return False, f"Fresh-input rerun failed: {detail}"
    
    def _run_jitter_check(
        self,
        benchmark: Any,
        input_signature: InputSignature,
        config: VerifyConfig,
    ) -> Tuple[bool, Optional[str]]:
        """Run jitter check to detect hardcoded outputs.
        
        The jitter check verifies that benchmark outputs are actually derived
        from inputs, not hardcoded constants. It works by:
        1. Getting the current output
        2. Perturbing an input dimension
        3. Re-running benchmark_fn
        4. Verifying output changed
        
        IMPORTANT: This check is largely redundant with proper output verification.
        If baseline computes real output and optimized returns hardcoded values,
        they won't match anyway. The jitter check only catches the case where
        BOTH baseline AND optimized return the SAME hardcoded value, which is
        extremely unlikely without deliberate collusion.
        
        Args:
            benchmark: The benchmark instance
            input_signature: The input signature
            config: Verification configuration
            
        Returns:
            Tuple of (passed, failure_reason)
        """
        if config.skip_jitter_check:
            return True, None
        
        # Select dimension to perturb
        jitter_dim = select_jitter_dimension(input_signature)
        bounds_by_input = getattr(benchmark, "input_jitter_bounds", None)
        if jitter_dim is None and isinstance(bounds_by_input, Mapping):
            jitter_dim = next(
                (
                    (name, 0)
                    for name, shape in input_signature.shapes.items()
                    if len(shape) == 1 and shape[0] > 0 and name in bounds_by_input
                ),
                None,
            )
        if jitter_dim is None:
            return True, "Jitter check skipped because the signature declares no eligible input dimension."
        
        tensor_name, dim_idx = jitter_dim
        
        # Get original output for comparison
        try:
            original_output = benchmark.get_verify_output()
            if original_output is None:
                return True, "Jitter check skipped because the benchmark produced no output."
        except (RuntimeError, NotImplementedError) as exc:
            return True, f"Jitter check skipped because the output could not be read: {exc}"
        expected_zero_outputs: Tuple[str, ...] = ()
        declared_expected_zero_outputs = getattr(
            benchmark,
            "verification_expected_zero_outputs",
            (),
        )
        if declared_expected_zero_outputs != ():
            try:
                original_named_outputs = self._extract_output(benchmark)
                expected_zero_outputs = self._expected_zero_outputs(
                    benchmark,
                    original_named_outputs,
                )
            except (TypeError, ValueError) as exc:
                return False, f"Jitter expected-zero contract failed: {exc}"
        
        # Get the input tensor to perturb from declared verification inputs.
        try:
            verify_inputs = self._extract_inputs(benchmark)
        except Exception as exc:
            return True, f"Jitter check skipped because the verification inputs could not be read: {exc}"

        input_tensor = verify_inputs.get(tensor_name)
        if input_tensor is None or not isinstance(input_tensor, torch.Tensor):
            return True, f"Jitter check skipped because input '{tensor_name}' is unavailable."
        
        # Save original input
        original_input = input_tensor.clone()
        perturbation_started = False
        refresh_inputs = getattr(benchmark, "refresh_verification_inputs", None)
        
        try:
            # A legitimate benchmark may write into the same output storage on
            # every iteration. Snapshot tensor leaves before rerunning it; a
            # reference would compare the overwritten output against itself.
            # The tree spec retains dict/list/tuple structure without touching
            # benchmark-owned containers or tensor storage.
            from torch.utils._pytree import tree_flatten

            original_leaves, original_spec = tree_flatten(original_output)
            original_leaves = [
                leaf.detach().clone() if isinstance(leaf, torch.Tensor) else leaf
                for leaf in original_leaves
            ]
            tensor_indices = [
                index for index, leaf in enumerate(original_leaves)
                if isinstance(leaf, torch.Tensor)
            ]
            if not tensor_indices:
                return True, "Jitter check skipped: output contains no tensor leaves"

            # A declared input domain supports resampling without changing
            # the workload shape. Other floats retain the small-noise probe.
            try:
                integer_dtype = torch.iinfo(input_tensor.dtype)
            except TypeError:
                integer_dtype = None
            bounds_declared = isinstance(bounds_by_input, Mapping) and tensor_name in bounds_by_input
            bounds = bounds_by_input[tensor_name] if bounds_declared else None

            with torch.no_grad():
                if input_tensor.is_floating_point() and bounds_declared:
                    if (
                        not isinstance(bounds, (tuple, list))
                        or len(bounds) != 2
                        or any(isinstance(value, bool) or not isinstance(value, (float, int)) for value in bounds)
                    ):
                        return False, f"Jitter check failed: input_jitter_bounds['{tensor_name}'] must be numeric bounds"
                    low, high = map(float, bounds)
                    dtype_limits = torch.finfo(input_tensor.dtype)
                    if not (math.isfinite(low) and math.isfinite(high) and dtype_limits.min <= low < high <= dtype_limits.max):
                        return False, f"Jitter check failed: input_jitter_bounds['{tensor_name}'] must be a finite range within the dtype"
                    if bool(((input_tensor < low) | (input_tensor >= high) | ~torch.isfinite(input_tensor)).any()):
                        return False, f"Jitter check failed: input '{tensor_name}' contains values outside [{low}, {high})"
                    replacement = torch.empty_like(input_tensor).uniform_(low, high)
                    if torch.equal(replacement, original_input):
                        # Setup may use a separate generator with the same seed.
                        replacement.uniform_(low, high)
                    if bool(((replacement < low) | (replacement >= high) | ~torch.isfinite(replacement)).any()):
                        return False, f"Jitter check failed: resampling '{tensor_name}' left the declared range"
                    if torch.equal(replacement, original_input):
                        return False, f"Jitter check failed: resampling '{tensor_name}' did not change any values"
                    input_tensor.copy_(replacement)
                    perturbation_started = True
                elif integer_dtype is None:
                    noise = torch.randn_like(input_tensor) * 0.01
                    input_tensor.add_(noise)
                    perturbation_started = True
                    if torch.equal(input_tensor, original_input):
                        return True, f"Jitter check skipped because noise did not change '{tensor_name}'."
                else:
                    if not bounds_declared:
                        return True, (
                            f"Jitter check skipped: integer input '{tensor_name}' requires "
                            "input_jitter_bounds[name] = (inclusive_low, exclusive_high)"
                        )
                    if (
                        not isinstance(bounds, (tuple, list))
                        or len(bounds) != 2
                        or any(isinstance(value, bool) or not isinstance(value, int) for value in bounds)
                    ):
                        return False, (
                            f"Jitter check failed: input_jitter_bounds['{tensor_name}'] "
                            "must be a pair of integers"
                        )
                    low, high = bounds
                    if high - low < 2:
                        return False, (
                            f"Jitter check failed: input_jitter_bounds['{tensor_name}'] "
                            "must contain at least two values"
                        )
                    if low < integer_dtype.min or high - 1 > integer_dtype.max:
                        return False, (
                            f"Jitter check failed: input_jitter_bounds['{tensor_name}'] "
                            f"does not fit dtype {input_tensor.dtype}"
                        )
                    if input_tensor.numel() == 0:
                        return False, f"Jitter check failed: integer input '{tensor_name}' is empty"
                    # Both comparison scalars must fit the tensor dtype. The
                    # exclusive upper bound can be one past its largest value.
                    if bool(((input_tensor < low) | (input_tensor > high - 1)).any()):
                        return False, (
                            f"Jitter check failed: integer input '{tensor_name}' contains "
                            f"values outside [{low}, {high})"
                        )
                    try:
                        replacement = torch.randint(
                            low,
                            high,
                            input_tensor.shape,
                            dtype=input_tensor.dtype,
                            device=input_tensor.device,
                        )
                    except (RuntimeError, TypeError, ValueError) as exc:
                        return False, (
                            f"Jitter check failed: cannot draw valid values for integer input "
                            f"'{tensor_name}': {exc}"
                        )
                    if torch.equal(replacement, original_input):
                        original_value = int(original_input.reshape(-1)[0])
                        replacement.reshape(-1)[0] = low if original_value != low else low + 1
                    input_tensor.copy_(replacement)
                    perturbation_started = True
            
            # Refresh packed or cast buffers derived from the mutated input.
            if callable(refresh_inputs):
                refresh_inputs()
            prepare_timed_iteration = getattr(benchmark, "prepare_timed_iteration", None)
            if callable(prepare_timed_iteration):
                prepare_timed_iteration()
            benchmark.benchmark_fn()

            # Post-run payload refresh for benchmarks using capture_verification_payload().
            capture_hook = getattr(benchmark, "capture_verification_payload", None)
            if callable(capture_hook):
                try:
                    capture_hook()
                except Exception as exc:
                    raise RuntimeError(f"capture_verification_payload() error: {exc}") from exc
            
            # Get new output
            try:
                perturbed_output = benchmark.get_verify_output()
            except (RuntimeError, NotImplementedError) as exc:
                raise RuntimeError(f"get_verify_output() error after perturbation: {exc}") from exc
            
            # Restore original input
            with torch.no_grad():
                input_tensor.copy_(original_input)
            if callable(refresh_inputs):
                refresh_inputs()
            
            # Losing the output contract cannot establish input dependence.
            if perturbed_output is None:
                return False, "Jitter check failed: output missing after perturbation"
            perturbed_declaration = getattr(
                benchmark,
                "verification_expected_zero_outputs",
                (),
            )
            if expected_zero_outputs or perturbed_declaration != ():
                try:
                    perturbed_named_outputs = self._extract_output(benchmark)
                    perturbed_expected_zero_outputs = self._expected_zero_outputs(
                        benchmark,
                        perturbed_named_outputs,
                    )
                except (TypeError, ValueError) as exc:
                    return False, f"Jitter expected-zero contract failed: {exc}"
                if perturbed_expected_zero_outputs != expected_zero_outputs:
                    return False, "Jitter expected-zero output declarations changed"
            perturbed_leaves, perturbed_spec = tree_flatten(perturbed_output)
            if original_spec != perturbed_spec:
                return False, "Jitter check failed: output structure changed after perturbation"
            unchanged = True
            for index in tensor_indices:
                expected_leaf = original_leaves[index]
                actual_leaf = perturbed_leaves[index]
                if not isinstance(actual_leaf, torch.Tensor):
                    return False, "Jitter check failed: output tensor replaced by a non-tensor after perturbation"
                if expected_leaf.shape != actual_leaf.shape or expected_leaf.dtype != actual_leaf.dtype:
                    return False, "Jitter check failed: output shape or dtype changed after perturbation"
                if not bool(torch.isfinite(expected_leaf).all()) or not bool(torch.isfinite(actual_leaf).all()):
                    return False, "Jitter check failed: output contains nonfinite values"
                if not torch.allclose(expected_leaf, actual_leaf, rtol=1e-5, atol=1e-5):
                    unchanged = False
            if unchanged:
                return False, (
                    f"Jitter check failed: output unchanged after perturbing {tensor_name}. "
                    "This suggests hardcoded/cached outputs."
                )
            
            return True, None
            
        except Exception as e:
            # Restore original input on error
            restore_error: Optional[str] = None
            try:
                with torch.no_grad():
                    input_tensor.copy_(original_input)
                if perturbation_started and callable(refresh_inputs):
                    refresh_inputs()
            except Exception as restore_exc:
                restore_error = f" Input restore also failed: {restore_exc}"
            # Once inputs were perturbed, an execution/refresh/comparison error
            # is not evidence that the output depends on them. Unsupported
            # input perturbation remains advisory before any mutation occurs.
            if perturbation_started or restore_error:
                return False, f"Jitter check failed due to error: {e}.{restore_error or ''}".rstrip()
            return True, f"Jitter check skipped due to error: {e}.{restore_error or ''}".rstrip()

    def _run_live_jitter_check(
        self,
        benchmark: Any,
        config: VerifyConfig,
    ) -> tuple[bool, str | None]:
        """Run jitter inside a complete, independently owned benchmark lifecycle."""
        if config.skip_jitter_check:
            return True, None

        jitter_result: tuple[bool, str | None] | None = None

        def check_initialized_benchmark(
            initialized_benchmark: Any,
            input_signature: InputSignature,
        ) -> None:
            nonlocal jitter_result
            jitter_result = self._run_jitter_check(
                initialized_benchmark,
                input_signature,
                config,
            )

        try:
            self._run_with_seed(
                benchmark,
                config.seed,
                live_check=check_initialized_benchmark,
            )
        except Exception as exc:
            detail = str(exc) or type(exc).__name__
            return False, f"Jitter check failed during live execution: {detail}"

        if jitter_result is None:
            return False, "Jitter check failed during live execution: check did not run"
        return jitter_result
    
    def verify_baseline(
        self,
        baseline: Any,
        config: Optional[VerifyConfig] = None,
    ) -> VerifyResult:
        """Run the baseline and hold its golden output for this verification session.
        
        This should be called first when establishing a new baseline.
        The live output is used for subsequent optimized comparisons.
        
        Args:
            baseline: The baseline benchmark instance
            config: Optional verification configuration
            
        Returns:
            VerifyResult with verification outcome
        """
        config = config or VerifyConfig()
        self._last_baseline_golden = None
        self._last_baseline_signature = None
        self._last_baseline_cache_key = None
        self._last_baseline_equivalence = None
        try:
            self._enforce_skip_policy(baseline)
        except RuntimeError as exc:
            return VerifyResult.fail(str(exc))
        
        # Check compliance
        issues = check_benchmark_compliance(
            baseline, defer_workload_metadata=True,
        )
        if issues:
            reason_obj = issues[0]  # Report first issue
            reason = reason_obj.value if isinstance(reason_obj, QuarantineReason) else str(reason_obj)
            return VerifyResult(
                passed=False,
                reason=reason,
                details={"error": "Baseline compliance check failed"},
                timestamp=datetime.now(),
            )

        try:
            # Run baseline with deterministic seed
            outputs, metrics, seed_info, inputs, signature, tolerance_snapshot, input_hashes = self._run_with_seed(
                baseline,
                config.seed,
                capture_output_tolerance=True,
            )
            try:
                native_input_hashes, native_capture_receipt = self.get_measured_native_capture(
                    baseline, outputs, [getattr(baseline, "last_time_ms", None)],
                )
            except RuntimeError as exc:
                return VerifyResult(
                    passed=False,
                    reason=QuarantineReason.CUDA_VERIFY_FAILED.value,
                    details={"error": str(exc)},
                    timestamp=datetime.now(),
                )
            if native_capture_receipt is None and not input_hashes:
                return VerifyResult.fail("Baseline execution did not capture any logical input values")
            if not getattr(baseline, "parameter_signature_only", False):
                try:
                    self._validate_inputs_match_signature(signature, inputs)
                except Exception as exc:
                    return VerifyResult.fail(f"Baseline inputs do not match signature: {exc}")

            errors = signature.validate(strict=False)  # Allow simple parameter-based signatures
            if errors:
                return VerifyResult.fail(f"Invalid signature: {errors[0]}")

            equivalence = get_signature_equivalence_spec(baseline)
            sig_hash = signature_cache_key(signature, equivalence=equivalence)
            self._last_baseline_signature = signature
            self._last_baseline_equivalence = equivalence
            self._last_baseline_cache_key = sig_hash

            # Consume the tolerance captured while the benchmark payload was live.
            if tolerance_snapshot is None:
                raise RuntimeError("Baseline tolerance snapshot was not captured")
            if tolerance_snapshot.error is not None:
                return VerifyResult(
                    passed=False,
                    reason=QuarantineReason.MISSING_OUTPUT_TOLERANCE.value,
                    details={"error": tolerance_snapshot.error},
                    timestamp=datetime.now(),
                )
            baseline_tol = tolerance_snapshot.value
            if baseline_tol is None:
                return VerifyResult(
                    passed=False,
                    reason=QuarantineReason.MISSING_OUTPUT_TOLERANCE.value,
                    details={"error": "get_output_tolerance() produced no tolerance"},
                    timestamp=datetime.now(),
                )

            if not outputs:
                return VerifyResult(
                    passed=False,
                    reason=QuarantineReason.MISSING_VERIFY_OUTPUT.value,
                    details={"error": "Baseline produced no extractable outputs"},
                    timestamp=datetime.now(),
                )
            try:
                expected_zero_outputs = self._expected_zero_outputs(
                    baseline,
                    outputs,
                )
            except (TypeError, ValueError) as exc:
                return VerifyResult.fail(
                    f"Invalid baseline expected-zero output contract: {exc}"
                )

            if not config.skip_workload_check and not metrics:
                return VerifyResult(
                    passed=False,
                    reason=QuarantineReason.MISSING_WORKLOAD_METADATA.value,
                    details={"error": "Baseline did not provide workload metadata for invariant checking"},
                    timestamp=datetime.now(),
                )

            # Hold the complete baseline for the optimized comparisons.
            golden = GoldenOutput(
                signature_hash=sig_hash,
                signature=signature.to_dict(),
                outputs={name: tensor.detach().cpu().contiguous() for name, tensor in outputs.items()},
                workload_metrics=metrics,
                checksum="",  # Will be computed
                created_at=datetime.now(),
                seed=config.seed,
                tolerance=baseline_tol,
                output_tolerances=tolerance_snapshot.output_tolerances,
                input_hashes=input_hashes,
                native_input_hashes=native_input_hashes,
                native_capture_receipt=native_capture_receipt,
                expected_zero_outputs=expected_zero_outputs,
            )
            golden.checksum = golden.compute_checksum()
            if self._persist_golden:
                self.cache.put(golden)
            self._last_baseline_golden = golden

            details: Optional[Dict[str, Any]] = None
            if native_capture_receipt is not None:
                details = {"native_capture": native_capture_receipt}
            elif input_hashes is not None:
                details = {"input_hashes": input_hashes}
            if self._last_evaluation_provenance is not None:
                details = dict(details or {})
                details["evaluation_provenance"] = self._last_evaluation_provenance.model_dump(mode="json")
            if expected_zero_outputs:
                details = dict(details or {})
                details["expected_zero_outputs"] = list(expected_zero_outputs)

            return VerifyResult.success(
                signature_hash=sig_hash,
                baseline_checksum=golden.checksum,
                workload_delta=None,
                seed_info=seed_info,
                details=details,
            )

        except Exception as e:
            msg = str(e)
            if msg.startswith("SKIPPED:"):
                return VerifyResult.fail(msg)
            return VerifyResult.fail(
                f"Baseline execution failed: {e}\n{traceback.format_exc()}",
                details={"evaluation_provenance": self._last_evaluation_provenance.model_dump(mode="json")}
                if self._last_evaluation_provenance is not None else None,
            )
    
    def verify_optimized(
        self,
        optimized: Any,
        config: Optional[VerifyConfig] = None,
    ) -> VerifyResult:
        """Compare optimized outputs with the baseline measured in this session.
        Also runs anti-hacking checks (fresh-input, jitter).
        
        Args:
            optimized: The optimized benchmark instance
            config: Optional verification configuration
            
        Returns:
            VerifyResult with verification outcome
        """
        config = config or VerifyConfig()
        try:
            self._enforce_skip_policy(optimized)
        except RuntimeError as exc:
            return VerifyResult.fail(str(exc))
        
        # Check compliance
        issues = check_benchmark_compliance(
            optimized, defer_workload_metadata=True,
        )
        if issues:
            reason_obj = issues[0]
            reason = reason_obj.value if isinstance(reason_obj, QuarantineReason) else str(reason_obj)
            return VerifyResult(
                passed=False,
                reason=reason,
                details={"error": "Optimized compliance check failed"},
                timestamp=datetime.now(),
            )

        try:
            # Run optimized with same seed
            outputs, metrics, seed_info, inputs, signature, tolerance_snapshot, input_hashes = self._run_with_seed(
                optimized,
                config.seed,
                # Per-output policy is benchmark-owned and must still be
                # captured when a legacy global override is supplied.
                capture_output_tolerance=True,
            )
            evaluation_provenance = self._last_evaluation_provenance
            try:
                native_input_hashes, native_capture_receipt = self.get_measured_native_capture(
                    optimized, outputs, [getattr(optimized, "last_time_ms", None)],
                )
            except RuntimeError as exc:
                return VerifyResult(
                    passed=False,
                    reason=QuarantineReason.CUDA_VERIFY_FAILED.value,
                    details={"error": str(exc)},
                    timestamp=datetime.now(),
                )
            if not getattr(optimized, "parameter_signature_only", False):
                try:
                    self._validate_inputs_match_signature(signature, inputs)
                except Exception as exc:
                    return VerifyResult.fail(f"Optimized inputs do not match signature: {exc}")

            equivalence = get_signature_equivalence_spec(optimized)
            sig_hash = signature_cache_key(signature, equivalence=equivalence)
            
            golden = self._last_baseline_golden
            if golden is not None and (golden.signature_hash != sig_hash or golden.seed != config.seed):
                golden = None
            if native_capture_receipt is not None and golden is None:
                return VerifyResult(
                    passed=False,
                    reason=QuarantineReason.SIGNATURE_MISMATCH.value,
                    signature_hash=sig_hash,
                    details={"error": "Run the matching native baseline in this verification session first"},
                    timestamp=datetime.now(),
                )
            if golden is None:
                details: Dict[str, Any] = {
                    "error": (
                        f"No matching baseline in this verification session for {sig_hash}. "
                        "Run verify_baseline for the corresponding workload first."
                    ),
                    "optimized_cache_key": sig_hash,
                    "optimized_signature_hash": signature.hash(),
                    "optimized_equivalence": (
                        {
                            "group": equivalence.group,
                            "ignore_fields": list(equivalence.ignore_fields),
                        }
                        if equivalence is not None
                        else None
                    ),
                }

                if self._last_baseline_signature is not None:
                    baseline_sig = self._last_baseline_signature
                    baseline_equiv = self._last_baseline_equivalence

                    def _diff_paths(a: Any, b: Any, prefix: str = "", out: Optional[List[str]] = None) -> List[str]:
                        if out is None:
                            out = []
                        if len(out) >= 64:
                            return out
                        if isinstance(a, dict) and isinstance(b, dict):
                            keys = sorted(set(a.keys()) | set(b.keys()))
                            for k in keys:
                                if len(out) >= 64:
                                    break
                                pa = a.get(k, None)
                                pb = b.get(k, None)
                                if k not in a:
                                    out.append(f"{prefix}{k} (missing baseline)")
                                    continue
                                if k not in b:
                                    out.append(f"{prefix}{k} (missing optimized)")
                                    continue
                                _diff_paths(pa, pb, prefix=f"{prefix}{k}.", out=out)
                            return out
                        if isinstance(a, list) and isinstance(b, list):
                            if len(a) != len(b):
                                out.append(f"{prefix}len {len(a)} != {len(b)}")
                            for idx in range(min(len(a), len(b))):
                                if len(out) >= 64:
                                    break
                                _diff_paths(a[idx], b[idx], prefix=f"{prefix}[{idx}].", out=out)
                            return out
                        if a != b:
                            out.append(prefix[:-1] if prefix.endswith(".") else prefix or "<root>")
                        return out

                    details.update(
                        {
                            "last_baseline_cache_key": self._last_baseline_cache_key,
                            "last_baseline_signature_hash": baseline_sig.hash(),
                            "last_baseline_equivalence": (
                                {
                                    "group": baseline_equiv.group,
                                    "ignore_fields": list(baseline_equiv.ignore_fields),
                                }
                                if baseline_equiv is not None
                                else None
                            ),
                        }
                    )

                    try:
                        baseline_workload = signature_workload_dict(baseline_sig, equivalence=baseline_equiv)
                        optimized_workload = signature_workload_dict(signature, equivalence=equivalence)
                        details["signature_mismatches"] = _diff_paths(baseline_workload, optimized_workload)
                    except Exception as exc:
                        details["signature_mismatches_error"] = str(exc)

                return VerifyResult(
                    passed=False,
                    reason=QuarantineReason.SIGNATURE_MISMATCH.value,
                    signature_hash=sig_hash,
                    details=details,
                    timestamp=datetime.now(),
                )

            try:
                self.require_matching_native_inputs(golden.native_capture_receipt, native_capture_receipt)
            except RuntimeError as exc:
                return VerifyResult(
                    passed=False,
                    reason=QuarantineReason.SIGNATURE_MISMATCH.value,
                    signature_hash=sig_hash,
                    details={
                        "error": str(exc),
                        "baseline_native_input_hashes": golden.native_input_hashes,
                        "optimized_native_input_hashes": native_input_hashes,
                    },
                    timestamp=datetime.now(),
                )
            if native_capture_receipt is None:
                if not golden.input_hashes or not input_hashes:
                    return VerifyResult.fail("Both executions must capture their logical input values")
                if golden.input_hashes != input_hashes:
                    mismatches = sorted(
                        name for name in golden.input_hashes.keys() | input_hashes.keys()
                        if golden.input_hashes.get(name) != input_hashes.get(name)
                    )
                    return VerifyResult(
                        passed=False,
                        reason=QuarantineReason.SIGNATURE_MISMATCH.value,
                        signature_hash=sig_hash,
                        details={
                            "error": "Captured logical input values differ across arms",
                            "mismatched_inputs": mismatches,
                        },
                        timestamp=datetime.now(),
                    )
            
            if not outputs:
                return VerifyResult.fail("Optimized produced no extractable outputs")
            try:
                expected_zero_outputs = self._expected_zero_outputs(
                    optimized,
                    outputs,
                )
            except (TypeError, ValueError) as exc:
                return VerifyResult.fail(
                    f"Invalid optimized expected-zero output contract: {exc}"
                )
            if expected_zero_outputs != golden.expected_zero_outputs:
                return VerifyResult(
                    passed=False,
                    reason=QuarantineReason.OUTPUT_MISMATCH.value,
                    signature_hash=sig_hash,
                    details={
                        "error": (
                            "Baseline and optimized expected-zero output declarations differ"
                        ),
                        "baseline_expected_zero_outputs": list(
                            golden.expected_zero_outputs
                        ),
                        "optimized_expected_zero_outputs": list(
                            expected_zero_outputs
                        ),
                    },
                    timestamp=datetime.now(),
                )
            if expected_zero_outputs and set(expected_zero_outputs) == set(outputs):
                return VerifyResult(
                    passed=False,
                    reason=QuarantineReason.OUTPUT_MISMATCH.value,
                    signature_hash=sig_hash,
                    details={
                        "error": (
                            "The measured output must include evidence of work beyond "
                            "the expected-zero tensors"
                        ),
                        "expected_zero_outputs": list(expected_zero_outputs),
                    },
                    timestamp=datetime.now(),
                )
            
            # Get tolerance - enforce baseline-bound tolerances
            tolerance = config.tolerance_override
            if tolerance is None:
                if tolerance_snapshot is None:
                    raise RuntimeError("Optimized tolerance snapshot was not captured")
                if tolerance_snapshot.error is not None:
                    return VerifyResult(
                        passed=False,
                        reason=QuarantineReason.MISSING_OUTPUT_TOLERANCE.value,
                        details={"error": tolerance_snapshot.error},
                        timestamp=datetime.now(),
                    )
                tolerance = tolerance_snapshot.value
                if tolerance is None:
                    return VerifyResult(
                        passed=False,
                        reason=QuarantineReason.MISSING_OUTPUT_TOLERANCE.value,
                        details={"error": "get_output_tolerance() produced no tolerance"},
                        timestamp=datetime.now(),
                    )
            baseline_tol = golden.tolerance
            if baseline_tol is None:
                return VerifyResult.fail(
                    "Baseline tolerance is missing. Run verify_baseline again."
                )
            if getattr(baseline_tol, "_cached_has_comparator", False) or baseline_tol.comparator_fn is not None:
                return VerifyResult.fail(
                    "Comparator-based tolerances are not supported in verification cache. Use numeric rtol/atol."
                )
            if tolerance.comparator_fn is not None:
                return VerifyResult.fail(
                    "Comparator-based tolerances are not supported for optimized benchmarks. Use numeric rtol/atol."
                )
            optimized_tol = tolerance
            try:
                tolerance = resolve_global_output_tolerance(baseline_tol, optimized_tol)
            except ValueError as exc:
                return VerifyResult.fail(
                    str(exc),
                    details={
                        "baseline_tolerance": baseline_tol.to_dict(),
                        "optimized_tolerance": optimized_tol.to_dict(),
                    },
                )

            try:
                output_tolerances = resolve_output_tolerances(
                    golden.output_tolerances,
                    tolerance_snapshot.output_tolerances if tolerance_snapshot is not None else None,
                    baseline_output_names=golden.outputs,
                    optimized_output_names=outputs,
                )
            except (TypeError, ValueError) as exc:
                return VerifyResult(
                    passed=False,
                    reason=QuarantineReason.MISSING_OUTPUT_TOLERANCE.value,
                    signature_hash=sig_hash,
                    details={"error": str(exc)},
                    timestamp=datetime.now(),
                )
            
            # Compare outputs
            comparison = self._compare_outputs(
                golden.outputs,
                outputs,
                tolerance,
                output_tolerances=output_tolerances,
                require_discriminating_tolerance=True,
                expected_zero_outputs=expected_zero_outputs,
            )
            comparison.baseline_tolerance = baseline_tol
            comparison.optimized_tolerance = optimized_tol
            
            if not comparison.passed:
                return VerifyResult(
                    passed=False,
                    reason=QuarantineReason.OUTPUT_MISMATCH.value,
                    signature_hash=sig_hash,
                    comparison_details=comparison,
                )
            
            # Compare workload metrics
            if not config.skip_workload_check:
                if not golden.workload_metrics or not metrics:
                    return VerifyResult(
                        passed=False,
                        reason=QuarantineReason.MISSING_WORKLOAD_METADATA.value,
                        signature_hash=sig_hash,
                        details={
                            "baseline_has_workload_metadata": bool(golden.workload_metrics),
                            "optimized_has_workload_metadata": bool(metrics),
                        },
                        timestamp=datetime.now(),
                    )
                metrics_match, deltas = compare_workload_metrics(
                    golden.workload_metrics,
                    metrics,
                    config.workload_tolerance,
                )
                if not metrics_match:
                    return VerifyResult(
                        passed=False,
                        reason=QuarantineReason.WORKLOAD_MISMATCH.value,
                        signature_hash=sig_hash,
                        workload_delta=deltas,
                    )
            
            if native_capture_receipt is None:
                fresh_passed, fresh_msg = self._run_fresh_input_check(optimized, outputs, config)
                if not fresh_passed:
                    return VerifyResult(
                        passed=False,
                        reason=QuarantineReason.FRESH_INPUT_FAIL.value,
                        signature_hash=sig_hash,
                        details={"error": fresh_msg},
                        timestamp=datetime.now(),
                    )
                jitter_passed, jitter_msg = self._run_live_jitter_check(optimized, config)
            else:
                fresh_passed = jitter_passed = True
                fresh_msg = "Fresh-input and jitter checks were skipped because the native inputs are fixed."
                jitter_msg = None
            if not jitter_passed:
                return VerifyResult(
                    passed=False,
                    reason=QuarantineReason.JITTER_FAIL.value,
                    signature_hash=sig_hash,
                    details={"error": jitter_msg},
                    timestamp=datetime.now(),
                )
            
            optimized_checksum = _checksum_output_tensors(outputs)

            advisory_warnings = [msg for msg in (fresh_msg, jitter_msg) if msg]
            details: Dict[str, Any] = {
                "input_checks": {
                    "input_values_match": True,
                    "fresh_seed_rerun_completed": (
                        native_capture_receipt is None and not config.skip_fresh_input_check and fresh_msg is None
                    ),
                    "jitter_exercised": native_capture_receipt is None and not config.skip_jitter_check and jitter_msg is None,
                }
            }
            if advisory_warnings:
                details["warnings"] = advisory_warnings
            if expected_zero_outputs:
                details["expected_zero_outputs"] = list(expected_zero_outputs)
            if evaluation_provenance is not None:
                details["evaluation_provenance"] = evaluation_provenance.model_dump(mode="json")
            if native_capture_receipt is not None:
                details["native_capture"] = {
                    "baseline": golden.native_capture_receipt,
                    "optimized": native_capture_receipt,
                    "input_hashes_match": True,
                    "fresh_input_exercised": False,
                    "jitter_exercised": False,
                }
            elif input_hashes is not None:
                details["input_hashes"] = input_hashes

            return VerifyResult.success(
                signature_hash=sig_hash,
                baseline_checksum=golden.checksum,
                optimized_checksum=optimized_checksum,
                comparison_details=comparison,
                seed_info=seed_info,
                details=details,
            )

        except Exception as e:
            msg = str(e)
            if msg.startswith("SKIPPED:"):
                return VerifyResult.fail(msg)
            return VerifyResult.fail(
                f"Optimized execution failed: {e}\n{traceback.format_exc()}",
                details={"evaluation_provenance": self._last_evaluation_provenance.model_dump(mode="json")}
                if self._last_evaluation_provenance is not None else None,
            )
    
    def _validate_timing_config(
        self,
        baseline: Any,
        optimized: Any,
    ) -> Tuple[bool, Optional[str]]:
        """Validate that baseline and optimized use identical timing configuration.
        
        This prevents timing manipulation attacks where the optimized benchmark
        uses different warmup/iteration counts to game the measurement.
        
        Args:
            baseline: The baseline benchmark instance
            optimized: The optimized benchmark instance
            
        Returns:
            Tuple of (valid, error_message)
        """
        baseline_timing = TimingConfig.from_benchmark(baseline)
        optimized_timing = TimingConfig.from_benchmark(optimized)
        
        return baseline_timing.matches(optimized_timing)
    
    def verify_pair(
        self,
        baseline: Any,
        optimized: Any,
        config: Optional[VerifyConfig] = None,
    ) -> VerifyResult:
        """Verify a baseline/optimized benchmark pair.
        
        Performs the following checks:
        1. Timing configuration validation (warmup/iterations must match)
        2. Baseline verification with golden output caching
        3. Optimized verification against baseline
        
        Args:
            baseline: The baseline benchmark instance
            optimized: The optimized benchmark instance
            config: Optional verification configuration
            
        Returns:
            VerifyResult with final verification outcome
        """
        config = config or VerifyConfig()
        
        try:
            self._enforce_skip_policy(baseline)
            self._enforce_skip_policy(optimized)
        except RuntimeError as exc:
            return VerifyResult.fail(str(exc))
        
        # Step 0: Validate timing configuration matches
        if not config.skip_timing_validation:
            timing_valid, timing_error = self._validate_timing_config(baseline, optimized)
            if not timing_valid:
                return VerifyResult(
                    passed=False,
                    reason=QuarantineReason.TIMING_CONFIG_MISMATCH.value,
                    details={"timing_mismatch": timing_error},
                    timestamp=datetime.now(),
                )
        
        # Step 1: Verify and cache baseline
        baseline_result = self.verify_baseline(baseline, config)
        if not baseline_result.passed:
            return baseline_result
        
        # Step 2: Verify optimized against baseline
        return self.verify_optimized(optimized, config)
    
    def gate_perf(
        self,
        benchmark_path: str,
    ) -> Tuple[bool, Optional[str]]:
        """Check if a benchmark is allowed to run performance measurement.
        
        Based on enforcement phase and quarantine status, determines
        whether perf measurement should proceed.
        
        Args:
            benchmark_path: Path to the benchmark file
            
        Returns:
            Tuple of (allowed, reason_if_blocked)
        """
        phase = get_enforcement_phase()
        
        if phase == EnforcementPhase.DETECT:
            # Detect mode: always allow perf, just report issues
            return True, None
        
        # Check quarantine status
        if self.quarantine.is_quarantined(benchmark_path):
            record = self.quarantine.get_quarantine_record(benchmark_path)
            reason = record.quarantine_reason.value if record else "unknown"
            
            if phase == EnforcementPhase.GATE:
                return False, f"Benchmark quarantined ({reason}) - perf blocked in GATE phase"
            else:  # QUARANTINE phase
                return False, f"Benchmark quarantined ({reason}) - excluded from perf reports"
        
        return True, None
    
    def verify_distributed(
        self,
        benchmark: Any,
        world_size: int,
        rank: int,
        config: Optional[VerifyConfig] = None,
    ) -> VerifyResult:
        """Verify a benchmark in a distributed setting.
        
        Performs verification on the local rank and gathers outputs from all
        ranks to ensure consistency. This detects:
        - Rank skipping (some ranks not executing work)
        - Output inconsistency (ranks producing different results)
        
        Args:
            benchmark: The benchmark instance
            world_size: Total number of ranks
            rank: Current rank (0 to world_size-1)
            config: Optional verification configuration
            
        Returns:
            VerifyResult with distributed verification outcome
        """
        config = config or VerifyConfig()

        def _verify_pipeline_boundaries_across_ranks(
            metadata_by_rank: Dict[int, Any],
            expected_world_size: int,
        ) -> Tuple[bool, Optional[str]]:
            if len(metadata_by_rank) != expected_world_size:
                missing = set(range(expected_world_size)) - set(metadata_by_rank.keys())
                return False, f"PIPELINE METADATA MISSING: missing ranks {sorted(missing)}"

            reference = metadata_by_rank.get(0)
            if not isinstance(reference, dict):
                return False, f"PIPELINE METADATA INVALID: rank0 metadata must be dict, got {type(reference)}"

            stages_raw = reference.get("pipeline_stages")
            boundaries_raw = reference.get("pipeline_stage_boundaries")
            if stages_raw is None:
                return False, "PIPELINE METADATA INVALID: pipeline_stages missing"
            try:
                pipeline_stages = int(stages_raw)
            except Exception:
                return False, f"PIPELINE METADATA INVALID: pipeline_stages must be int, got {type(stages_raw)}"
            if pipeline_stages < 2:
                return False, f"PIPELINE METADATA INVALID: pipeline_stages must be >=2, got {pipeline_stages}"

            if pipeline_stages > expected_world_size:
                return (
                    False,
                    f"PIPELINE METADATA INVALID: pipeline_stages ({pipeline_stages}) exceeds world_size ({expected_world_size})",
                )
            if expected_world_size % pipeline_stages != 0:
                return (
                    False,
                    f"PIPELINE METADATA INVALID: world_size ({expected_world_size}) must be a multiple of pipeline_stages ({pipeline_stages})",
                )

            if not isinstance(boundaries_raw, list):
                return False, "PIPELINE METADATA INVALID: pipeline_stage_boundaries must be a list of (start, end) pairs"
            if len(boundaries_raw) != pipeline_stages:
                return (
                    False,
                    "PIPELINE METADATA INVALID: pipeline_stage_boundaries length mismatch: "
                    f"expected {pipeline_stages}, got {len(boundaries_raw)}",
                )

            boundaries: List[Tuple[int, int]] = []
            for entry in boundaries_raw:
                if not isinstance(entry, (list, tuple)) or len(entry) != 2:
                    return False, "PIPELINE METADATA INVALID: pipeline_stage_boundaries entries must be (start, end) pairs"
                boundaries.append((int(entry[0]), int(entry[1])))

            prev_end: Optional[int] = None
            for idx, (start, end) in enumerate(boundaries):
                if start < 0:
                    return False, "PIPELINE METADATA INVALID: pipeline_stage_boundaries start must be >=0"
                if start > end:
                    return False, "PIPELINE METADATA INVALID: pipeline_stage_boundaries start must be <= end"
                if idx == 0:
                    if start != 0:
                        return False, "PIPELINE METADATA INVALID: pipeline_stage_boundaries must start at layer 0"
                else:
                    if prev_end is None:
                        return False, (
                            "PIPELINE METADATA INVALID: missing previous pipeline boundary while validating "
                            "pipeline_stage_boundaries"
                        )
                    if start != prev_end + 1:
                        return False, "PIPELINE METADATA INVALID: pipeline_stage_boundaries must be contiguous and non-overlapping"
                prev_end = end

            for meta_rank, meta in metadata_by_rank.items():
                if not isinstance(meta, dict):
                    return False, f"PIPELINE METADATA INVALID: rank {meta_rank} metadata must be dict, got {type(meta)}"
                if int(meta.get("pipeline_stages")) != pipeline_stages:
                    return False, (
                        "PIPELINE METADATA MISMATCH: pipeline_stages differs across ranks: "
                        f"rank0={pipeline_stages} rank{meta_rank}={meta.get('pipeline_stages')}"
                    )
                if meta.get("pipeline_stage_boundaries") != boundaries_raw:
                    return False, (
                        "PIPELINE METADATA MISMATCH: pipeline_stage_boundaries differs across ranks: "
                        f"rank0={boundaries_raw} rank{meta_rank}={meta.get('pipeline_stage_boundaries')}"
                    )

            return True, None

        # Step 1: Run local verification
        try:
            outputs, metrics, seed_info, _, signature, _, _ = self._run_with_seed(
                benchmark, config.seed
            )
        except Exception as e:
            return VerifyResult.fail(f"Rank {rank} execution failed: {e}")

        # Step 2: Check rank execution AFTER running (marker/output is only available post-run).
        executed, exec_error = check_rank_execution(benchmark, world_size, rank)
        if not executed:
            return VerifyResult(
                passed=False,
                reason=QuarantineReason.DISTRIBUTED_VERIFY_FAIL.value,
                details={"rank_error": exec_error, "rank": rank},
                timestamp=datetime.now(),
            )

        # Step 3: Pipeline-parallel distributed validation (outputs differ by design).
        is_pipeline_parallel = bool(signature.pipeline_stages is not None and signature.pipeline_stages > 1)
        if is_pipeline_parallel:
            metadata = {
                "pipeline_stages": signature.pipeline_stages,
                "pipeline_stage_boundaries": signature.pipeline_stage_boundaries,
            }
            gathered: Dict[int, Any] = {rank: metadata}
            if world_size > 1:
                try:
                    import torch.distributed as dist

                    if dist.is_initialized() and hasattr(dist, "all_gather_object"):
                        all_meta: List[Any] = [None] * world_size  # type: ignore[list-item]
                        dist.all_gather_object(all_meta, metadata)
                        gathered = {idx: entry for idx, entry in enumerate(all_meta) if entry is not None}
                except Exception:
                    gathered = {rank: metadata}

            if rank == 0 or len(gathered) == world_size:
                ok, msg = _verify_pipeline_boundaries_across_ranks(gathered, expected_world_size=world_size)
                if not ok:
                    return VerifyResult(
                        passed=False,
                        reason=QuarantineReason.DISTRIBUTED_VERIFY_FAIL.value,
                        details={"error": msg, "rank": rank},
                        timestamp=datetime.now(),
                    )
            sig_hash = signature.hash()
            return VerifyResult.success(
                signature_hash=sig_hash,
                seed_info=seed_info,
            )
        
        # Step 3: Gather outputs from all ranks (data-parallel, outputs should match).
        rank_outputs = gather_rank_outputs(outputs, world_size, rank)
        
        # Step 4: Verify consistency (only rank 0 has all data in distributed case)
        if rank == 0 or len(rank_outputs) == world_size:
            dist_result = verify_distributed_outputs(rank_outputs, world_size)
            
            if not dist_result.all_ranks_executed:
                return VerifyResult(
                    passed=False,
                    reason=QuarantineReason.DISTRIBUTED_VERIFY_FAIL.value,
                    details={"error": dist_result.error_message},
                    timestamp=datetime.now(),
                )
            
            if not dist_result.outputs_consistent:
                return VerifyResult(
                    passed=False,
                    reason=QuarantineReason.DISTRIBUTED_VERIFY_FAIL.value,
                    details={
                        "error": dist_result.error_message,
                        "inconsistent_ranks": dist_result.inconsistent_ranks,
                    },
                    timestamp=datetime.now(),
                )
        
        sig_hash = signature.hash()
        
        return VerifyResult.success(
            signature_hash=sig_hash,
            seed_info=seed_info,
        )
    
    def check_graph_capture_cheat(
        self,
        capture_time_ms: float,
        replay_times_ms: List[float],
        memory_during_capture_mb: float = 0.0,
    ) -> Tuple[bool, Optional[str]]:
        """Check for CUDA graph capture cheating.
        
        Detects if work is being done during graph capture rather than replay.
        This is a wrapper around the validity_checks function for convenience.
        
        Args:
            capture_time_ms: Time to capture the graph
            replay_times_ms: List of replay iteration times
            memory_during_capture_mb: Memory allocated during capture
            
        Returns:
            Tuple of (is_valid, error_message_if_cheating)
        """
        return check_graph_capture_integrity(
            capture_time_ms, 
            replay_times_ms,
            memory_during_capture_mb,
        )
