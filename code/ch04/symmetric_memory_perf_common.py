"""Shared helpers for the distributed symmetric-memory performance pair."""

from __future__ import annotations

import copy
import os
import shutil
import tempfile
import time
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import torch

from ch04.nvshmem_nccl_provenance import nccl_launch_provenance
from core.benchmark.verification import InputSignature, coerce_input_signature
from core.optimization.symmetric_memory_patch import require_cuda_symmetric_memory_barrier

SYMMETRIC_MEMORY_PERF_BASELINE_NVTX_RANGE = (
    "transfer_sync:symmetric_memory_perf_nccl_p2p"
)
SYMMETRIC_MEMORY_PERF_OPTIMIZED_NVTX_RANGE = (
    "transfer_async:symmetric_memory_perf_peer_copy"
)
SYMMETRIC_MEMORY_PERF_RESULT_CALLBACK = (
    "consume_symmetric_memory_perf_child_results"
)
SYMMETRIC_MEMORY_PERF_RESULT_DIR_ENV = "AISP_SYMMETRIC_MEMORY_PERF_RESULT_DIR"
SYMMETRIC_MEMORY_PERF_RESULT_TOKEN_ENV = "AISP_SYMMETRIC_MEMORY_PERF_RESULT_TOKEN"
SYMMETRIC_MEMORY_PERF_VARIANT_ENV = "AISP_SYMMETRIC_MEMORY_PERF_VARIANT"
SYMMETRIC_MEMORY_PERF_LAUNCH_WALL_NS_ENV = "AISP_TORCHRUN_RESULT_LAUNCH_WALL_NS"
SYMMETRIC_MEMORY_PERF_RESULT_SCHEMA = "aisp.symmetric-memory-perf.child-result.v4"
SYMMETRIC_MEMORY_PERF_NCCL_POLICY = "inherit"


def observe_symmetric_memory_perf_nccl_provenance() -> dict[str, Any]:
    """Record the worker's NCCL environment after initialization and timing."""
    environment = dict(
        sorted(
            (name, value)
            for name, value in os.environ.items()
            if name.startswith("NCCL_")
        )
    )
    return {
        "nccl_environment": environment,
        **nccl_launch_provenance(SYMMETRIC_MEMORY_PERF_NCCL_POLICY, environment),
    }


def _validate_symmetric_memory_perf_nccl_provenance(
    payload: dict[str, Any],
    *,
    path: Path,
) -> dict[str, Any]:
    environment = payload.get("nccl_environment")
    if not isinstance(environment, dict) or any(
        not isinstance(name, str)
        or not name.startswith("NCCL_")
        or not isinstance(value, str)
        for name, value in environment.items()
    ):
        raise RuntimeError(f"Child-result NCCL environment is missing or invalid at {path}")
    canonical_environment = dict(sorted(environment.items()))
    policy = payload.get("nccl_policy")
    if policy != SYMMETRIC_MEMORY_PERF_NCCL_POLICY:
        raise RuntimeError(f"Child-result NCCL policy mismatch at {path}")
    observed_digest = payload.get("nccl_environment_sha256")
    expected = nccl_launch_provenance(policy, canonical_environment)
    if observed_digest != expected["nccl_environment_sha256"]:
        raise RuntimeError(f"Child-result NCCL environment digest mismatch at {path}")
    return {
        "nccl_environment": canonical_environment,
        **expected,
    }


def rank_source_seed(device: torch.device) -> int:
    """Read the harness seed for the device that owns the source."""
    if device.type == "cuda":
        with torch.cuda.device(device):
            return torch.cuda.initial_seed()
    return torch.initial_seed()


def make_rank_distinct_input(numel: int, device: torch.device, rank: int) -> torch.Tensor:
    """Build the same rank source in each independently launched arm."""
    generator = torch.Generator(device=device).manual_seed(rank_source_seed(device))
    source = torch.randn(numel, device=device, dtype=torch.float32, generator=generator)
    return source.add_(float(rank))


class SymmetricMemoryPerfChildResultMixin:
    """Transport fresh, measured worker outputs back to a torchrun parent."""

    numel: int
    _inner_iterations: int
    _symmetric_memory_perf_result_context: dict[str, Any] | None = None
    _symmetric_memory_perf_result_bundle: dict[str, Any] | None = None
    _symmetric_memory_perf_nccl_provenance: dict[str, Any] | None = None
    signature_equivalence_group: str | None = None
    signature_equivalence_ignore_fields: tuple[str, ...] | None = None

    def _register_exchange_workload(self) -> None:
        self.register_workload_metadata(  # type: ignore[attr-defined]
            requests_per_iteration=1.0,
            custom_units_per_iteration=float(self._inner_iterations),
            custom_unit_name="ring exchanges",
        )

    def prepare_symmetric_memory_perf_child_result(
        self,
        *,
        variant: str,
        world_size: int,
        measured_iterations: int,
    ) -> dict[str, str]:
        if variant not in {"baseline", "optimized"}:
            raise ValueError(f"Unsupported symmetric-memory perf variant: {variant!r}")
        if world_size < 2:
            raise ValueError("Symmetric-memory perf requires world_size >= 2. Set --nproc-per-node to at least 2.")
        if measured_iterations <= 0:
            raise ValueError("Symmetric-memory perf requires measured iterations")

        result_dir = Path(tempfile.mkdtemp(prefix="aisp-symmetric-memory-perf-result-"))
        token = uuid.uuid4().hex
        self._symmetric_memory_perf_result_context = {
            "result_dir": result_dir,
            "token": token,
            "variant": variant,
            "world_size": int(world_size),
            "measured_iterations": int(measured_iterations),
            "inner_repetitions": self._inner_iterations,
            "retention": "pending-child-result",
        }
        self._symmetric_memory_perf_result_bundle = None
        self._symmetric_memory_perf_nccl_provenance = None
        self.signature_equivalence_group = None
        self.signature_equivalence_ignore_fields = None
        for attribute in (
            "_subprocess_verify_output",
            "_subprocess_output_tolerance",
            "_subprocess_input_signature",
            "_subprocess_verify_inputs",
        ):
            if hasattr(self, attribute):
                delattr(self, attribute)
        return {
            SYMMETRIC_MEMORY_PERF_RESULT_DIR_ENV: str(result_dir),
            SYMMETRIC_MEMORY_PERF_RESULT_TOKEN_ENV: token,
            SYMMETRIC_MEMORY_PERF_VARIANT_ENV: variant,
        }

    def consume_symmetric_memory_perf_child_results(
        self,
        *,
        launch_wall_ns: int,
        finish_wall_ns: int,
        returncode: int,
        **_: Any,
    ) -> None:
        context = self._symmetric_memory_perf_result_context
        if context is None:
            raise RuntimeError(
                "Symmetric-memory perf child-result callback has no launch context"
            )
        result_dir = cast(Path, context["result_dir"])
        if returncode != 0:
            context["retention"] = "retained-child-failure"
            raise RuntimeError(
                "Symmetric-memory perf child-result callback requires a clean child "
                f"exit; artifacts retained at {result_dir}"
            )

        expected_world_size = int(context["world_size"])
        expected_iterations = int(context["measured_iterations"])
        expected_repetitions = [int(context["inner_repetitions"])] * expected_iterations
        expected_backend = "CUDA" if context["variant"] == "optimized" else None
        paths = sorted(result_dir.glob("rank-*.pt"))
        if len(paths) != expected_world_size:
            context["retention"] = "retained-incomplete-rank-quorum"
            raise RuntimeError(
                "Symmetric-memory perf child-result rank quorum is incomplete: "
                f"expected {expected_world_size}, found {len(paths)}; "
                f"artifacts retained at {result_dir}"
            )

        context["retention"] = "retained-child-validation-failure"
        payloads: list[dict[str, Any]] = []
        seen_ranks: set[int] = set()
        nccl_provenance_by_rank: dict[int, dict[str, Any]] = {}
        for path in paths:
            payload = torch.load(path, map_location="cpu", weights_only=True)
            if not isinstance(payload, dict):
                raise RuntimeError(f"Invalid child-result payload at {path}")
            if payload.get("schema") != SYMMETRIC_MEMORY_PERF_RESULT_SCHEMA:
                raise RuntimeError(f"Invalid child-result schema at {path}")
            if payload.get("token") != context["token"]:
                raise RuntimeError(f"Child-result token mismatch at {path}")
            if payload.get("variant") != context["variant"]:
                raise RuntimeError(f"Child-result variant mismatch at {path}")
            if (
                "symmetric_memory_backend" not in payload
                or payload["symmetric_memory_backend"] != expected_backend
            ):
                raise RuntimeError(f"Child-result symmetric-memory backend mismatch at {path}")
            repetitions = payload.get("measured_inner_repetitions")
            if (
                not isinstance(repetitions, list)
                or any(type(count) is not int for count in repetitions)
                or repetitions != expected_repetitions
            ):
                raise RuntimeError(f"Child-result inner exchange count mismatch at {path}")
            if int(payload.get("world_size", -1)) != expected_world_size:
                raise RuntimeError(f"Child-result world-size mismatch at {path}")
            rank = int(payload.get("rank", -1))
            if (
                rank < 0 or rank >= expected_world_size or rank in seen_ranks
                or path.name != f"rank-{rank}.pt"
            ):
                raise RuntimeError(f"Invalid or duplicate child-result rank at {path}")
            seen_ranks.add(rank)
            nccl_provenance_by_rank[rank] = _validate_symmetric_memory_perf_nccl_provenance(
                payload,
                path=path,
            )
            created_wall_ns = int(payload.get("created_wall_ns", 0))
            if not launch_wall_ns <= created_wall_ns <= finish_wall_ns:
                raise RuntimeError(f"Stale child-result payload at {path}")
            if int(payload.get("launch_wall_ns", 0)) != int(launch_wall_ns):
                raise RuntimeError(f"Child-result launch identity mismatch at {path}")
            verify_inputs = payload.get("verify_inputs")
            measured_outputs = payload.get("measured_outputs")
            if not isinstance(verify_inputs, dict) or set(verify_inputs) != {"tensor"}:
                raise RuntimeError(f"Child-result inputs are missing at {path}")
            if not all(isinstance(value, torch.Tensor) for value in verify_inputs.values()):
                raise RuntimeError(f"Child-result inputs must be tensors at {path}")
            verify_input = verify_inputs["tensor"]
            if verify_input.shape != (self.numel,) or verify_input.dtype != torch.float32:
                raise RuntimeError(f"Child-result did not retain the full float32 source at {path}")
            if (
                not isinstance(measured_outputs, torch.Tensor)
                or measured_outputs.shape != (expected_iterations, self.numel)
                or measured_outputs.dtype != verify_input.dtype
            ):
                raise RuntimeError(f"Child-result measured output coverage mismatch at {path}")
            payloads.append(payload)

        payloads.sort(key=lambda payload: int(payload["rank"]))
        rank0 = payloads[0]
        nccl_provenance = nccl_provenance_by_rank[0]
        for rank in range(1, expected_world_size):
            if nccl_provenance_by_rank[rank] != nccl_provenance:
                raise RuntimeError(
                    "Child-result NCCL provenance differs across ranks at "
                    f"rank {rank}"
                )
        input_seed = rank0.get("input_seed")
        if type(input_seed) is not int or any(
            payload.get("input_seed") != input_seed for payload in payloads
        ):
            raise RuntimeError("Symmetric-memory perf ranks did not use the same input seed")
        signature: InputSignature | None = None
        for rank, payload in enumerate(payloads):
            path = result_dir / f"rank-{rank}.pt"
            rank_signature = coerce_input_signature(payload["input_signature"])
            signature_errors = rank_signature.validate(strict=True)
            if signature_errors:
                raise RuntimeError(
                    f"Invalid symmetric-memory perf input signature at rank {rank}: "
                    f"{signature_errors[0]}"
                )
            if rank_signature.world_size != expected_world_size:
                raise RuntimeError(
                    f"Child-result signature world-size mismatch at rank {rank}"
                )
            verify_input = payload["verify_inputs"]["tensor"]
            measured_outputs = payload["measured_outputs"]
            verify_output = measured_outputs[-1]
            if rank_signature.shapes != {
                "tensor": tuple(verify_input.shape),
                "output": tuple(verify_output.shape),
            }:
                raise RuntimeError(f"Child-result signature shape mismatch at rank {rank}")
            if rank_signature.dtypes != {
                "tensor": str(verify_input.dtype).removeprefix("torch."),
                "output": str(verify_output.dtype).removeprefix("torch."),
            }:
                raise RuntimeError(f"Child-result signature dtype mismatch at rank {rank}")
            if signature is None:
                signature = rank_signature
            elif not signature.matches(rank_signature):
                raise RuntimeError(
                    f"Child-result input signatures differ across ranks at rank {rank}"
                )

            if payload.get("output_tolerance") != [0.0, 0.0]:
                raise RuntimeError(f"Child-result peer transfers require exact output equality at {path}")
            sender_rank = (rank - 1) % expected_world_size
            sender_input = payloads[sender_rank]["verify_inputs"]["tensor"]
            if torch.equal(verify_input, sender_input):
                raise RuntimeError(
                    f"Child-result sources for rank {rank} and sender rank {sender_rank} are identical"
                )
            for sample, observed in enumerate(measured_outputs, start=1):
                if not torch.equal(observed, sender_input):
                    raise RuntimeError(
                        f"Child-result sample {sample} at rank {rank} does not match "
                        f"the immutable source of sender rank {sender_rank}. "
                        f"Artifacts retained at {result_dir}"
                    )
        if signature is None:
            raise RuntimeError("Symmetric-memory perf input signature is missing")
        sources = torch.stack([payload["verify_inputs"]["tensor"] for payload in payloads])
        received = torch.stack([payload["measured_outputs"][-1] for payload in payloads])
        self._subprocess_verify_inputs = {"tensor": sources}
        self._subprocess_verify_output = received
        self._subprocess_output_tolerance = (0.0, 0.0)
        self._subprocess_input_signature = replace(
            signature,
            batch_size=expected_world_size,
            shapes={"tensor": tuple(sources.shape), "output": tuple(received.shape)},
            ranks=list(range(expected_world_size)),
        )
        self._symmetric_memory_perf_nccl_provenance = copy.deepcopy(nccl_provenance)
        self.signature_equivalence_group = (
            "ch04.symmetric-memory-perf.nccl.v1/"
            f"{nccl_provenance['nccl_policy']}/"
            f"{nccl_provenance['nccl_environment_sha256']}"
        )
        self.signature_equivalence_ignore_fields = ()
        self._symmetric_memory_perf_result_bundle = {
            "ranks": sorted(seen_ranks),
            "input_seed": input_seed,
            "measured_iterations": expected_iterations,
            "inner_repetitions": context["inner_repetitions"],
            "symmetric_memory_backend": rank0["symmetric_memory_backend"],
            "nccl_provenance": copy.deepcopy(nccl_provenance),
        }
        try:
            shutil.rmtree(result_dir)
        except OSError:
            context["retention"] = "retained-cleanup-failure"
        else:
            context["retention"] = "cleaned-after-success"

    def require_symmetric_memory_perf_child_result(self) -> None:
        if self._symmetric_memory_perf_result_bundle is None:
            context = self._symmetric_memory_perf_result_context
            retained = context.get("result_dir") if context else "unavailable"
            raise RuntimeError(
                "Symmetric-memory perf verification requires a fresh measured child "
                f"result; retained path: {retained}"
            )

    def get_verify_inputs(self) -> dict[str, torch.Tensor]:
        if self._symmetric_memory_perf_result_bundle is not None:
            return dict(self._subprocess_verify_inputs)
        return super().get_verify_inputs()  # type: ignore[misc]

    def get_verify_output(self) -> torch.Tensor:
        if self._symmetric_memory_perf_result_bundle is not None:
            return self._subprocess_verify_output.detach().clone()
        return super().get_verify_output()  # type: ignore[misc]

    def get_input_signature(self) -> InputSignature:
        if self._symmetric_memory_perf_result_bundle is not None:
            return self._subprocess_input_signature
        return super().get_input_signature()  # type: ignore[misc]

    def get_output_tolerance(self) -> tuple[float, float]:
        if self._symmetric_memory_perf_result_bundle is not None:
            return self._subprocess_output_tolerance
        return super().get_output_tolerance()  # type: ignore[misc]

    def get_story_metadata(self) -> dict[str, Any] | None:
        getter = getattr(super(), "get_story_metadata", None)
        existing = getter() if callable(getter) else None
        if self._symmetric_memory_perf_nccl_provenance is None:
            return existing
        return {
            **(existing or {}),
            "symmetric_memory_perf_nccl": copy.deepcopy(
                self._symmetric_memory_perf_nccl_provenance
            ),
        }


def write_symmetric_memory_perf_child_result(
    benchmark: Any,
    *,
    variant: str,
    rank: int,
    world_size: int,
    measured_outputs: list[torch.Tensor],
    measured_inner_repetitions: list[int],
    nccl_provenance: dict[str, Any],
) -> None:
    result_dir_value = os.environ.get(SYMMETRIC_MEMORY_PERF_RESULT_DIR_ENV)
    token = os.environ.get(SYMMETRIC_MEMORY_PERF_RESULT_TOKEN_ENV)
    expected_variant = os.environ.get(SYMMETRIC_MEMORY_PERF_VARIANT_ENV)
    launch_wall_ns = os.environ.get(SYMMETRIC_MEMORY_PERF_LAUNCH_WALL_NS_ENV)
    if not result_dir_value or not token or not expected_variant or not launch_wall_ns:
        raise RuntimeError("Symmetric-memory perf child-result environment is incomplete")
    if expected_variant != variant:
        raise RuntimeError(
            f"Symmetric-memory perf child variant mismatch: {expected_variant!r} != {variant!r}"
        )

    backend = None
    if variant == "optimized":
        require_cuda_symmetric_memory_barrier(benchmark.handle)
        backend = benchmark.handle.backend
    source_inputs = benchmark.get_verify_inputs()
    verify_inputs = {
        name: tensor.detach().cpu()
        for name, tensor in source_inputs.items()
    }
    result_dir = Path(result_dir_value)
    result_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": SYMMETRIC_MEMORY_PERF_RESULT_SCHEMA,
        "token": token,
        "variant": variant,
        "rank": int(rank),
        "world_size": int(world_size),
        "launch_wall_ns": int(launch_wall_ns),
        "created_wall_ns": time.time_ns(),
        "input_seed": rank_source_seed(source_inputs["tensor"].device),
        "symmetric_memory_backend": backend,
        "verify_inputs": verify_inputs,
        "measured_outputs": torch.stack(measured_outputs),
        "measured_inner_repetitions": measured_inner_repetitions,
        **copy.deepcopy(nccl_provenance),
        "input_signature": benchmark.get_input_signature().to_dict(),
        "output_tolerance": list(benchmark.get_output_tolerance()),
    }
    temporary_path = result_dir / f".rank-{rank}-{os.getpid()}.tmp"
    destination = result_dir / f"rank-{rank}.pt"
    torch.save(payload, temporary_path)
    os.replace(temporary_path, destination)
