"""Exercise launch, rank receipts, and delivery ordering on real CPU tensors."""

from __future__ import annotations

import importlib
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from ch04 import symmetric_memory_perf_worker as worker
from ch04.baseline_symmetric_memory_perf_multigpu import BaselineSymmetricMemoryPerfBenchmark
from ch04.optimized_symmetric_memory_perf_multigpu import OptimizedSymmetricMemoryPerfBenchmark
from ch04.nvshmem_nccl_provenance import nccl_launch_provenance
from ch04.symmetric_memory_perf_common import (
    SYMMETRIC_MEMORY_PERF_LAUNCH_WALL_NS_ENV,
    SYMMETRIC_MEMORY_PERF_RESULT_DIR_ENV,
    make_rank_distinct_input,
)
from core.benchmark.verified_comparison import (
    VerifiedComparisonError,
    _compare_signatures,
    require_matching_python_inputs,
)
from core.benchmark.verification import hash_verification_inputs
from core.harness.benchmark_harness import BenchmarkConfig

CODE_ROOT = Path(__file__).resolve().parents[1]
ELEMENTS = 9
SIZE_MB = ELEMENTS * 4 / (1024 * 1024)
INNER_REPETITIONS = 3
INPUT_SEED = 714
WARMUP = 5
MEASURED = 3
NCCL_ENVIRONMENT = {"NCCL_ALGO": "Ring", "NCCL_PROTO": "Simple"}
NCCL_PROVENANCE = {
    "nccl_environment": NCCL_ENVIRONMENT,
    **nccl_launch_provenance("inherit", NCCL_ENVIRONMENT),
}


class _CpuEvent:
    def __init__(self, label: str, trace: list[str]) -> None:
        self.label = label
        self.trace = trace
        self.timestamp = 0

    def record(self) -> None:
        self.trace.append(self.label)
        self.timestamp = time.perf_counter_ns()

    def synchronize(self) -> None:
        assert self.timestamp

    def elapsed_time(self, end: _CpuEvent) -> float:
        return (end.timestamp - self.timestamp) / 1e6


class _CpuInboxHandle:
    backend = "CUDA"

    def __init__(self, rank: int, folder: Path, trace: list[str]) -> None:
        self.rank = rank
        self.trace = trace
        self.sample = 0
        self.buffer = self._mapped_slot(folder / f"inbox-{rank}")
        self.peer = self._mapped_slot(folder / f"inbox-{1 - rank}")

    def get_buffer(self, rank: int) -> _CpuInboxHandle:
        assert rank == 1 - self.rank
        return self

    @staticmethod
    def _mapped_slot(path: Path) -> torch.Tensor:
        return torch.from_file(str(path), shared=True, size=ELEMENTS, dtype=torch.float32)

    def barrier(self, *, channel: int) -> None:
        if channel == 0:
            self.sample += 1
            assert torch.isnan(self.buffer).all()
        self.trace.append(f"fence:{channel}")
        dist.barrier()

    def copy_(self, source: torch.Tensor, *, non_blocking: bool) -> None:
        assert non_blocking
        if self.rank == 0 and self.sample == int(os.environ["AISP_SYMMEM_TEST_OMIT_SAMPLE"]):
            self.trace.append("omitted")
            return
        self.trace.append("put")
        self.peer.copy_(source)


class _ShortenedExchangeSchedule:
    def __len__(self) -> int:
        return INNER_REPETITIONS

    def __iter__(self):
        return iter(range(INNER_REPETITIONS - 1))


def _initialize_cpu_rank(benchmark, trace: list[str]) -> torch.Tensor:
    dist.init_process_group("gloo")
    benchmark.rank, benchmark.world_size = dist.get_rank(), dist.get_world_size()
    benchmark.device = torch.device("cpu")
    benchmark._timing_pair = (_CpuEvent("start", trace), _CpuEvent("end", trace))
    benchmark._inner_iterations = INNER_REPETITIONS
    benchmark._inner_iteration_range = (
        _ShortenedExchangeSchedule() if os.environ.get("AISP_SYMMEM_TEST_SHORTEN") == "1"
        else range(INNER_REPETITIONS)
    )
    benchmark._register_exchange_workload()
    # Different prior draws in the two independently launched arms must not
    # change the source derived from the selected harness seed.
    if isinstance(benchmark, OptimizedSymmetricMemoryPerfBenchmark):
        torch.rand(7)
    return make_rank_distinct_input(ELEMENTS, benchmark.device, benchmark.rank)


class _CpuBaseline(BaselineSymmetricMemoryPerfBenchmark):
    def setup(self) -> None:
        self.tensor = _initialize_cpu_rank(self, [])
        self.recv_tensor = torch.empty_like(self.tensor)
        self._verify_input = self.tensor.clone()
        self._verify_output_buffer = torch.empty_like(self.recv_tensor)


class _CpuOptimized(OptimizedSymmetricMemoryPerfBenchmark):
    def setup(self) -> None:
        self.trace: list[str] = []
        self.local_tensor = _initialize_cpu_rank(self, self.trace)
        folder = Path(os.environ[SYMMETRIC_MEMORY_PERF_RESULT_DIR_ENV])
        self._bind_inbox(_CpuInboxHandle(self.rank, folder, self.trace))
        self._verify_input = self.local_tensor.clone()
        self._verify_output_buffer = torch.empty_like(self._inbox)

    def validate_result(self) -> str | None:
        folder = Path(os.environ[SYMMETRIC_MEMORY_PERF_RESULT_DIR_ENV])
        assert torch.equal(self.local_tensor, self._verify_input)
        assert self.local_tensor.data_ptr() != self._inbox.data_ptr()
        (folder / f"trace-{self.rank}.json").write_text(json.dumps(self.trace), encoding="utf-8")
        return super().validate_result()


def _run_rank_fixture() -> None:
    for variant, factory in (("baseline", _CpuBaseline), ("optimized", _CpuOptimized)):
        module_name, _ = worker._VARIANTS[variant]
        importlib.import_module(module_name).get_benchmark = lambda factory=factory: factory(SIZE_MB)
    worker.main()


def _launch_cpu_workers(
    tmp_path: Path,
    variant: str,
    *,
    omit: int = 0,
    shorten: bool = False,
    nccl_environment: dict[str, str] | None = None,
):
    benchmark_type = (
        BaselineSymmetricMemoryPerfBenchmark if variant == "baseline"
        else OptimizedSymmetricMemoryPerfBenchmark
    )
    parent = benchmark_type(SIZE_MB)
    parent._inner_iterations = INNER_REPETITIONS
    parent._register_exchange_workload()
    spec = parent.get_torchrun_spec(
        BenchmarkConfig(nproc_per_node=2, warmup=WARMUP, iterations=MEASURED)
    )
    result_dir = Path(spec.env[SYMMETRIC_MEMORY_PERF_RESULT_DIR_ENV])
    for rank in range(2):
        (result_dir / f"inbox-{rank}").write_bytes(bytes(ELEMENTS * 4))
    launch_ns = time.time_ns()
    inherited_environment = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith("NCCL_")
    }
    environment = {
        **inherited_environment,
        **spec.env,
        **(nccl_environment or NCCL_ENVIRONMENT),
        "CUDA_VISIBLE_DEVICES": "",
        "GLOO_SOCKET_IFNAME": "lo0" if sys.platform == "darwin" else "lo",
        SYMMETRIC_MEMORY_PERF_LAUNCH_WALL_NS_ENV: str(launch_ns),
        "AISP_SYMMEM_TEST_OMIT_SAMPLE": str(WARMUP + omit if omit else 0),
        "AISP_SYMMEM_TEST_SHORTEN": "1" if shorten else "0",
    }
    with socket.socket() as rendezvous:
        rendezvous.bind(("127.0.0.1", 0))
        rendezvous_port = rendezvous.getsockname()[1]
    command = [
        sys.executable, "-m", "torch.distributed.run", "--rdzv-backend=static", "--nproc-per-node=2",
        "--master-addr=127.0.0.1", f"--master-port={rendezvous_port}",
        "--module", "core.harness.torchrun_wrapper", "--aisp-target-script", str(Path(__file__).resolve()),
        "--aisp-expected-torch-seed", str(INPUT_SEED), *spec.script_args,
    ]
    completed = subprocess.run(command, cwd=CODE_ROOT, env=environment, text=True, capture_output=True)
    finish_ns = time.time_ns()
    (tmp_path / f"{variant}-{omit}.stdout").write_text(completed.stdout, encoding="utf-8")
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert completed.stdout.count("rank0 time_per_iter_ms:") == 1
    if variant == "optimized":
        assert "symmetric_memory_backend=CUDA" in completed.stdout
    retained = tmp_path / f"{variant}-{omit}-receipts"
    retained.mkdir()
    for path in (*result_dir.glob("rank-*.pt"), *result_dir.glob("trace-*.json")):
        shutil.copyfile(path, retained / path.name)
    return parent, result_dir, {"launch_wall_ns": launch_ns, "finish_wall_ns": finish_ns, "returncode": 0}


@pytest.mark.skipif(not dist.is_gloo_available(), reason="CPU worker lifecycle requires Gloo")
def test_worker_receipts_bind_full_ring_outputs_to_rank_sources(tmp_path: Path) -> None:
    parents = []
    for variant in ("baseline", "optimized"):
        parent, result_dir, receipt = _launch_cpu_workers(tmp_path, variant)
        parents.append(parent)
        payloads = [
            torch.load(result_dir / f"rank-{rank}.pt", weights_only=True) for rank in range(2)
        ]
        assert all(payload["input_seed"] == INPUT_SEED for payload in payloads)
        backend = "CUDA" if variant == "optimized" else None
        assert all(payload["symmetric_memory_backend"] == backend for payload in payloads)
        assert all(
            {
                "nccl_environment": payload["nccl_environment"],
                "nccl_policy": payload["nccl_policy"],
                "nccl_environment_sha256": payload["nccl_environment_sha256"],
            }
            == NCCL_PROVENANCE
            for payload in payloads
        )
        assert all(
            payload["measured_inner_repetitions"] == [INNER_REPETITIONS] * MEASURED
            for payload in payloads
        )
        assert parent.get_workload_metadata().custom_units_per_iteration == INNER_REPETITIONS
        assert not torch.equal(payloads[0]["verify_inputs"]["tensor"], payloads[1]["verify_inputs"]["tensor"])
        for rank, payload in enumerate(payloads):
            source = payloads[1 - rank]["verify_inputs"]["tensor"]
            assert torch.equal(payload["measured_outputs"], source.expand(MEASURED, -1))
            if variant == "optimized":
                trace = json.loads((result_dir / f"trace-{rank}.json").read_text())
                sample = ["fence:0", "start", *(["put"] * INNER_REPETITIONS), "fence:1", "end"]
                assert trace == sample * (WARMUP + MEASURED)
        path = result_dir / "rank-1.pt"
        missing_provenance = dict(payloads[1])
        missing_provenance.pop("nccl_environment")
        torch.save(missing_provenance, path)
        with pytest.raises(RuntimeError, match="NCCL environment is missing or invalid"):
            parent.consume_symmetric_memory_perf_child_results(**receipt)
        assert "symmetric_memory_perf_nccl" not in (parent.get_story_metadata() or {})
        assert parent.signature_equivalence_group is None

        wrong_policy = {
            **payloads[1],
            **nccl_launch_provenance("tuned", NCCL_ENVIRONMENT),
        }
        torch.save(wrong_policy, path)
        with pytest.raises(RuntimeError, match="NCCL policy mismatch"):
            parent.consume_symmetric_memory_perf_child_results(**receipt)
        assert "symmetric_memory_perf_nccl" not in (parent.get_story_metadata() or {})
        assert parent.signature_equivalence_group is None

        stale_digest = {**payloads[1], "nccl_environment_sha256": "0" * 64}
        torch.save(stale_digest, path)
        with pytest.raises(RuntimeError, match="NCCL environment digest mismatch"):
            parent.consume_symmetric_memory_perf_child_results(**receipt)
        assert "symmetric_memory_perf_nccl" not in (parent.get_story_metadata() or {})
        assert parent.signature_equivalence_group is None

        mismatched_environment = {**NCCL_ENVIRONMENT, "NCCL_PROTO": "LL"}
        mismatched_provenance = {
            **payloads[1],
            "nccl_environment": mismatched_environment,
            **nccl_launch_provenance("inherit", mismatched_environment),
        }
        torch.save(mismatched_provenance, path)
        with pytest.raises(RuntimeError, match="NCCL provenance differs across ranks"):
            parent.consume_symmetric_memory_perf_child_results(**receipt)
        assert "symmetric_memory_perf_nccl" not in (parent.get_story_metadata() or {})
        assert parent.signature_equivalence_group is None
        torch.save(payloads[1], path)

        if variant == "optimized":
            wrong_backend = {**payloads[1], "symmetric_memory_backend": "NVSHMEM"}
            torch.save(wrong_backend, path)
            with pytest.raises(RuntimeError, match="symmetric-memory backend mismatch"):
                parent.consume_symmetric_memory_perf_child_results(**receipt)
            reduced = [INNER_REPETITIONS, INNER_REPETITIONS - 1, INNER_REPETITIONS]
            torch.save({**payloads[1], "measured_inner_repetitions": reduced}, path)
            with pytest.raises(RuntimeError, match="inner exchange count mismatch"):
                parent.consume_symmetric_memory_perf_child_results(**receipt)
            torch.save(payloads[1], path)
        parent.consume_symmetric_memory_perf_child_results(**receipt)
        assert parent._symmetric_memory_perf_result_bundle == {
            "ranks": [0, 1], "input_seed": INPUT_SEED, "measured_iterations": MEASURED,
            "symmetric_memory_backend": backend, "inner_repetitions": INNER_REPETITIONS,
            "nccl_provenance": NCCL_PROVENANCE,
        }
        assert parent.get_story_metadata() == {
            "symmetric_memory_perf_nccl": NCCL_PROVENANCE,
        }
        inputs = parent.get_verify_inputs()
        assert inputs["tensor"].shape == (2, ELEMENTS)
        parent._verification_input_hashes = hash_verification_inputs(inputs)
    baseline, optimized = parents
    assert require_matching_python_inputs(baseline, optimized)["input_values_match"]
    assert torch.equal(baseline.get_verify_output(), optimized.get_verify_output())


@pytest.mark.skipif(not dist.is_gloo_available(), reason="CPU worker lifecycle requires Gloo")
def test_verified_comparison_rejects_different_observed_nccl_settings(tmp_path: Path) -> None:
    baseline, _, baseline_receipt = _launch_cpu_workers(tmp_path, "baseline")
    optimized_environment = {**NCCL_ENVIRONMENT, "NCCL_PROTO": "LL"}
    optimized, _, optimized_receipt = _launch_cpu_workers(
        tmp_path,
        "optimized",
        nccl_environment=optimized_environment,
    )
    baseline.consume_symmetric_memory_perf_child_results(**baseline_receipt)
    optimized.consume_symmetric_memory_perf_child_results(**optimized_receipt)
    baseline._verification_input_hashes = hash_verification_inputs(baseline.get_verify_inputs())
    optimized._verification_input_hashes = hash_verification_inputs(optimized.get_verify_inputs())

    assert require_matching_python_inputs(baseline, optimized)["input_values_match"]
    with pytest.raises(VerifiedComparisonError, match="signature-equivalence declarations differ"):
        _compare_signatures(baseline, optimized)


@pytest.mark.skipif(not dist.is_gloo_available(), reason="CPU worker lifecycle requires Gloo")
def test_late_missing_put_is_rejected_even_when_the_final_sample_succeeds(tmp_path: Path) -> None:
    parent, result_dir, receipt = _launch_cpu_workers(tmp_path, "optimized", omit=2)
    rank0 = torch.load(result_dir / "rank-0.pt", weights_only=True)
    rank1 = torch.load(result_dir / "rank-1.pt", weights_only=True)
    expected = rank0["verify_inputs"]["tensor"]
    assert torch.equal(rank1["measured_outputs"][0], expected)
    assert torch.isnan(rank1["measured_outputs"][1]).all()
    assert torch.equal(rank1["measured_outputs"][2], expected)
    with pytest.raises(RuntimeError, match="sample 2 at rank 1.*sender rank 0"):
        parent.consume_symmetric_memory_perf_child_results(**receipt)
    assert result_dir.is_dir()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="CPU worker lifecycle requires Gloo")
@pytest.mark.parametrize("variant", ("baseline", "optimized"))
def test_shortened_exchange_is_rejected_even_if_the_last_value_matches(tmp_path: Path, variant: str) -> None:
    parent, result_dir, receipt = _launch_cpu_workers(tmp_path, variant, shorten=True)
    rank0 = torch.load(result_dir / "rank-0.pt", weights_only=True)
    rank1 = torch.load(result_dir / "rank-1.pt", weights_only=True)
    expected = rank0["verify_inputs"]["tensor"].expand(MEASURED, -1)
    assert torch.equal(rank1["measured_outputs"], expected)
    assert rank1["measured_inner_repetitions"] == [INNER_REPETITIONS - 1] * MEASURED
    with pytest.raises(RuntimeError, match="inner exchange count mismatch"):
        parent.consume_symmetric_memory_perf_child_results(**receipt)


@pytest.mark.parametrize(
    ("handle", "error"),
    [
        (SimpleNamespace(backend="NVSHMEM", barrier=lambda **kwargs: None), "requires the CUDA backend"),
        (SimpleNamespace(backend="CUDA", barrier=None), "has no device barrier"),
    ],
)
def test_perf_inbox_refuses_backend_without_cuda_barrier(handle, error: str) -> None:
    benchmark = OptimizedSymmetricMemoryPerfBenchmark(SIZE_MB)
    with pytest.raises(RuntimeError, match=error):
        benchmark._bind_inbox(handle)
    assert benchmark.handle is None


if __name__ == "__main__":
    _run_rank_fixture()
