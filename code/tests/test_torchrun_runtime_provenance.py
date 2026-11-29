from __future__ import annotations

import base64
import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import core.harness.torchrun_runtime_provenance as runtime_transport
from core.harness import benchmark_harness as harness_module
from core.harness import torchrun_wrapper
from core.harness.run_benchmarks import _record_baseline_device, _record_torchrun_hardware
from core.benchmark.models import BenchmarkRun
from core.benchmark.run_manifest import RuntimeProvenance, TorchrunMeasuredDevice, capture_runtime_provenance
from core.benchmark.runtime_comparison import compare_executed_runtime_provenance
from core.harness.benchmark_harness import (
    BaseBenchmark,
    BenchmarkConfig,
    BenchmarkHarness,
    LaunchVia,
    TorchrunLaunchSpec,
)
from core.harness.torchrun_runtime_provenance import (
    TORCHRUN_RUNTIME_PROVENANCE_PREFIX,
    TORCHRUN_RUNTIME_PROVENANCE_SCHEMA,
    TorchrunRuntimeProvenanceError,
    format_torchrun_runtime_provenance_frames,
    parse_torchrun_runtime_provenance_stdout,
)

CODE_ROOT = Path(__file__).resolve().parents[1]
TEST_PIPE_BUF = 512


class _TorchrunHarnessSmokeBenchmark(BaseBenchmark):
    allow_cpu = True

    def __init__(self, target: Path, marker_dir: Path) -> None:
        super().__init__()
        self.name = "runtime-provenance-harness-smoke"
        self._target = target
        self._marker_dir = marker_dir
        self._input = torch.tensor([1.0])
        self._output = self._input + 1.0

    def benchmark_fn(self) -> None:
        self._output = self._input + 1.0

    def get_torchrun_spec(self, config: BenchmarkConfig | None = None) -> TorchrunLaunchSpec:
        return TorchrunLaunchSpec(
            script_path=self._target,
            script_args=[str(self._marker_dir)],
            parse_rank0_only=False,
            name=self.name,
        )

    def get_verify_inputs(self) -> dict[str, torch.Tensor]:
        return {"input": self._input}

    def get_verify_output(self) -> torch.Tensor:
        return self._output

    def get_input_signature(self) -> dict[str, object]:
        return {"shape": tuple(self._input.shape), "dtype": str(self._input.dtype)}

    def get_output_tolerance(self) -> tuple[float, float]:
        return (0.0, 0.0)


def _cpu_environment() -> dict[str, str]:
    environment = os.environ.copy()
    for name in (
        "RANK",
        "WORLD_SIZE",
        "LOCAL_RANK",
        "LOCAL_WORLD_SIZE",
        "MASTER_ADDR",
        "MASTER_PORT",
    ):
        environment.pop(name, None)
    environment["CUDA_VISIBLE_DEVICES"] = ""
    environment["OMP_NUM_THREADS"] = "1"
    prior_pythonpath = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = (
        str(CODE_ROOT)
        if not prior_pythonpath
        else os.pathsep.join((str(CODE_ROOT), prior_pythonpath))
    )
    return environment


def _wrapper_command(target: Path, *, emit: bool) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "core.harness.torchrun_wrapper",
        "--aisp-target-script",
        str(target),
        "--aisp-expected-torch-seed",
        "42",
    ]
    if emit:
        command.append("--aisp-emit-runtime-provenance")
    return command


def _frames(
    snapshot: RuntimeProvenance,
    *,
    local_rank: int = 0,
    rank: int = 0,
    world_size: int = 1,
    local_world_size: int = 1,
    pipe_buf: int = TEST_PIPE_BUF,
) -> tuple[bytes, ...]:
    return format_torchrun_runtime_provenance_frames(
        snapshot,
        local_rank=local_rank,
        rank=rank,
        world_size=world_size,
        local_world_size=local_world_size,
        pipe_buf=pipe_buf,
    )


def _record(snapshot: RuntimeProvenance, **metadata: int) -> str:
    return b"".join(_frames(snapshot, **metadata)).decode("utf-8")


def _unchecked_single_frame(
    snapshot: RuntimeProvenance,
    *,
    envelope_process_id: int,
) -> str:
    runtime_json = json.dumps(
        snapshot.model_dump(mode="json"),
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    payload = {
        "s": TORCHRUN_RUNTIME_PROVENANCE_SCHEMA,
        "r": 0,
        "lr": 0,
        "ws": 1,
        "lws": 1,
        "p": envelope_process_id,
        "i": 0,
        "n": 1,
        "h": hashlib.sha256(runtime_json).hexdigest(),
        "d": base64.b64encode(runtime_json).decode("ascii"),
    }
    return (
        TORCHRUN_RUNTIME_PROVENANCE_PREFIX
        + json.dumps(payload, separators=(",", ":"), sort_keys=True)
        + "\n"
    )


def _unused_loopback_endpoint() -> str:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return f"127.0.0.1:{listener.getsockname()[1]}"


def test_real_cpu_wrapper_emits_child_snapshot_and_parser_cleans_stdout(tmp_path: Path) -> None:
    target = tmp_path / "successful_target.py"
    target.write_text(
        "import os\n" "print(f'child diagnostic pid={os.getpid()}', flush=True)\n",
        encoding="utf-8",
    )

    completed = subprocess.run(
        _wrapper_command(target, emit=True),
        cwd=CODE_ROOT,
        env=_cpu_environment(),
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert completed.returncode == 0, completed.stderr
    parsed = parse_torchrun_runtime_provenance_stdout(
        completed.stdout,
        expected_local_ranks={0},
        target="cpu",
    )
    assert parsed.raw_stdout == completed.stdout
    assert parsed.clean_stdout.startswith("child diagnostic pid=")
    assert TORCHRUN_RUNTIME_PROVENANCE_PREFIX not in parsed.clean_stdout
    assert parsed.primary_snapshot.process_id > 0
    assert parsed.primary_snapshot.process_id != os.getpid()
    assert parsed.primary_snapshot.python_executable == sys.executable
    assert parsed.execution_process_ids == {0: parsed.primary_snapshot.process_id}
    unattributed = parsed.measured_hardware()
    assert unattributed.hardware_key is None
    assert "lack a measured device receipt" in unattributed.error
    record_lines = [
        line
        for line in completed.stdout.splitlines()
        if line.startswith(TORCHRUN_RUNTIME_PROVENANCE_PREFIX)
    ]
    assert record_lines
    pipe_buf = os.pathconf(CODE_ROOT, "PC_PIPE_BUF")
    assert all(len((line + "\n").encode("utf-8")) <= pipe_buf for line in record_lines)


def test_large_complete_inventory_round_trips_over_bounded_atomic_frames() -> None:
    snapshot = capture_runtime_provenance()
    library_versions = dict(snapshot.library_versions)
    library_versions.update(
        {
            f"synthetic-performance-library-{index:03d}": f"2026.9.{index}+{'x' * 48}"
            for index in range(160)
        }
    )
    shadowed_library_versions = dict(snapshot.shadowed_library_versions)
    shadowed_library_versions.update(
        {
            f"synthetic-performance-library-{index:03d}": [
                f"/opt/alternate-environments/{index:03d}/site-packages"
            ]
            for index in range(16)
        }
    )
    large_snapshot = snapshot.model_copy(
        update={
            "library_versions": library_versions,
            "library_versions_complete": True,
            "shadowed_library_versions": shadowed_library_versions,
        }
    )

    frames = _frames(large_snapshot)

    assert len(frames) > 2
    assert all(len(frame) <= TEST_PIPE_BUF for frame in frames)
    midpoint = len(frames) // 2
    stdout = (
        "before receipt\n"
        + b"".join(frames[:midpoint]).decode("utf-8")
        + "ordinary diagnostic\n"
        + b"".join(frames[midpoint:]).decode("utf-8")
        + "after receipt\n"
    )
    parsed = parse_torchrun_runtime_provenance_stdout(
        stdout,
        expected_local_ranks={0},
        target="cpu",
    )
    assert parsed.clean_stdout == "before receipt\nordinary diagnostic\nafter receipt\n"
    assert parsed.primary_snapshot.model_dump(mode="json") == large_snapshot.model_dump(mode="json")
    assert parsed.execution_process_ids == {0: large_snapshot.process_id}


@pytest.mark.parametrize(
    ("ordinals", "uuids", "models", "world_size", "key", "error"),
    [
        ((1, 0), (1, 2), ("NVIDIA B200", "NVIDIA B200"), 2, "2x_b200", None),
        ((0, 0), (1, 2), ("NVIDIA B200", "NVIDIA B200"), 2, "2x_b200", None),
        ((0, 1), (1, 1), ("NVIDIA B200", "NVIDIA B200"), 2, None, "same GPU UUID"),
        ((0, 1), (1, 2), ("NVIDIA B200", "NVIDIA H100"), 2, None, "different GPU models"),
        ((0, 1), (1, 2), ("NVIDIA B200", "NVIDIA B200"), 4, None, "one node"),
    ],
    ids=["rank-remap", "same-logical-ordinal", "duplicate-physical-device", "mixed-model", "partial-node"],
)
def test_torchrun_hardware_uses_the_checksum_framed_rank_device_roster(
    ordinals, uuids, models, world_size, key, error,
) -> None:
    # These are serialized GPU identity fixtures. No CUDA operations are run.
    snapshot = capture_runtime_provenance()
    stdout = ""
    for local_rank, (ordinal, uuid, model) in enumerate(zip(ordinals, uuids, models, strict=True)):
        device = TorchrunMeasuredDevice(
            device_type="cuda",
            ordinal=ordinal,
            uuid=f"GPU-00000000-0000-0000-0000-{uuid:012x}",
            model=model,
        )
        runtime = snapshot.model_copy(update={
            "process_id": snapshot.process_id + local_rank,
            "torchrun_measured_device": device,
        })
        stdout += _record(
            runtime, local_rank=local_rank, rank=world_size - 2 + local_rank,
            world_size=world_size, local_world_size=2,
        )
    parsed = parse_torchrun_runtime_provenance_stdout(
        stdout, expected_local_ranks={0, 1}, target="cpu",
    )
    hardware = parsed.measured_hardware()
    assert hardware.hardware_key == key
    assert [device.ordinal for device in hardware.devices_by_rank.values()] == list(ordinals)
    if error is None:
        assert hardware.error is None
    else:
        assert error in hardware.error


@pytest.mark.parametrize(
    "alteration", (None, "absent", "wrong-lock-ordinal", "other-measured-gpu", "unwitnessed"),
)
def test_torchrun_clock_lock_must_cover_the_measured_gpu(alteration: str | None) -> None:
    # Serialize representative full GPU receipts without executing CUDA work.
    snapshot = capture_runtime_provenance()
    locked = TorchrunMeasuredDevice(
        device_type="cuda", ordinal=0, uuid="GPU-00000000-0000-0000-0000-000000000001", model="NVIDIA B200",
    )
    snapshot.torchrun_clock_lock_device = locked
    snapshot.torchrun_measured_device = locked
    if alteration == "absent":
        snapshot.torchrun_clock_lock_device = None
    elif alteration == "wrong-lock-ordinal":
        snapshot.torchrun_clock_lock_device = locked.model_copy(update={"ordinal": 1})
    elif alteration == "other-measured-gpu":
        snapshot.torchrun_measured_device = locked.model_copy(
            update={"uuid": "GPU-00000000-0000-0000-0000-000000000002"},
        )
    elif alteration == "unwitnessed":
        snapshot.torchrun_measured_device = None
    stdout = _record(snapshot)

    if alteration in (None, "unwitnessed"):
        parsed = parse_torchrun_runtime_provenance_stdout(
            stdout, expected_local_ranks={0}, target="cpu", require_clock_lock=True,
        )
        assert parsed.primary_snapshot.torchrun_clock_lock_device == locked
        hardware = parsed.measured_hardware()
        if alteration == "unwitnessed":
            assert hardware.hardware_key is None
            assert "lack a measured device receipt" in hardware.error
        else:
            assert hardware.hardware_key == "b200"
    else:
        with pytest.raises(TorchrunRuntimeProvenanceError, match="clock lock"):
            parse_torchrun_runtime_provenance_stdout(
                stdout, expected_local_ranks={0}, target="cpu", require_clock_lock=True,
            )


@pytest.mark.parametrize("measured_type", (None, "cpu"))
def test_clocks_locked_cuda_target_keeps_no_cuda_witness_unattributed(measured_type: str | None) -> None:
    # Exercise CUDA receipt parsing without initializing CUDA.
    snapshot = capture_runtime_provenance().model_copy(update={
        "cuda_available": True,
        "driver_version": "580.126.09",
        "cuda_version": "13.0",
        "cudnn_version": "9.10.2",
        "torchrun_measured_device": (
            TorchrunMeasuredDevice(device_type="cpu") if measured_type == "cpu" else None
        ),
        "torchrun_clock_lock_device": TorchrunMeasuredDevice(
            device_type="cuda", ordinal=0, uuid="GPU-00000000-0000-0000-0000-000000000001",
            model="NVIDIA B200",
        ),
    })
    stdout = _record(snapshot)

    parsed = parse_torchrun_runtime_provenance_stdout(
        stdout, expected_local_ranks={0}, target="cuda", require_clock_lock=True,
    )

    evidence = parsed.measured_hardware()
    assert evidence.hardware_key is None
    assert evidence.error == (
        "CUDA torchrun target only recorded CPU tensors" if measured_type == "cpu"
        else "One or more torchrun ranks lack a measured device receipt"
    )


def test_wrapper_observes_lock_identity_before_running_target(monkeypatch: pytest.MonkeyPatch) -> None:
    locked = TorchrunMeasuredDevice(
        device_type="cuda", ordinal=1, uuid="GPU-00000000-0000-0000-0000-000000000002", model="NVIDIA B200",
    )
    steps = []

    @contextmanager
    def lock_clocks(*, device, sm_clock_mhz, mem_clock_mhz, borrow_only):
        assert device == 1
        assert borrow_only
        steps.append("lock")
        yield
        steps.append("restore")

    def observe(device):
        assert device == torch.device("cuda", 1)
        steps.append("observe")
        return locked

    def emit(*, local_rank, measured_devices, clock_lock_device):
        assert local_rank == 1
        assert clock_lock_device == locked
        steps.append("emit")

    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setenv("AISP_LOCK_GPU_CLOCKS", "1")
    monkeypatch.setenv("AISP_BORROW_GPU_CLOCKS", "1")
    monkeypatch.setenv("AISP_RAMP_GPU_CLOCKS", "0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(torch.cuda, "initial_seed", lambda: 42)
    monkeypatch.setattr(torchrun_wrapper, "_set_seeds", lambda seed: None)
    monkeypatch.setattr(torchrun_wrapper, "_apply_backend_policy", lambda deterministic: None)
    monkeypatch.setattr(torchrun_wrapper, "_run_profiled_target", lambda *args: steps.append("target"))
    monkeypatch.setattr(torchrun_wrapper, "observe_torchrun_device", observe)
    monkeypatch.setattr(torchrun_wrapper, "emit_torchrun_runtime_provenance", emit)
    monkeypatch.setattr(harness_module, "lock_gpu_clocks", lock_clocks)

    torchrun_wrapper.main([
        "--aisp-target-module", "test_worker", "--aisp-expected-torch-seed", str(torch.initial_seed()),
        "--aisp-expected-cuda-seed", "42", "--aisp-emit-runtime-provenance",
    ])

    assert steps == ["lock", "observe", "target", "restore", "emit"]


def test_cancelled_torchrun_rank_unwinds_clock_context() -> None:
    original = signal.getsignal(signal.SIGTERM)
    observed = []

    @contextmanager
    def clocks():
        try:
            yield
        finally:
            observed.append("restored")

    with pytest.raises(SystemExit) as error:
        with torchrun_wrapper.unwind_on_process_termination(), clocks():
            os.kill(os.getpid(), signal.SIGTERM)

    assert error.value.code == 128 + signal.SIGTERM
    assert observed == ["restored"]
    assert signal.getsignal(signal.SIGTERM) == original


@pytest.mark.parametrize("mig", [False, True], ids=["full-gpu", "mig-instance"])
def test_torchrun_device_identity_resolves_the_measured_ordinal(monkeypatch, mig) -> None:
    # Exercise real UUID resolution against test data without initializing CUDA.
    uuid = "00000000-0000-0000-0000-000000000001"
    requested_ordinals = []
    looked_up_uuids = []

    class NoMatchingHandle(RuntimeError):
        pass

    def properties(device):
        requested_ordinals.append(device)
        return SimpleNamespace(uuid=uuid, name="NVIDIA B200")

    def handle_for_uuid(value):
        looked_up_uuids.append(value)
        if mig and value.startswith("GPU-"):
            raise NoMatchingHandle
        return value

    nvml = SimpleNamespace(
        NVMLError=RuntimeError,
        NVMLError_NotFound=NoMatchingHandle,
        nvmlDeviceGetHandleByUUID=handle_for_uuid,
        nvmlDeviceGetUUID=lambda handle: handle,
    )
    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    monkeypatch.setattr(runtime_transport.gpu_telemetry, "pynvml", nvml)
    monkeypatch.setattr(runtime_transport.gpu_telemetry, "_ensure_nvml_initialized", lambda: None)

    selected_device = torch.device("cuda:1")
    observed = runtime_transport.observe_torchrun_device(selected_device)
    assert requested_ordinals == [selected_device, 1]
    assert looked_up_uuids == ([f"GPU-{uuid}", f"MIG-{uuid}"] if mig else [f"GPU-{uuid}"])
    if mig:
        assert observed is None
    else:
        assert observed == TorchrunMeasuredDevice(
            device_type="cuda", ordinal=1, uuid=f"GPU-{uuid}", model="NVIDIA B200",
        )


def test_emitter_rejects_snapshot_for_a_different_process(monkeypatch: pytest.MonkeyPatch) -> None:
    snapshot = capture_runtime_provenance().model_copy(update={"process_id": os.getpid() + 1})
    monkeypatch.setattr(runtime_transport, "capture_runtime_provenance", lambda: snapshot)

    with pytest.raises(TorchrunRuntimeProvenanceError, match="emitting worker"):
        runtime_transport.emit_torchrun_runtime_provenance(local_rank=0)


def test_wrapper_does_not_emit_without_explicit_flag(tmp_path: Path) -> None:
    target = tmp_path / "standalone_target.py"
    target.write_text("print('standalone output', flush=True)\n", encoding="utf-8")

    completed = subprocess.run(
        _wrapper_command(target, emit=False),
        cwd=CODE_ROOT,
        env=_cpu_environment(),
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout == "standalone output\n"
    assert TORCHRUN_RUNTIME_PROVENANCE_PREFIX not in completed.stdout


def test_wrapper_emits_only_after_seed_validation(tmp_path: Path) -> None:
    target = tmp_path / "seed_mutating_target.py"
    target.write_text(
        "import torch\n"
        "torch.manual_seed(7)\n"
        "print('target completed before seed validation', flush=True)\n",
        encoding="utf-8",
    )

    completed = subprocess.run(
        _wrapper_command(target, emit=True),
        cwd=CODE_ROOT,
        env=_cpu_environment(),
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert completed.returncode != 0
    assert "Seed mutation detected" in completed.stderr
    assert TORCHRUN_RUNTIME_PROVENANCE_PREFIX not in completed.stdout


@pytest.mark.skipif(
    not torch.distributed.is_available() or not torch.distributed.is_gloo_available(),
    reason="real two-rank CPU test requires torch.distributed Gloo",
)
def test_real_two_rank_torchrun_emits_consistent_distinct_worker_snapshots(
    tmp_path: Path,
) -> None:
    target = tmp_path / "two_rank_gloo_target.py"
    target.write_text(
        "import os\n"
        "import torch\n"
        "import torch.distributed as dist\n"
        "dist.init_process_group('gloo')\n"
        "rank = int(os.environ['RANK'])\n"
        "value = torch.tensor([rank + 1], dtype=torch.int64)\n"
        "dist.all_reduce(value)\n"
        "print(f'rank={rank} all_reduce={int(value.item())}', flush=True)\n"
        "dist.destroy_process_group()\n",
        encoding="utf-8",
    )
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--nnodes=1",
        "--rdzv-backend=static",
        f"--rdzv-endpoint={_unused_loopback_endpoint()}",
        "--nproc-per-node=2",
        "--module",
        "core.harness.torchrun_wrapper",
        "--aisp-target-script",
        str(target),
        "--aisp-expected-torch-seed",
        "42",
        "--aisp-emit-runtime-provenance",
    ]

    completed = subprocess.run(
        command,
        cwd=CODE_ROOT,
        env=_cpu_environment(),
        capture_output=True,
        text=True,
        timeout=90,
    )

    assert completed.returncode == 0, completed.stderr
    parsed = parse_torchrun_runtime_provenance_stdout(
        completed.stdout,
        expected_local_ranks={0, 1},
        target="cpu",
    )
    assert set(parsed.snapshots_by_local_rank) == {0, 1}
    assert len({snapshot.process_id for snapshot in parsed.snapshots_by_local_rank.values()}) == 2
    assert parsed.execution_process_ids == {
        local_rank: snapshot.process_id
        for local_rank, snapshot in parsed.snapshots_by_local_rank.items()
    }
    assert os.getpid() not in {
        snapshot.process_id for snapshot in parsed.snapshots_by_local_rank.values()
    }
    assert parsed.clean_stdout.count("all_reduce=3") == 2
    assert TORCHRUN_RUNTIME_PROVENANCE_PREFIX not in parsed.clean_stdout


@pytest.mark.skipif(
    not torch.distributed.is_available() or not torch.distributed.is_gloo_available(),
    reason="real two-rank CPU test requires torch.distributed Gloo",
)
@pytest.mark.parametrize("missing_device_rank", [None, 1])
def test_benchmark_with_manifest_uses_actual_torchrun_worker_receipts(
    tmp_path: Path, missing_device_rank: int | None,
) -> None:
    marker_dir = tmp_path / "worker-markers"
    marker_dir.mkdir()
    target = tmp_path / "harness_two_rank_gloo_target.py"
    target.write_text(
        "import json\n"
        "import os\n"
        "import sys\n"
        "from datetime import datetime, timezone\n"
        "from pathlib import Path\n"
        "import torch\n"
        "import torch.distributed as dist\n"
        "from core.harness.torchrun_runtime_provenance import record_torchrun_measured_devices\n"
        "dist.init_process_group('gloo')\n"
        "rank = int(os.environ['LOCAL_RANK'])\n"
        "value = torch.tensor([rank + 1], dtype=torch.int64)\n"
        "dist.all_reduce(value)\n"
        f"if rank != {missing_device_rank!r}:\n"
        "    record_torchrun_measured_devices(value)\n"
        "dist.destroy_process_group()\n"
        "marker = {\n"
        "    'pid': os.getpid(),\n"
        "    'target_finished_at': datetime.now(timezone.utc).isoformat(),\n"
        "}\n"
        "Path(sys.argv[1], f'rank-{rank}.json').write_text(\n"
        "    json.dumps(marker), encoding='utf-8'\n"
        ")\n"
        "print(f'rank={rank} all_reduce={int(value.item())}', flush=True)\n",
        encoding="utf-8",
    )
    raw_capture_dir = tmp_path / "raw-subprocess"
    config = BenchmarkConfig(
        device=torch.device("cpu"),
        iterations=1,
        warmup=5,
        seed=42,
        launch_via=LaunchVia.TORCHRUN,
        nproc_per_node=2,
        nnodes="1",
        rdzv_backend="static",
        rdzv_endpoint=_unused_loopback_endpoint(),
        multi_gpu_required=False,
        use_subprocess=False,
        enable_profiling=False,
        lock_gpu_clocks=False,
        enforce_environment_validation=False,
        measurement_timeout_seconds=90,
        subprocess_stderr_dir=str(raw_capture_dir),
    )
    benchmark = _TorchrunHarnessSmokeBenchmark(target, marker_dir)

    run = BenchmarkHarness(config=config).benchmark_with_manifest(
        benchmark,
        run_id="torchrun-runtime-provenance-integration",
    )

    assert not run.result.errors, run.result.errors
    assert run.result.runtime_provenance is not None
    assert run.result.runtime_provenance_by_local_rank.keys() == {0, 1}
    assert run.result.runtime_provenance == run.result.runtime_provenance_by_local_rank[0]
    assert run.manifest.runtime_provenance == run.result.runtime_provenance
    assert run.result.execution_process_ids.keys() == {0, 1}
    assert len(set(run.result.execution_process_ids.values())) == 2
    assert os.getpid() not in run.result.execution_process_ids.values()

    raw_paths = list(raw_capture_dir.glob("*_subprocess.stdout.log"))
    assert len(raw_paths) == 1
    raw_stdout = raw_paths[0].read_text(encoding="utf-8")
    assert TORCHRUN_RUNTIME_PROVENANCE_PREFIX in raw_stdout
    assert raw_stdout.count("all_reduce=3") == 2
    raw_receipts = parse_torchrun_runtime_provenance_stdout(
        raw_stdout,
        expected_local_ranks={0, 1},
        target="cpu",
    )
    assert raw_receipts.execution_process_ids == run.result.execution_process_ids
    assert raw_receipts.snapshots_by_local_rank == run.result.runtime_provenance_by_local_rank
    assert run.result.local_world_size == 2
    hardware = run.result.torchrun_hardware
    assert hardware is not None
    assert hardware.world_size == 2
    assert hardware.devices_by_rank == {
        rank: TorchrunMeasuredDevice(device_type="cpu")
        for rank in range(2) if rank != missing_device_rank
    }
    assert hardware.hardware_key == ("cpu" if missing_device_rank is None else None)
    if missing_device_rank is None:
        assert hardware.error is None
    else:
        assert "lack a measured device receipt" in hardware.error
    row = {}
    _record_baseline_device(row, benchmark, torch.device("cpu"), config, single_device=False)
    assert row["hardware_key"] is None
    _record_torchrun_hardware(row, hardware)
    assert row["hardware_key"] == hardware.hardware_key
    assert row.get("hardware_attribution_error") == hardware.error
    assert row["torchrun_hardware"]["devices_by_rank"] == {
        str(rank): device.model_dump(mode="json") for rank, device in hardware.devices_by_rank.items()
    }

    round_tripped = BenchmarkRun.model_validate_json(run.model_dump_json())
    assert round_tripped.result.local_world_size == 2
    assert round_tripped.result.torchrun_hardware == hardware

    assert run.result.validation_message is not None
    assert run.result.validation_message.count("all_reduce=3") == 2
    assert TORCHRUN_RUNTIME_PROVENANCE_PREFIX not in run.result.validation_message
    for local_rank, runtime in run.result.runtime_provenance_by_local_rank.items():
        marker = json.loads((marker_dir / f"rank-{local_rank}.json").read_text(encoding="utf-8"))
        assert marker["pid"] == run.result.execution_process_ids[local_rank]
        assert datetime.fromisoformat(runtime.captured_at) >= datetime.fromisoformat(
            marker["target_finished_at"]
        )

    clean_comparison = compare_executed_runtime_provenance(
        run,
        round_tripped,
    )
    assert clean_comparison.matches
    assert clean_comparison.integrity_failures == []

    truncated = round_tripped.model_copy(deep=True)
    truncated.result.execution_process_ids.pop(1)
    truncated.result.runtime_provenance_by_local_rank.pop(1)
    rejected = compare_executed_runtime_provenance(run, truncated)
    assert not rejected.matches
    truncation_codes = {
        failure.code
        for failure in rejected.integrity_failures
        if failure.run == "candidate"
    }
    assert "execution_process_ids_incomplete" in truncation_codes

    missing_count = round_tripped.model_copy(deep=True)
    missing_count.result.local_world_size = None
    rejected = compare_executed_runtime_provenance(run, missing_count)
    assert not rejected.matches
    assert any(
        failure.code == "local_world_size_missing" and failure.run == "candidate"
        for failure in rejected.integrity_failures
    )

    invalid_count = round_tripped.model_copy(deep=True)
    invalid_count.result.local_world_size = True
    rejected = compare_executed_runtime_provenance(run, invalid_count)
    assert not rejected.matches
    assert any(
        failure.code == "local_world_size_invalid" and failure.run == "candidate"
        for failure in rejected.integrity_failures
    )

    corrupted = run.model_copy(deep=True)
    corrupted.result.runtime_provenance_by_local_rank[1].torch_version += "+corrupt-rank1"
    rejected = compare_executed_runtime_provenance(run, corrupted)
    assert not rejected.matches
    rank_failures = [
        failure
        for failure in rejected.integrity_failures
        if failure.code == "runtime_rank_provenance_mismatch"
    ]
    assert len(rank_failures) == 1
    assert rank_failures[0].run == "candidate"
    assert rank_failures[0].local_rank == 1
    assert "torch_version" in rank_failures[0].detail

    incomplete = run.model_copy(deep=True)
    incomplete.result.runtime_provenance_by_local_rank[1].library_versions_complete = False
    rejected = compare_executed_runtime_provenance(run, incomplete)
    unknown_failures = [
        failure
        for failure in rejected.integrity_failures
        if failure.code == "runtime_rank_provenance_unknown"
    ]
    assert len(unknown_failures) == 1
    assert unknown_failures[0].run == "candidate"
    assert unknown_failures[0].local_rank == 1
    assert "library_versions" in unknown_failures[0].detail


@pytest.mark.parametrize(
    ("raw_stdout", "message"),
    [
        ("ordinary output\n", "rank set mismatch"),
        (TORCHRUN_RUNTIME_PROVENANCE_PREFIX + "{\n", "Malformed"),
        (
            "ordinary output " + TORCHRUN_RUNTIME_PROVENANCE_PREFIX + "{}\n",
            "prefix placement",
        ),
        (TORCHRUN_RUNTIME_PROVENANCE_PREFIX + "{}", "Incomplete"),
    ],
)
def test_parser_fails_on_missing_or_malformed_frames(raw_stdout: str, message: str) -> None:
    with pytest.raises(TorchrunRuntimeProvenanceError, match=message):
        parse_torchrun_runtime_provenance_stdout(
            raw_stdout,
            expected_local_ranks={0},
            target="cpu",
        )


def test_parser_rejects_duplicate_and_partial_frame_sequences() -> None:
    snapshot = capture_runtime_provenance()
    frames = _frames(snapshot)
    record = b"".join(frames).decode("utf-8")
    with pytest.raises(TorchrunRuntimeProvenanceError, match="Duplicate"):
        parse_torchrun_runtime_provenance_stdout(
            record + record,
            expected_local_ranks={0},
            target="cpu",
        )

    assert len(frames) > 1
    with pytest.raises(TorchrunRuntimeProvenanceError, match="Incomplete"):
        parse_torchrun_runtime_provenance_stdout(
            b"".join(frames[:-1]).decode("utf-8"),
            expected_local_ranks={0},
            target="cpu",
        )


def test_parser_rejects_nonpositive_child_pid() -> None:
    snapshot = capture_runtime_provenance().model_copy(update={"process_id": 0})

    with pytest.raises(TorchrunRuntimeProvenanceError, match="process_id > 0"):
        parse_torchrun_runtime_provenance_stdout(
            _unchecked_single_frame(snapshot, envelope_process_id=1),
            expected_local_ranks={0},
            target="cpu",
        )


def test_parser_rejects_cross_rank_runtime_mismatch() -> None:
    snapshot = capture_runtime_provenance()
    other = snapshot.model_copy(
        update={
            "process_id": snapshot.process_id + 1,
            "torch_version": snapshot.torch_version + "+different-rank",
        }
    )
    stdout = _record(
        snapshot,
        local_rank=0,
        rank=0,
        world_size=2,
        local_world_size=2,
    ) + _record(
        other,
        local_rank=1,
        rank=1,
        world_size=2,
        local_world_size=2,
    )

    with pytest.raises(TorchrunRuntimeProvenanceError, match="inconsistent"):
        parse_torchrun_runtime_provenance_stdout(
            stdout,
            expected_local_ranks={0, 1},
            target="cpu",
        )
