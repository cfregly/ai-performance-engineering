"""Focused CPU controls for worker cancellation and GPU-lock custody."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest
import torch

from core.benchmark import cuda_binary_benchmark
from core.benchmark.models import BenchmarkResult, TimingStats
from core.benchmark.run_manifest import TorchrunMeasuredDevice, capture_runtime_provenance
from core.harness import benchmark_harness
from core.harness.benchmark_harness import (
    BaseBenchmark,
    BenchmarkConfig,
    BenchmarkHarness,
    ExecutionMode,
    _benchmark_child_preexec,
    _terminate_isolated_worker,
)
from core.harness.torchrun_runtime_provenance import (
    COORDINATOR_LOCKED_GPU_UUIDS_ENV,
    TorchrunRuntimeProvenanceError,
    format_torchrun_runtime_provenance_frames,
    parse_torchrun_runtime_provenance_stdout,
)


def _empty_result() -> BenchmarkResult:
    return BenchmarkResult(
        timing=TimingStats(
            mean_ms=1.0,
            median_ms=1.0,
            std_ms=0.0,
            min_ms=1.0,
            max_ms=1.0,
            iterations=1,
            warmup_iterations=0,
            raw_times_ms=[1.0],
        )
    )


class _ThreadOptOutBenchmark(BaseBenchmark):
    allow_cpu = True

    def setup(self) -> None:
        self.input = torch.tensor([1.0])
        self.output = torch.tensor([2.0])

    def benchmark_fn(self) -> None:
        self.output = self.input + 1.0

    def get_config(self) -> BenchmarkConfig:
        return BenchmarkConfig(iterations=1, warmup=5, use_subprocess=False)

    def get_verify_inputs(self) -> dict[str, torch.Tensor]:
        return {"input": self.input}

    def get_verify_output(self) -> torch.Tensor:
        return self.output

    def get_input_signature(self) -> dict[str, object]:
        return {"shape": (1,), "dtype": "torch.float32"}

    def get_output_tolerance(self) -> tuple[float, float]:
        return (0.0, 0.0)


def test_strict_chapter_thread_opt_out_is_dispatched_to_subprocess(monkeypatch) -> None:
    config = BenchmarkConfig(
        device=torch.device("cpu"),
        iterations=1,
        warmup=5,
        use_subprocess=False,
        validity_profile="strict",
        enforce_environment_validation=False,
    )
    harness = BenchmarkHarness(config=config)
    observed: list[ExecutionMode] = []

    monkeypatch.setattr(benchmark_harness, "_is_chapter_or_labs_benchmark", lambda _benchmark: True)

    def run_subprocess(_benchmark, effective, **_kwargs):
        observed.append(effective.execution_mode)
        return _empty_result()

    monkeypatch.setattr(harness, "_benchmark_with_subprocess", run_subprocess)

    result = harness.benchmark(_ThreadOptOutBenchmark())

    assert not result.errors
    assert observed == [ExecutionMode.SUBPROCESS]


@pytest.mark.parametrize(
    ("declared_count", "expected"),
    [(None, [0, 1, 2, 3]), (2, [0, 1])],
    ids=["scales_to_visible_devices", "uses_declared_count"],
)
def test_multidevice_python_worker_clock_ordinals(declared_count, expected) -> None:
    harness = object.__new__(BenchmarkHarness)
    benchmark = SimpleNamespace(multi_gpu_required=True, required_world_size=declared_count)
    config = BenchmarkConfig(multi_gpu_required=True, minimum_visible_gpus=2)

    ordinals = harness._python_worker_clock_ordinals(
        benchmark,
        config,
        {"CUDA_VISIBLE_DEVICES": "GPU-a,GPU-b,GPU-c,GPU-d"},
        torch.device("cuda", 0),
    )

    assert ordinals == expected


def test_clock_scope_records_ordered_coordinator_uuids(monkeypatch) -> None:
    uuids = [
        "GPU-00000000-0000-0000-0000-000000000001",
        "GPU-00000000-0000-0000-0000-000000000002",
    ]
    events: list[tuple[str, int]] = []
    monkeypatch.setattr(benchmark_harness.torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(
        benchmark_harness.torch.cuda,
        "get_device_properties",
        lambda index: SimpleNamespace(uuid=uuids[index]),
    )

    @contextmanager
    def lock(index, _sm, _memory):
        events.append(("lock", index))
        try:
            yield
        finally:
            events.append(("restore", index))

    monkeypatch.setattr(benchmark_harness, "lock_gpu_clocks", lock)
    env = os.environ.copy()

    with benchmark_harness._subprocess_clock_scope(
        env,
        [0, 1],
        sm_clock_mhz=1500,
        mem_clock_mhz=3996,
    ):
        assert json.loads(env[COORDINATOR_LOCKED_GPU_UUIDS_ENV]) == uuids
        assert events == [("lock", 0), ("lock", 1)]

    assert events == [
        ("lock", 0),
        ("lock", 1),
        ("restore", 1),
        ("restore", 0),
    ]


def test_clock_scope_does_not_receive_an_unrelated_handled_exception(monkeypatch) -> None:
    uuid = "GPU-00000000-0000-0000-0000-000000000001"
    observed_exit_types: list[type[BaseException] | None] = []
    monkeypatch.setattr(benchmark_harness.torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(
        benchmark_harness.torch.cuda,
        "get_device_properties",
        lambda _index: SimpleNamespace(uuid=uuid),
    )

    class CleanupError(RuntimeError):
        pass

    class RecordingLock:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, _exc, _tb):
            observed_exit_types.append(exc_type)
            raise CleanupError("clock cleanup failed")

    monkeypatch.setattr(
        benchmark_harness,
        "lock_gpu_clocks",
        lambda _index, _sm, _memory: RecordingLock(),
    )
    env = os.environ.copy()

    try:
        raise ValueError("already handled")
    except ValueError:
        with pytest.raises(CleanupError, match="clock cleanup failed"):
            with benchmark_harness._subprocess_clock_scope(
                env,
                [0],
                sm_clock_mhz=1500,
                mem_clock_mhz=3996,
            ):
                pass

    assert observed_exit_types == [None]


def test_rank_clock_uuid_must_match_the_coordinator_roster() -> None:
    locked_uuid = "GPU-00000000-0000-0000-0000-000000000001"
    other_uuid = "GPU-00000000-0000-0000-0000-000000000002"
    device = TorchrunMeasuredDevice(
        device_type="cuda",
        ordinal=0,
        uuid=locked_uuid,
        model="NVIDIA B200",
    )
    snapshot = capture_runtime_provenance().model_copy(
        update={
            "torchrun_clock_lock_device": device,
            "torchrun_measured_device": device,
        }
    )
    stdout = b"".join(
        format_torchrun_runtime_provenance_frames(
            snapshot,
            local_rank=0,
            rank=0,
            world_size=1,
            local_world_size=1,
            pipe_buf=4096,
        )
    ).decode("utf-8")

    parsed = parse_torchrun_runtime_provenance_stdout(
        stdout,
        expected_local_ranks={0},
        target="cpu",
        require_clock_lock=True,
        expected_clock_lock_uuids=(locked_uuid,),
    )
    assert parsed.coordinator_locked_gpu_uuids == (locked_uuid,)

    with pytest.raises(TorchrunRuntimeProvenanceError, match="outside the coordinator roster"):
        parse_torchrun_runtime_provenance_stdout(
            stdout,
            expected_local_ranks={0},
            target="cpu",
            require_clock_lock=True,
            expected_clock_lock_uuids=(other_uuid,),
        )

    with pytest.raises(TorchrunRuntimeProvenanceError, match="do not match the coordinator roster"):
        parse_torchrun_runtime_provenance_stdout(
            stdout,
            expected_local_ranks={0},
            target="cpu",
            require_clock_lock=True,
            expected_clock_lock_uuids=(locked_uuid, other_uuid),
        )


def test_cuda_binary_capture_cleans_its_group_on_arbitrary_baseexception(
    monkeypatch,
    tmp_path: Path,
) -> None:
    class Abort(BaseException):
        pass

    process = SimpleNamespace(pid=4242, wait=lambda timeout: (_ for _ in ()).throw(Abort()))
    cleanup: list[tuple[object, int, float]] = []
    monkeypatch.setattr(cuda_binary_benchmark.subprocess, "Popen", lambda *args, **kwargs: process)
    monkeypatch.setattr(
        cuda_binary_benchmark,
        "_terminate_process_group",
        lambda observed, pgid, *, grace_seconds: cleanup.append(
            (observed, pgid, grace_seconds)
        ),
    )

    with pytest.raises(Abort):
        cuda_binary_benchmark._run_subprocess_capture(
            ["stand-in-binary"],
            cwd=tmp_path,
            timeout=1,
        )

    assert cleanup == [(process, 4242, 2.0)]


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX process groups")
def test_isolated_cleanup_kills_a_detached_descendant_group() -> None:
    child_code = "import signal; signal.pause()"
    owner_code = (
        "import json, os, signal, subprocess, sys\n"
        f"child = subprocess.Popen([sys.executable, '-c', {child_code!r}], start_new_session=True)\n"
        "print(json.dumps({'child_pid': child.pid}), flush=True)\n"
        "signal.pause()\n"
    )
    process = subprocess.Popen(
        [sys.executable, "-c", owner_code],
        stdout=subprocess.PIPE,
        text=True,
        preexec_fn=_benchmark_child_preexec,
    )
    assert process.stdout is not None
    child_pid = int(json.loads(process.stdout.readline())["child_pid"])
    try:
        cleanup_errors = _terminate_isolated_worker(
            process,
            process.pid,
            grace_seconds=2.0,
        )
        assert cleanup_errors == []
        assert process.poll() is not None
        with pytest.raises(psutil.NoSuchProcess):
            psutil.Process(child_pid).status()
    finally:
        for pid in (child_pid, process.pid):
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_clock_scope_rejects_a_missing_full_gpu_uuid_before_acquiring_clocks(monkeypatch):
    monkeypatch.setattr(benchmark_harness.torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(benchmark_harness.torch.cuda, "get_device_properties", lambda _index: SimpleNamespace())
    monkeypatch.setattr(
        benchmark_harness, "lock_gpu_clocks",
        lambda *_args: pytest.fail("Clock acquisition preceded device identity validation"),
    )
    env = os.environ.copy()
    with pytest.raises(RuntimeError, match="coordinator.*full-GPU UUID"):
        with benchmark_harness._subprocess_clock_scope(env, [0], sm_clock_mhz=1500, mem_clock_mhz=3996):
            pytest.fail("A strict worker acquired an unverifiable clock lock")


def test_clock_scope_registers_restore_before_delivering_an_acquisition_interrupt(monkeypatch):
    import signal
    from core.utils.cooperative_subprocess import unwind_on_process_termination

    uuid = "GPU-00000000-0000-0000-0000-000000000001"
    monkeypatch.setattr(benchmark_harness.torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(benchmark_harness.torch.cuda, "get_device_properties", lambda _index: SimpleNamespace(uuid=uuid))
    events = []

    class ClockLock:
        def __enter__(self):
            events.append("acquired")
            signal.raise_signal(signal.SIGTERM)
            return self

        def __exit__(self, *_args):
            events.append("restored")

    monkeypatch.setattr(benchmark_harness, "lock_gpu_clocks", lambda *_args: ClockLock())
    with unwind_on_process_termination():
        with pytest.raises(SystemExit) as stopped:
            with benchmark_harness._subprocess_clock_scope(
                os.environ.copy(), [0], sm_clock_mhz=1500, mem_clock_mhz=3996,
            ):
                pytest.fail("Worker startup continued after termination")
    assert stopped.value.code == 128 + signal.SIGTERM
    assert events == ["acquired", "restored"]
