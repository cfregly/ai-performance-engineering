"""Stateful control-plane tests for nested GPU application-clock ownership."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.benchmark import bench_commands
from core.harness import benchmark_harness
from core.utils.cooperative_subprocess import unwind_on_process_termination
from tests.signal_test_utils import (
    default_signal_dispositions,
    reset_child_signals_preexec,
)


@dataclass
class _FakeGpuControlPlane:
    application_sm_mhz: int = 1965
    application_memory_mhz: int = 3996
    current_sm_mhz: int = 1965
    current_memory_mhz: int = 3996
    persistence_enabled: bool = False
    fail_next_application_clock_command: bool = False
    commands: list[tuple[str, ...]] = field(default_factory=list)

    @property
    def application_clocks(self) -> tuple[int, int]:
        return self.application_sm_mhz, self.application_memory_mhz

    def nvidia_smi(self, args: list[str]) -> bytes:
        command = tuple(args)
        self.commands.append(command)
        if any(
            argument in {"-rgc", "-rmc", "-rac"}
            or argument.startswith("--lock-gpu-clocks")
            or argument.startswith("--lock-memory-clocks")
            for argument in args
        ):
            raise AssertionError(f"unrestorable hard-clock command used: {command}")
        if "-pm" in args:
            self.persistence_enabled = args[args.index("-pm") + 1] == "1"
            return b""
        application_arg = next(
            (argument for argument in args if argument.startswith("--applications-clocks=")),
            None,
        )
        if application_arg is not None:
            memory_text, sm_text = application_arg.split("=", 1)[1].split(",", 1)
            self.application_sm_mhz = int(sm_text)
            self.application_memory_mhz = int(memory_text)
            self.current_sm_mhz = int(sm_text)
            self.current_memory_mhz = int(memory_text)
            if self.fail_next_application_clock_command:
                self.fail_next_application_clock_command = False
                raise subprocess.CalledProcessError(
                    9,
                    ["nvidia-smi", *args],
                    output=b"command failed after changing application clocks",
                )
            return b""
        if any(argument.startswith("--query-gpu=clocks.max") for argument in args):
            return b"1965, 3996\n"
        raise AssertionError(f"unexpected nvidia-smi command: {command}")


@pytest.fixture
def gpu_control_plane(monkeypatch: pytest.MonkeyPatch) -> _FakeGpuControlPlane:
    control = _FakeGpuControlPlane()
    clock_sm = 0
    clock_mem = 1
    fake_pynvml = SimpleNamespace(
        NVML_CLOCK_SM=clock_sm,
        NVML_CLOCK_MEM=clock_mem,
        NVML_FEATURE_DISABLED=0,
        NVML_FEATURE_ENABLED=1,
        nvmlInit=lambda: None,
        nvmlShutdown=lambda: None,
        nvmlDeviceGetHandleByIndex=lambda index: index,
        nvmlDeviceGetApplicationsClock=lambda _handle, clock: (
            control.application_sm_mhz if clock == clock_sm else control.application_memory_mhz
        ),
        nvmlDeviceGetClockInfo=lambda _handle, clock: (
            control.current_sm_mhz if clock == clock_sm else control.current_memory_mhz
        ),
        nvmlDeviceGetPersistenceMode=lambda _handle: int(control.persistence_enabled),
    )
    monkeypatch.setitem(sys.modules, "pynvml", fake_pynvml)
    monkeypatch.setattr(benchmark_harness.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        benchmark_harness.torch.cuda,
        "get_device_properties",
        lambda _device: SimpleNamespace(
            multi_processor_count=132,
            major=10,
            minor=0,
            name="NVIDIA B200",
            memory_clock_rate=1_000_000,
            memory_bus_width=512,
        ),
    )
    monkeypatch.setattr(benchmark_harness, "_resolve_physical_device_index", lambda _device: 0)
    monkeypatch.setattr(benchmark_harness, "_nvidia_smi", control.nvidia_smi)
    return control


def _application_clock_commands(control: _FakeGpuControlPlane) -> list[tuple[str, ...]]:
    return [
        command
        for command in control.commands
        if any(argument.startswith("--applications-clocks=") for argument in command)
    ]


def _persistence_commands(control: _FakeGpuControlPlane) -> list[tuple[str, ...]]:
    return [command for command in control.commands if "-pm" in command]


@pytest.mark.parametrize("outcome", ["success", "interrupt", "restore_failed"])
def test_benchmark_manifest_retains_clock_restore_readback(
    tmp_path, monkeypatch, gpu_control_plane, outcome,
) -> None:
    chapter_dir = tmp_path / "bench" / "ch01"
    chapter_dir.mkdir(parents=True)
    for arm in ("baseline", "optimized"):
        (chapter_dir / f"{arm}_control.py").write_text(
            "def get_benchmark():\n    raise AssertionError('stand-in handles this launch')\n",
            encoding="utf-8",
        )
    monkeypatch.setattr(bench_commands, "dump_environment_and_capabilities", lambda: None)
    monkeypatch.setattr(bench_commands, "get_gpu_state", lambda **_kwargs: {})
    monkeypatch.setattr(bench_commands, "_preflight_target_coverage_and_assets", lambda *_args, **_kwargs: [])
    if outcome == "restore_failed":
        def drop_restore(args):
            if "--applications-clocks=3996,1965" in args:
                return b""
            return gpu_control_plane.nvidia_smi(args)

        monkeypatch.setattr(benchmark_harness, "_nvidia_smi", drop_restore)

    def run_chapter(**_kwargs):
        with benchmark_harness.lock_gpu_clocks(0, 1500, 3996):
            assert gpu_control_plane.application_clocks == (1500, 3996)
            if outcome == "interrupt":
                signal.raise_signal(signal.SIGINT)
                pytest.fail("Clock owner continued after Ctrl-C")
        return {"chapter": "ch01", "benchmarks": [], "summary": {}}

    monkeypatch.setattr(bench_commands, "test_chapter", run_chapter)
    artifacts = tmp_path / "artifacts"
    options = {
        "targets": ["ch01:control"],
        "bench_root": chapter_dir.parent,
        "artifacts_dir": str(artifacts),
        "run_id": "clock-readback",
        "output_format": "json",
        "profile_type": "none",
        "suite_timeout": 0,
        "exit_on_failure": False,
    }
    if outcome == "interrupt":
        with pytest.raises(KeyboardInterrupt):
            bench_commands._execute_benchmarks(**options)
    else:
        result = bench_commands._execute_benchmarks(**options)
        assert result["total_failed"] == int(outcome == "restore_failed")

    manifest = json.loads((artifacts / "clock-readback" / "manifest.json").read_text())
    assert manifest["manifests"] == []
    (receipt,) = manifest["clock_restorations"]
    assert receipt["chapter"] == "ch01"
    assert receipt["requested_examples"] == ["control"]
    assert receipt["cuda_ordinal"] == 0
    assert receipt["restore_elapsed_seconds"] >= 0
    expected = {
        "application_sm_mhz": 1965,
        "application_memory_mhz": 3996,
        "persistence_enabled": False,
    }
    assert all(receipt["entry"][key] == value for key, value in expected.items())
    if outcome == "restore_failed":
        assert receipt["readback"]["application_sm_mhz"] == 1500
        assert any("application-clock restore mismatch" in error for error in receipt["cleanup_errors"])
    else:
        assert receipt["cleanup_errors"] == []
        assert all(receipt["readback"][key] == value for key, value in expected.items())


def test_bare_cuda_mig_uuid_is_rejected_before_clock_commands(monkeypatch) -> None:
    raw_uuid = "00000000-0000-0000-0000-000000000030"
    full_uuid = f"GPU-{raw_uuid}"
    mig_uuid = f"MIG-{raw_uuid}"
    events = []

    class NvmlNotFound(Exception):
        pass

    def get_handle(uuid):
        events.append(("uuid", uuid))
        if uuid == full_uuid:
            raise NvmlNotFound(uuid)
        if uuid == mig_uuid:
            return "mig0"
        raise AssertionError(f"unexpected UUID lookup: {uuid}")

    fake_pynvml = SimpleNamespace(
        NVMLError_NotFound=NvmlNotFound,
        nvmlInit=lambda: events.append(("init",)),
        nvmlShutdown=lambda: events.append(("shutdown",)),
        nvmlDeviceGetHandleByUUID=get_handle,
        nvmlDeviceGetUUID=lambda handle: mig_uuid if handle == "mig0" else None,
    )
    monkeypatch.setitem(sys.modules, "pynvml", fake_pynvml)
    monkeypatch.setattr(benchmark_harness.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        benchmark_harness.torch.cuda,
        "get_device_properties",
        lambda _device: SimpleNamespace(uuid=raw_uuid),
    )
    monkeypatch.setattr(
        benchmark_harness,
        "_nvidia_smi",
        lambda args: pytest.fail(f"MIG rejection must precede nvidia-smi: {args}"),
    )

    with pytest.raises(RuntimeError, match="requires a full CUDA GPU"):
        with benchmark_harness.lock_gpu_clocks(0, 1500, 3996):
            pytest.fail("MIG clock-control workload must not start")

    assert events == [
        ("init",),
        ("uuid", full_uuid),
        ("uuid", mig_uuid),
        ("shutdown",),
    ]


def test_nested_matching_clock_context_borrows_outer_state(gpu_control_plane) -> None:
    control = gpu_control_plane
    entry_clocks = control.application_clocks

    with benchmark_harness.lock_gpu_clocks(0, 1500, 3996):
        assert control.application_clocks == (1500, 3996)
        assert control.persistence_enabled
        outer_commands = list(control.commands)

        with benchmark_harness.lock_gpu_clocks(0, 1500, 3996):
            assert control.application_clocks == (1500, 3996)
            assert control.persistence_enabled

        assert control.commands == outer_commands
        assert control.application_clocks == (1500, 3996)
        assert control.persistence_enabled

    assert control.application_clocks == entry_clocks
    assert not control.persistence_enabled
    assert len(_application_clock_commands(control)) == 2
    assert _persistence_commands(control) == [
        ("-i", "0", "-pm", "1"),
        ("-i", "0", "-pm", "0"),
    ]


def _bind_fake_full_gpu_uuid(monkeypatch, uuid: str) -> None:
    monkeypatch.setattr(
        benchmark_harness.torch.cuda, "get_device_properties",
        lambda _device: SimpleNamespace(uuid=uuid, multi_processor_count=132),
    )
    monkeypatch.setattr(
        benchmark_harness, "resolve_full_cuda_nvml_device",
        lambda _nvml, _device: (0, uuid),
    )
    monkeypatch.setattr(benchmark_harness, "resolve_nvml_device_handle", lambda *_args, **_kwargs: 0)


def test_managed_child_rejects_unlocked_state_without_mutation(gpu_control_plane, monkeypatch) -> None:
    control = gpu_control_plane
    uuid = "GPU-00000000-0000-0000-0000-000000000001"
    _bind_fake_full_gpu_uuid(monkeypatch, uuid)
    monkeypatch.setenv("AISP_COORDINATOR_LOCKED_GPU_UUIDS", f'["{uuid}"]')
    with pytest.raises(RuntimeError, match="persistence mode is disabled"):
        with benchmark_harness.lock_gpu_clocks(0, 1500, 3996, borrow_only=True):
            pytest.fail("The managed child reached timing without its coordinator's lock")
    assert control.commands == []
    assert control.application_clocks == (1965, 3996)
    assert not control.persistence_enabled


@pytest.mark.parametrize("matches", [True, False], ids=["owned", "different_device"])
def test_borrowed_clock_state_requires_the_coordinators_gpu(
    gpu_control_plane, monkeypatch, matches: bool,
) -> None:
    control = gpu_control_plane
    control.persistence_enabled = True
    observed_uuid = "GPU-00000000-0000-0000-0000-000000000001"
    owner_uuid = observed_uuid if matches else "GPU-00000000-0000-0000-0000-000000000002"
    monkeypatch.setenv("AISP_COORDINATOR_LOCKED_GPU_UUIDS", f'["{owner_uuid}"]')
    _bind_fake_full_gpu_uuid(monkeypatch, observed_uuid)
    context = benchmark_harness.lock_gpu_clocks(0, 1965, 3996, borrow_only=True)
    if matches:
        with context:
            assert control.application_clocks == (1965, 3996)
    else:
        with pytest.raises(RuntimeError, match="outside the coordinator GPU UUID roster"), context:
            pytest.fail("A different physical GPU supplied matching application clocks")
    assert control.commands == []


def test_coordinator_restores_clocks_after_a_real_child_is_killed(
    monkeypatch, gpu_control_plane,
) -> None:
    control = gpu_control_plane
    _bind_fake_full_gpu_uuid(monkeypatch, "GPU-00000000-0000-0000-0000-000000000001")
    monkeypatch.setattr(benchmark_harness.torch.cuda, "device_count", lambda: 1)
    env = os.environ.copy()
    with benchmark_harness._subprocess_clock_scope(
        env, [0], sm_clock_mhz=1500, mem_clock_mhz=3996,
    ) as locked:
        assert locked
        assert control.application_clocks == (1500, 3996)
        assert control.persistence_enabled
        with subprocess.Popen(
            [sys.executable, "-c", "import os, signal; print(os.environ['AISP_BORROW_GPU_CLOCKS'], flush=True); signal.pause()"],
            env=env, stdout=subprocess.PIPE, text=True,
        ) as process:
            try:
                assert process.stdout.readline().strip() == "1"
            finally:
                process.kill()
            assert process.wait() == -signal.SIGKILL
        assert control.application_clocks == (1500, 3996)
    assert control.application_clocks == (1965, 3996)
    assert not control.persistence_enabled


def test_coordinator_maps_child_uuid_permutation_to_owned_local_ordinals(monkeypatch) -> None:
    uuids = [f"GPU-00000000-0000-0000-0000-00000000000{digit}" for digit in (1, 2)]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5,6")
    monkeypatch.setattr(benchmark_harness.torch.cuda, "device_count", lambda: len(uuids))
    monkeypatch.setattr(
        benchmark_harness.torch.cuda, "get_device_properties", lambda index: SimpleNamespace(uuid=uuids[index]),
    )
    events = []

    @contextmanager
    def track_lock(index, _sm, _memory):
        events.append(("lock", index))
        try:
            yield
        finally:
            events.append(("restore", index))

    monkeypatch.setattr(benchmark_harness, "lock_gpu_clocks", track_lock)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=f"{uuids[1]},5")
    with benchmark_harness._subprocess_clock_scope(env, [0, 1], sm_clock_mhz=1500, mem_clock_mhz=3996):
        assert events == [("lock", 1), ("lock", 0)]
    assert events == [("lock", 1), ("lock", 0), ("restore", 0), ("restore", 1)]


@pytest.mark.parametrize("signal_name", ["SIGTERM", "SIGHUP"])
def test_first_termination_signal_during_clock_restore_is_delivered_after_persistence_restore(
    monkeypatch, gpu_control_plane, signal_name: str,
) -> None:
    control = gpu_control_plane
    signum = getattr(signal, signal_name, None)
    if signum is None:
        pytest.skip(f"{signal_name} is unavailable")
    original_handler = signal.getsignal(signum)

    def interrupt_after_restoring_application_clocks(args):
        result = control.nvidia_smi(args)
        if "--applications-clocks=3996,1965" in args:
            signal.raise_signal(signum)
        return result

    monkeypatch.setattr(benchmark_harness, "_nvidia_smi", interrupt_after_restoring_application_clocks)
    with default_signal_dispositions(signum):
        active_handler = signal.getsignal(signum)
        with pytest.raises(SystemExit) as received:
            with unwind_on_process_termination(), benchmark_harness.lock_gpu_clocks(0, 1500, 3996):
                assert control.persistence_enabled
        assert received.value.code == 128 + signum
        assert signal.getsignal(signum) == active_handler
    assert signal.getsignal(signum) == original_handler
    assert control.application_clocks == (1965, 3996)
    assert not control.persistence_enabled


def test_nested_different_clock_context_restores_outer_state(gpu_control_plane) -> None:
    control = gpu_control_plane
    entry_clocks = control.application_clocks

    with benchmark_harness.lock_gpu_clocks(0, 1500, 3996):
        with benchmark_harness.lock_gpu_clocks(0, 1200, 3500):
            assert control.application_clocks == (1200, 3500)
            assert control.persistence_enabled
        assert control.application_clocks == (1500, 3996)
        assert control.persistence_enabled

    assert control.application_clocks == entry_clocks
    assert not control.persistence_enabled
    application_commands = _application_clock_commands(control)
    assert [
        next(argument for argument in command if argument.startswith("--applications-clocks="))
        for command in application_commands
    ] == [
        "--applications-clocks=3996,1500",
        "--applications-clocks=3500,1200",
        "--applications-clocks=3996,1500",
        "--applications-clocks=3996,1965",
    ]


def test_body_exception_restores_entry_clocks_and_enabled_persistence(gpu_control_plane) -> None:
    control = gpu_control_plane
    control.application_sm_mhz = 1710
    control.application_memory_mhz = 3650
    control.current_sm_mhz = 1710
    control.current_memory_mhz = 3650
    control.persistence_enabled = True

    class WorkloadError(RuntimeError):
        pass

    with (
        pytest.raises(WorkloadError, match="workload failed"),
        benchmark_harness.lock_gpu_clocks(0, 1500, 3996),
    ):
        raise WorkloadError("workload failed")

    assert control.application_clocks == (1710, 3650)
    assert control.persistence_enabled
    assert _persistence_commands(control) == []


def test_partial_application_clock_failure_restores_entry_state_without_hard_lock_fallback(
    gpu_control_plane,
) -> None:
    control = gpu_control_plane
    entry_clocks = control.application_clocks
    control.fail_next_application_clock_command = True

    with (
        pytest.raises(RuntimeError, match="hard-clock fallback is not restorable"),
        benchmark_harness.lock_gpu_clocks(0, 1500, 3996),
    ):
        pytest.fail("the workload must not run after a partial lock failure")

    assert control.application_clocks == entry_clocks
    assert not control.persistence_enabled
    assert len(_application_clock_commands(control)) == 2
    assert _persistence_commands(control)[-1] == ("-i", "0", "-pm", "0")


def test_borrowed_clock_drift_fails_without_claiming_restoration_ownership(
    gpu_control_plane,
) -> None:
    control = gpu_control_plane
    control.application_sm_mhz = 1500
    control.current_sm_mhz = 1500
    control.persistence_enabled = True

    with (
        pytest.raises(RuntimeError, match="borrowed GPU application clocks changed"),
        benchmark_harness.lock_gpu_clocks(0, 1500, 3996),
    ):
        control.application_sm_mhz = 1400
        control.current_sm_mhz = 1400

    assert control.application_clocks == (1400, 3996)
    assert control.persistence_enabled
    assert control.commands == []


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX signals and process groups")
def test_profiler_coordinator_restores_clock_state_when_real_child_is_killed(
    tmp_path, monkeypatch, gpu_control_plane,
) -> None:
    from core.harness import run_benchmarks

    _bind_fake_full_gpu_uuid(monkeypatch, "GPU-00000000-0000-0000-0000-000000000001")
    monkeypatch.setattr(benchmark_harness.torch.cuda, "device_count", lambda: 1)
    config = benchmark_harness.BenchmarkConfig(
        device="cuda:0", validity_profile="strict", lock_gpu_clocks=True,
        gpu_sm_clock_mhz=1500, gpu_mem_clock_mhz=3996,
    )
    env = os.environ.copy()
    with run_benchmarks._profile_clock_scope(env, config, None):
        assert gpu_control_plane.application_clocks == (1500, 3996)
        assert gpu_control_plane.persistence_enabled
        result = run_benchmarks._run_profile_subprocess(
            command=[
                sys.executable, "-c",
                "import os, signal, sys; "
                "print(os.environ['AISP_BORROW_GPU_CLOCKS'], flush=True); "
                "print('profiler ready', file=sys.stderr, flush=True); "
                "os.kill(os.getpid(), signal.SIGKILL)",
            ],
            cwd=tmp_path,
            env=env,
            timeout_seconds=None,
            log_base=tmp_path / "profile",
            terminate_reason="owned profile fixture",
            capture_output=True,
            timeout_collect_error_message="unexpected timeout",
            wait_error_message="unexpected wait error",
        )
        assert result.process.returncode == -signal.SIGKILL
        assert result.stdout_log.read_text().strip() == "1"
        assert result.stderr_log.read_text().strip() == "profiler ready"
        assert gpu_control_plane.application_clocks == (1500, 3996)
    assert gpu_control_plane.application_clocks == (1965, 3996)
    assert not gpu_control_plane.persistence_enabled


def test_borrowed_clock_without_an_owner_roster_cannot_start(gpu_control_plane, monkeypatch):
    control = gpu_control_plane
    control.persistence_enabled = True
    _bind_fake_full_gpu_uuid(monkeypatch, "GPU-00000000-0000-0000-0000-000000000001")
    monkeypatch.delenv("AISP_COORDINATOR_LOCKED_GPU_UUIDS", raising=False)
    with pytest.raises(RuntimeError, match="coordinator GPU UUID roster"):
        with benchmark_harness.lock_gpu_clocks(0, 1965, 3996, borrow_only=True):
            pytest.fail("Matching application clocks alone did not establish ownership")
    assert control.commands == []


def _restore_with_external_nvidia_smi(state_path: Path, hold_signal: int | None) -> None:
    def load_state():
        return json.loads(state_path.read_text())

    def clock_value(_handle, clock):
        return load_state()["application_clocks"][clock]

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("AIPERF_TEST_CLOCK_OWNER_GROUP", str(os.getpgrp()))
        patch.setitem(
            sys.modules,
            "pynvml",
            SimpleNamespace(
                NVML_CLOCK_SM=0,
                NVML_CLOCK_MEM=1,
                nvmlInit=lambda: None,
                nvmlShutdown=lambda: None,
                nvmlDeviceGetHandleByIndex=lambda index: index,
                nvmlDeviceGetApplicationsClock=clock_value,
                nvmlDeviceGetClockInfo=clock_value,
                nvmlDeviceGetPersistenceMode=lambda _handle: load_state()["persistence"],
            ),
        )
        patch.setattr(benchmark_harness.torch.cuda, "is_available", lambda: True)
        patch.setattr(
            benchmark_harness.torch.cuda,
            "get_device_properties",
            lambda _device: SimpleNamespace(multi_processor_count=132),
        )
        with benchmark_harness.lock_gpu_clocks(0, 1500, 3996):
            assert load_state() == {"application_clocks": [1500, 3996], "persistence": 1}
            if hold_signal is not None:
                signal.raise_signal(hold_signal)


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX signals and process groups")
@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM, signal.SIGHUP])
@pytest.mark.parametrize("phase", ["held", "restoring"])
def test_direct_clock_owner_restores_after_signal(tmp_path, signum, phase) -> None:
    original = {"application_clocks": [1965, 3996], "persistence": 0}
    state_path = tmp_path / "clock-state.json"
    state_path.write_text(json.dumps(original))
    smi = tmp_path / "nvidia-smi"
    smi.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "from pathlib import Path\n"
        f"path = Path({str(state_path)!r})\n"
        "state = json.loads(path.read_text())\n"
        "operation = sys.argv[3]\n"
        'if operation == "-pm":\n'
        '    state["persistence"] = int(sys.argv[4])\n'
        "else:\n"
        '    memory, sm = map(int, operation.split("=")[1].split(","))\n'
        f"    if sm == 1965 and {phase == 'restoring'}:\n"
        f'        os.killpg(int(os.environ["AIPERF_TEST_CLOCK_OWNER_GROUP"]), {int(signum)})\n'
        '    state["application_clocks"] = [sm, memory]\n'
        "path.write_text(json.dumps(state))\n",
    )
    smi.chmod(0o700)
    child = subprocess.run(
        [
            sys.executable, "-c",
            'import runpy, sys; from pathlib import Path; '
            'runpy.run_path(sys.argv[1])["_restore_with_external_nvidia_smi"]'
            '(Path(sys.argv[2]), int(sys.argv[3]) or None)',
            __file__, str(state_path), str(int(signum) if phase == "held" else 0),
        ],
        env={
            **os.environ,
            "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
            "CUDA_VISIBLE_DEVICES": "",
        },
        start_new_session=True,
        preexec_fn=reset_child_signals_preexec(),
        capture_output=True,
        text=True,
    )
    assert json.loads(state_path.read_text()) == original, child.stderr
    if signum == signal.SIGINT:
        # CPython exits with -SIGINT starting in 3.12.8 (earlier 3.12 releases exit 1).
        assert (
            child.returncode == -signal.SIGINT
            or (child.returncode == 1 and "KeyboardInterrupt" in child.stderr)
        ), child.stderr
    else:
        assert child.returncode == 128 + signum, child.stderr


def test_clock_restore_retries_after_a_confirmed_mismatch(monkeypatch, gpu_control_plane) -> None:
    attempts = []

    def update(args):
        if "--applications-clocks=3996,1965" in args:
            attempts.append(tuple(args))
            if len(attempts) == 1:
                raise subprocess.CalledProcessError(9, ["nvidia-smi", *args])
        return gpu_control_plane.nvidia_smi(args)

    monkeypatch.setattr(benchmark_harness, "_nvidia_smi", update)
    with benchmark_harness.lock_gpu_clocks(0, 1500, 3996):
        assert gpu_control_plane.application_clocks == (1500, 3996)
    assert len(attempts) == 2
    assert gpu_control_plane.application_clocks == (1965, 3996)
    assert not gpu_control_plane.persistence_enabled
