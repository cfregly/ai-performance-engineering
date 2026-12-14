"""Focused regressions for benchmark evidence and worker lifecycle handling."""

from __future__ import annotations

import ctypes
import inspect
import json
import math
import os
from pathlib import Path
import selectors
import signal
import subprocess
import sys
from textwrap import dedent
import threading
import time

import pytest
import torch

from core.benchmark.verify_runner import VerifyRunner
from core.benchmark.cuda_binary_benchmark import _run_subprocess_capture
from core.harness import benchmark_harness as harness_module
from core.harness.benchmark_harness import BaseBenchmark, BenchmarkConfig, BenchmarkHarness
from core.utils.chapter_compare_template import load_benchmark


class _CpuTransportBenchmark(BaseBenchmark):
    """Small real benchmark used to exercise the isolated-runner protocol."""

    allow_cpu = True

    def setup(self) -> None:
        self.device = torch.device("cpu")
        self.input = torch.arange(8, dtype=torch.float32)
        self.output = None

    def benchmark_fn(self) -> None:
        self.output = self.input * 2.0

    def get_verify_inputs(self):
        return {"input": self.input}

    def get_verify_output(self):
        if self.output is None:
            raise RuntimeError("CPU work did not execute")
        return self.output

    def get_input_signature(self):
        return {"shape": (8,), "dtype": "torch.float32"}

    def get_output_tolerance(self):
        return (0.0, 0.0)

    def validate_result(self):
        torch.testing.assert_close(self.output, self.input * 2.0)


class _TermResistantDescendantBenchmark(_CpuTransportBenchmark):
    """Spawn a same-group descendant that ignores SIGTERM, then block."""

    pid_path = ""
    measuring = False

    def prepare_timed_iteration(self) -> None:
        self.measuring = True

    def benchmark_fn(self) -> None:
        if not self.measuring:
            super().benchmark_fn()
            return
        child_code = (
            "import os,pathlib,signal,sys,time;"
            "signal.signal(signal.SIGTERM, signal.SIG_IGN);"
            "pathlib.Path(sys.argv[1]).write_text(str(os.getpid()), encoding='utf-8');"
            "time.sleep(60)"
        )
        subprocess.Popen(
            [sys.executable, "-c", child_code, self.pid_path],
        )
        sleep_with_gil = ctypes.PyDLL(None).sleep
        sleep_with_gil.argtypes = [ctypes.c_uint]
        sleep_with_gil.restype = ctypes.c_uint
        sleep_with_gil(60)


class _TermResistantTeardownBenchmark(_CpuTransportBenchmark):
    """Block teardown while a same-group descendant ignores SIGTERM."""

    pid_path = ""

    def teardown(self) -> None:
        child_code = (
            "import os,pathlib,signal,sys,time;"
            "signal.signal(signal.SIGTERM, signal.SIG_IGN);"
            "pathlib.Path(sys.argv[1]).write_text(str(os.getpid()), encoding='utf-8');"
            "time.sleep(60)"
        )
        subprocess.Popen([sys.executable, "-c", child_code, self.pid_path])
        sleep_with_gil = ctypes.PyDLL(None).sleep
        sleep_with_gil.argtypes = [ctypes.c_uint]
        sleep_with_gil.restype = ctypes.c_uint
        sleep_with_gil(60)


class _SlowThreadTeardownBenchmark(_CpuTransportBenchmark):
    """Let the thread supervisor observe a finalization deadline."""

    def __init__(self) -> None:
        super().__init__()
        self.teardown_finished = threading.Event()

    def teardown(self) -> None:
        time.sleep(0.75)
        self.teardown_finished.set()


class _ForkedDescendantBenchmark(_CpuTransportBenchmark):
    """Return successfully while a fork child retains inherited descriptors."""

    pid_path = ""
    measuring = False
    spawned = False

    def prepare_timed_iteration(self) -> None:
        self.measuring = True

    def benchmark_fn(self) -> None:
        super().benchmark_fn()
        if not self.measuring or self.spawned:
            return
        self.spawned = True
        ready_read, ready_write = os.pipe()
        child_pid = os.fork()
        if child_pid == 0:
            os.close(ready_read)
            Path(self.pid_path).write_text(str(os.getpid()), encoding="utf-8")
            os.write(ready_write, b"1")
            os.close(ready_write)
            signal.pause()
            os._exit(0)
        os.close(ready_write)
        with os.fdopen(ready_read, "rb") as ready:
            assert ready.read(1) == b"1", "forked descendant exited before readiness"


class _InvalidReportedTimingBenchmark(_CpuTransportBenchmark):
    """Exercise the production reported-time path with a corrupt observation."""

    use_reported_time = True

    def benchmark_fn(self) -> None:
        super().benchmark_fn()
        self.last_time_ms = math.nan


class _UnavailableBenchmark(_CpuTransportBenchmark):
    def setup(self) -> None:
        raise RuntimeError("SKIPPED: required launcher is unavailable")


class _HardFailureBenchmark(_CpuTransportBenchmark):
    def setup(self) -> None:
        raise RuntimeError("hard setup failure")


class _SlowProfileBenchmark(_CpuTransportBenchmark):
    profile_delay_seconds = 2.5

    def setup(self) -> None:
        super().setup()
        self.timed_iteration = False

    def prepare_timed_iteration(self) -> None:
        self.timed_iteration = True

    def benchmark_fn(self) -> None:
        if self.timed_iteration:
            time.sleep(self.profile_delay_seconds)
        super().benchmark_fn()

    def finalize_iteration_metrics(self) -> None:
        self.timed_iteration = False


def _cpu_harness(**overrides) -> tuple[BenchmarkHarness, BenchmarkConfig]:
    config = BenchmarkConfig(
        device=torch.device("cpu"),
        iterations=1,
        warmup=5,
        use_subprocess=False,
        enable_profiling=False,
        enable_memory_tracking=False,
        enforce_environment_validation=False,
        **overrides,
    )
    harness = BenchmarkHarness(config=config)
    harness._ensure_runtime_initialized()
    return harness, config


def _pid_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@pytest.mark.parametrize("profiling", [False, True])
def test_cpu_measurement_runs_hooks_for_each_timed_output(tmp_path, profiling) -> None:
    class CaptureWrites(_CpuTransportBenchmark):
        def setup(self) -> None:
            super().setup()
            self.events = []
            self.captures = []
            self.timed = False

        def prepare_timed_iteration(self) -> None:
            self.events.append("prepare")
            self.timed = True
            self.output.fill_(float("nan"))

        def benchmark_fn(self) -> None:
            super().benchmark_fn()
            if self.timed:
                self.events.append("compute")

        def finalize_iteration_metrics(self) -> None:
            self.events.append("capture")
            assert self._last_elapsed_ms >= 0
            self.captures.append(self.output.clone())
            self.timed = False

    harness, config = _cpu_harness()
    config.iterations = 12
    config.enable_profiling = profiling
    config.profiling_output_dir = str(tmp_path)
    benchmark = CaptureWrites()

    result = harness.benchmark(benchmark)

    assert not result.errors
    assert len(result.timing.raw_times_ms) == config.iterations
    assert benchmark.events == ["prepare", "compute", "capture"] * config.iterations
    for output in benchmark.captures:
        torch.testing.assert_close(output, benchmark.input * 2)


def test_cpu_memory_tracking_does_not_query_cuda_allocator(monkeypatch) -> None:
    harness, config = _cpu_harness()
    config.enable_memory_tracking = True

    def unexpected_cuda_call(*args, **kwargs):
        raise AssertionError("CPU memory tracking must not query the CUDA allocator")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", unexpected_cuda_call)
    monkeypatch.setattr(torch.cuda, "synchronize", unexpected_cuda_call)
    with harness._memory_tracking(config) as memory:
        output = torch.arange(8, dtype=torch.float32).square()
    assert memory is None
    torch.testing.assert_close(output, torch.tensor([0., 1., 4., 9., 16., 25., 36., 49.]))


def test_custom_cuda_events_bind_the_selected_device_current_stream() -> None:
    source = inspect.getsource(BenchmarkHarness._benchmark_custom)

    assert "timing_stream = torch.cuda.current_stream(self.device)" in source
    assert "start_event.record(timing_stream)" in source
    assert "end_event.record(timing_stream)" in source


def test_pre_measurement_clock_retry_uses_selected_cuda_uuid() -> None:
    source = inspect.getsource(BenchmarkHarness._benchmark_with_threading)

    assert 'getattr(selected_props, "uuid", None)' in source
    assert "clock_gpu_selector = (" in source
    assert '_nvidia_smi(["-i", clock_gpu_selector, "-pm", "1"])' in source
    assert '"--applications-clocks={target_mem_i},{target_sm_i}"' in source


def _wait_for_pid_exit(pid: int, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _pid_exists(pid):
            return True
        time.sleep(0.05)
    return not _pid_exists(pid)


def test_isolated_subprocess_removes_verify_output_tempfile(tmp_path, monkeypatch):
    monkeypatch.setattr(harness_module.tempfile, "tempdir", str(tmp_path))
    harness, config = _cpu_harness(measurement_timeout_seconds=30)

    result = harness._benchmark_with_subprocess(_CpuTransportBenchmark(), config)

    assert not result.errors, result.errors
    assert list(tmp_path.glob("aisp_verify_output_*.pt")) == []


def test_isolated_subprocess_spills_and_reconstructs_large_verify_output(tmp_path, monkeypatch):
    monkeypatch.setattr(harness_module.tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(harness_module, "_VERIFY_OUTPUT_MAX_BYTES", 1)
    benchmark = _CpuTransportBenchmark()
    harness, config = _cpu_harness(measurement_timeout_seconds=30)

    result = harness._benchmark_with_subprocess(benchmark, config)

    assert not result.errors, result.errors
    torch.testing.assert_close(
        benchmark._subprocess_verify_output,
        torch.arange(8, dtype=torch.float32) * 2.0,
    )
    assert list(tmp_path.glob("aisp_verify_output_*.pt")) == []


def _write_worker_probe(
    path: Path,
    *,
    import_delay: float = 0.0,
    setup_delay: float = 0.0,
    warmup_delay: float = 0.0,
    benchmark_unbounded_warmup: bool = False,
    provenance_delay: float = 0.0,
    external_profile_delay: float = 0.0,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dedent("""
        from pathlib import Path
        import time

        import torch

        time.sleep(__import_delay__)

        if __provenance_delay__:
            import core.benchmark.run_manifest as run_manifest
            _capture_runtime_provenance = run_manifest.capture_runtime_provenance

            def _delayed_runtime_provenance():
                time.sleep(__provenance_delay__)
                return _capture_runtime_provenance()

            run_manifest.capture_runtime_provenance = _delayed_runtime_provenance

        if __external_profile_delay__:
            import core.profiling.profiling_runner as profiling_runner

            profiling_runner.check_nsys_available = lambda: True

            def _delayed_nsys_capture(*args, **kwargs):
                time.sleep(__external_profile_delay__)
                return None

            profiling_runner.run_nsys_profiling = _delayed_nsys_capture

        from core.benchmark.verification_mixin import VerificationPayloadMixin
        from core.harness.benchmark_harness import BaseBenchmark, BenchmarkConfig

        class WorkerProbe(VerificationPayloadMixin, BaseBenchmark):
            allow_cpu = True

            def setup(self):
                self.values = torch.arange(1, 9, dtype=torch.float32)
                self.delayed_warmup = False
                Path(__file__).with_suffix(".setup").write_text(str(self._config.setup_timeout_seconds))
                Path(__file__).with_suffix(".warmup").write_text(
                    str(self._config.warmup_timeout_seconds)
                )
                time.sleep(__setup_delay__)

            def benchmark_fn(self):
                if not self.delayed_warmup:
                    self.delayed_warmup = True
                    time.sleep(__warmup_delay__)
                self.output = self.values.square()

            def capture_verification_payload(self):
                self._set_verification_payload(
                    inputs={"values": self.values},
                    output=self.output,
                    batch_size=8,
                    parameter_count=0,
                )

            def get_config(self):
                config = BenchmarkConfig(setup_timeout_seconds=120)
                if __benchmark_unbounded_warmup__:
                    config.warmup_timeout_seconds = None
                return config

        def get_benchmark():
            return WorkerProbe()
    """).replace("__import_delay__", repr(import_delay)).replace(
        "__setup_delay__", repr(setup_delay)
    ).replace("__warmup_delay__", repr(warmup_delay)).replace(
        "__benchmark_unbounded_warmup__", repr(benchmark_unbounded_warmup)
    ).replace("__provenance_delay__", repr(provenance_delay)).replace(
        "__external_profile_delay__", repr(external_profile_delay)
    ))


def test_isolated_subprocess_loads_the_selected_factory_path_when_module_names_match(tmp_path):
    # Independent checkouts can carry the same qualified module name.
    harness, config = _cpu_harness()
    for checkout in ("first", "second"):
        root = tmp_path / checkout
        (root / "core" / "common").mkdir(parents=True)
        path = root / "ch01" / "worker_path_probe.py"
        _write_worker_probe(path)
        benchmark = load_benchmark(path)
        assert benchmark is not None

        result = harness._benchmark_with_subprocess(benchmark, config)

        assert not result.errors, result.errors
        assert path.with_suffix(".setup").is_file()


def test_isolated_subprocess_transports_a_locked_no_limit_setup_setting(tmp_path):
    path = tmp_path / "worker_setup_budget.py"
    _write_worker_probe(path)
    benchmark = load_benchmark(path)
    assert benchmark is not None
    harness, config = _cpu_harness(setup_timeout_seconds=None, locked_fields=["setup_timeout_seconds"])

    result = harness._benchmark_with_subprocess(benchmark, config)

    assert not result.errors, result.errors
    assert path.with_suffix(".setup").read_text() == "None"


def test_finite_setup_budget_covers_worker_bootstrap(tmp_path):
    path = tmp_path / "worker_slow_import.py"
    _write_worker_probe(path, import_delay=1.5)
    benchmark = load_benchmark(path)
    assert benchmark is not None
    harness, config = _cpu_harness(
        setup_timeout_seconds=1,
        measurement_timeout_seconds=5,
        locked_fields=["setup_timeout_seconds", "measurement_timeout_seconds"],
    )

    result = harness._benchmark_with_subprocess(benchmark, config)

    assert result.timeout_stage == "setup"
    assert result.timeout_limit_seconds == 1
    assert result.timeout_duration_seconds is not None
    assert result.timeout_duration_seconds >= 1.0


def test_terminal_setup_receipt_cannot_hide_bootstrap_overrun():
    watchdog = {"setup": {"status": "pending"}}
    tracker = harness_module._PhaseDeadlineTracker(
        limits={"setup": 1.0},
        watchdog=watchdog,
    )
    tracker.record(
        {"stage": "setup", "status": "running", "started_monotonic": 10.0}
    )
    tracker.record(
        {"stage": "setup", "status": "running", "started_monotonic": 11.05}
    )
    tracker.record(
        {
            "stage": "setup",
            "status": "completed",
            "duration": 0.05,
            "finished_monotonic": 11.1,
        }
    )

    timeout = tracker.expired(now=11.1)

    assert timeout is not None
    assert timeout.stage == "setup"
    assert timeout.duration == pytest.approx(1.1)
    assert timeout.limit == 1.0
    assert watchdog["setup"]["status"] == "timeout"


def test_completed_worker_uses_exit_observation_not_delayed_parent_time(monkeypatch):
    real_selector = selectors.DefaultSelector

    class DelayedExitSelector:
        def __init__(self):
            self._selector = real_selector()

        def register(self, *args, **kwargs):
            return self._selector.register(*args, **kwargs)

        def unregister(self, *args, **kwargs):
            return self._selector.unregister(*args, **kwargs)

        def select(self, timeout=None):
            ready = self._selector.select(timeout)
            if any(key.data == "exit" for key, _ in ready):
                time.sleep(0.35)
            return ready

        def close(self):
            self._selector.close()

    monkeypatch.setattr(
        harness_module.selectors,
        "DefaultSelector",
        DelayedExitSelector,
    )
    progress_read_fd, progress_write_fd = os.pipe()
    launched = time.monotonic()
    process = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(0.05)"],
        text=True,
    )
    events = [
        {
            "stage": "measurement",
            "status": "running",
            "started_monotonic": launched + 0.01,
        },
        {
            "stage": "client_exit",
            "status": "running",
            "started_monotonic": launched + 0.02,
        },
    ]
    os.write(
        progress_write_fd,
        "".join(f"{json.dumps(event)}\n" for event in events).encode("utf-8"),
    )
    os.close(progress_write_fd)
    _, config = _cpu_harness(
        setup_timeout_seconds=None,
        measurement_timeout_seconds=0.2,
    )
    watchdog = {
        stage: {"status": "pending"}
        for stage in (
            "setup",
            "warmup",
            "measurement",
            "profiling",
            "runtime_provenance",
            "finalization",
            "serialization",
            "client_exit",
        )
    }

    try:
        timeout = harness_module._supervise_benchmark_subprocess(
            process,
            progress_read_fd,
            config=config,
            measurement_timeout=0.2,
            watchdog=watchdog,
            launched_monotonic=launched,
        )
    finally:
        try:
            os.close(progress_read_fd)
        except OSError:
            pass
        if process.poll() is None:
            process.kill()
            process.wait()

    assert timeout is None
    assert process.returncode == 0


def test_independent_profile_pauses_measurement_until_delivery_resumes():
    watchdog = {
        stage: {"status": "pending"}
        for stage in (
            "setup",
            "warmup",
            "measurement",
            "profiling",
            "runtime_provenance",
            "finalization",
            "serialization",
            "client_exit",
        )
    }
    tracker = harness_module._PhaseDeadlineTracker(
        limits={
            "setup": None,
            "warmup": None,
            "measurement": 0.1,
            "profiling": 2.0,
            "runtime_provenance": 15.0,
            "finalization": None,
            "serialization": None,
            "client_exit": None,
        },
        watchdog=watchdog,
    )
    tracker.record(
        {"stage": "measurement", "status": "running", "started_monotonic": 10.0}
    )
    tracker.record(
        {"stage": "profiling", "status": "running", "started_monotonic": 10.01}
    )
    assert tracker.expired(now=11.0) is None
    tracker.record(
        {
            "stage": "profiling",
            "status": "completed",
            "finished_monotonic": 11.01,
        }
    )
    tracker.record(
        {"stage": "finalization", "status": "running", "started_monotonic": 11.04}
    )
    tracker.record(
        {"stage": "serialization", "status": "running", "started_monotonic": 11.05}
    )
    tracker.record(
        {"stage": "client_exit", "status": "running", "started_monotonic": 11.06}
    )

    assert tracker.expired(now=11.09) is None
    timeout = tracker.expired(now=11.11)
    assert timeout is not None
    assert timeout.stage == "client_exit"
    assert timeout.budget_stage == "measurement"
    assert timeout.limit == pytest.approx(0.1)
    assert timeout.duration == pytest.approx(0.11)


@pytest.mark.parametrize("isolated", [False, True])
def test_unbounded_setup_does_not_spend_the_measurement_budget(tmp_path, isolated, monkeypatch):
    # Setup alone must outlast the measurement budget. Give real CPU work and
    # worker shutdown the same budget as the child warmup receipt test.
    measurement_budget = 5
    path = tmp_path / "worker_slow_setup.py"
    _write_worker_probe(path, setup_delay=measurement_budget + 0.25)
    benchmark = load_benchmark(path)
    assert benchmark is not None
    harness, config = _cpu_harness(
        setup_timeout_seconds=None,
        measurement_timeout_seconds=measurement_budget,
        locked_fields=["setup_timeout_seconds", "measurement_timeout_seconds"],
    )
    # Use the worker's timestamps so queue and pipe delays cannot affect the check.
    remaining_at_start = {}
    record = harness_module._PhaseDeadlineTracker.record

    def observe_phase(tracker, event):
        record(tracker, event)
        if event["status"] == "running":
            remaining_at_start[event["stage"]] = tracker.seconds_until_deadline(
                now=event["started_monotonic"]
            )

    monkeypatch.setattr(harness_module._PhaseDeadlineTracker, "record", observe_phase)
    if isolated:
        result = harness._benchmark_with_subprocess(benchmark, config)
    else:
        result = harness.benchmark(benchmark)

    assert not result.errors, result.errors
    assert result.timing.iterations > 0
    assert path.with_suffix(".setup").read_text() == "None"
    assert remaining_at_start["setup"] is None
    # A relative tolerance on the full budget can hide several milliseconds of setup.
    assert remaining_at_start["measurement"] == pytest.approx(
        config.measurement_timeout_seconds, abs=1e-6
    )


@pytest.mark.parametrize("isolated", [False, True])
def test_warmup_budget_starts_at_warmup_and_retains_its_stage(tmp_path, isolated):
    path = tmp_path / "worker_slow_warmup.py"
    _write_worker_probe(path, setup_delay=0.25, warmup_delay=1.5)
    benchmark = load_benchmark(path)
    assert benchmark is not None
    harness, config = _cpu_harness(
        setup_timeout_seconds=None,
        warmup_timeout_seconds=1,
        measurement_timeout_seconds=1,
        locked_fields=[
            "setup_timeout_seconds",
            "warmup_timeout_seconds",
            "measurement_timeout_seconds",
        ],
    )

    result = (
        harness._benchmark_with_subprocess(benchmark, config)
        if isolated
        else harness.benchmark(benchmark)
    )

    assert result.timeout_stage == "warmup"
    assert result.timeout_limit_seconds == 1
    assert result.timeout_duration_seconds is not None
    assert result.timeout_duration_seconds >= 1.0
    assert "warmup" in (result.validation_message or "")


def test_subprocess_preserves_child_warmup_timeout_receipt(tmp_path, monkeypatch):
    path = tmp_path / "worker_child_warmup_timeout.py"
    _write_worker_probe(path, warmup_delay=1.25)
    benchmark = load_benchmark(path)
    assert benchmark is not None
    harness, config = _cpu_harness(
        setup_timeout_seconds=None,
        warmup_timeout_seconds=1,
        measurement_timeout_seconds=5,
        locked_fields=[
            "setup_timeout_seconds",
            "warmup_timeout_seconds",
            "measurement_timeout_seconds",
        ],
    )

    def wait_for_child_receipt(process, progress_fd, **kwargs):
        process.wait()
        return None

    monkeypatch.setattr(
        harness_module,
        "_supervise_benchmark_subprocess",
        wait_for_child_receipt,
    )

    result = harness._benchmark_with_subprocess(benchmark, config)

    assert result.timeout_stage == "warmup"
    assert result.timeout_limit_seconds == 1
    assert result.timeout_duration_seconds is not None
    assert result.timeout_duration_seconds >= 1.0
    assert '"warmup": {"status": "timeout"' in (result.validation_message or "")
    watchdog = json.loads(result.validation_message or "{}")
    assert watchdog["warmup"]["budget_stage"] == "warmup"


@pytest.mark.parametrize("isolated", [False, True])
def test_explicit_unbounded_warmup_does_not_spend_measurement_budget(tmp_path, isolated):
    path = tmp_path / "worker_unbounded_warmup.py"
    _write_worker_probe(path, warmup_delay=2.5)
    benchmark = load_benchmark(path)
    assert benchmark is not None
    harness, config = _cpu_harness(
        setup_timeout_seconds=None,
        measurement_timeout_seconds=2,
        locked_fields=[
            "setup_timeout_seconds",
            "warmup_timeout_seconds",
            "measurement_timeout_seconds",
        ],
    )
    config.warmup_timeout_seconds = None

    result = (
        harness._benchmark_with_subprocess(benchmark, config)
        if isolated
        else harness.benchmark(benchmark)
    )

    assert not result.errors, result.errors
    assert result.timing.iterations > 0


@pytest.mark.parametrize("isolated", [False, True])
def test_benchmark_declared_unbounded_warmup_survives_config_merge(tmp_path, isolated):
    path = tmp_path / "worker_declared_unbounded_warmup.py"
    _write_worker_probe(path, benchmark_unbounded_warmup=True)
    benchmark = load_benchmark(path)
    assert benchmark is not None
    harness, config = _cpu_harness()

    result = (
        harness._benchmark_with_subprocess(benchmark, config)
        if isolated
        else harness.benchmark(benchmark)
    )

    assert not result.errors, result.errors
    assert path.with_suffix(".warmup").read_text() == "None"


def test_profiled_timing_loop_spends_measurement_budget(tmp_path):
    benchmark = _SlowProfileBenchmark()
    harness, config = _cpu_harness(
        measurement_timeout_seconds=2,
        profiling_timeout_seconds=5,
    )
    config.enable_profiling = True
    config.profiling_output_dir = str(tmp_path / "profile")

    result = harness._benchmark_with_subprocess(benchmark, config)

    assert result.timeout_stage == "measurement"
    assert result.timeout_limit_seconds == 2


def test_external_profile_capture_uses_its_independent_budget(tmp_path):
    path = tmp_path / "worker_slow_external_profile.py"
    _write_worker_probe(path, external_profile_delay=2.5)
    benchmark = load_benchmark(path)
    assert benchmark is not None
    harness, config = _cpu_harness(
        setup_timeout_seconds=None,
        measurement_timeout_seconds=2,
        profiling_timeout_seconds=5,
        locked_fields=[
            "setup_timeout_seconds",
            "measurement_timeout_seconds",
            "profiling_timeout_seconds",
        ],
    )
    config.enable_profiling = True
    config.enable_nsys = True
    config.profiling_output_dir = str(tmp_path / "profile")

    started = time.monotonic()
    result = harness._benchmark_with_subprocess(benchmark, config)
    elapsed = time.monotonic() - started

    assert elapsed >= 2.5
    assert not result.errors, result.errors
    assert result.timeout_stage is None
    assert result.timing.mean_ms < 100


def test_external_profile_capture_expires_its_own_budget(tmp_path):
    path = tmp_path / "worker_profile_timeout.py"
    _write_worker_probe(path, external_profile_delay=1.25)
    benchmark = load_benchmark(path)
    assert benchmark is not None
    harness, config = _cpu_harness(
        setup_timeout_seconds=None,
        measurement_timeout_seconds=5,
        profiling_timeout_seconds=1,
        locked_fields=[
            "setup_timeout_seconds",
            "measurement_timeout_seconds",
            "profiling_timeout_seconds",
        ],
    )
    config.enable_profiling = True
    config.enable_nsys = True
    config.profiling_output_dir = str(tmp_path / "profile")

    result = harness._benchmark_with_subprocess(benchmark, config)

    assert result.timeout_stage == "profiling"
    assert result.timeout_limit_seconds == 1
    watchdog = json.loads(result.validation_message or "{}")
    assert watchdog["profiling"]["budget_stage"] == "profiling"


def test_external_profile_cannot_hide_timing_with_unbounded_profile_budget(tmp_path):
    benchmark = _SlowProfileBenchmark()
    harness, config = _cpu_harness(measurement_timeout_seconds=2)
    config.enable_profiling = True
    config.enable_nsys = True
    config.profiling_timeout_seconds = None
    config.profiling_output_dir = str(tmp_path / "profile")

    result = harness._benchmark_with_subprocess(benchmark, config)

    assert result.timeout_stage == "measurement"
    assert result.timeout_limit_seconds == 2


def test_long_runtime_provenance_does_not_spend_measurement_budget(tmp_path):
    path = tmp_path / "worker_slow_provenance.py"
    _write_worker_probe(path, provenance_delay=2.5)
    benchmark = load_benchmark(path)
    assert benchmark is not None
    harness, config = _cpu_harness(
        setup_timeout_seconds=None,
        measurement_timeout_seconds=2,
        locked_fields=["setup_timeout_seconds", "measurement_timeout_seconds"],
    )

    started = time.monotonic()
    result = harness._benchmark_with_subprocess(benchmark, config)
    elapsed = time.monotonic() - started

    assert elapsed >= 2.5
    assert not result.errors, result.errors
    assert result.timeout_stage is None


@pytest.mark.skipif(os.name != "posix", reason="process-group lifecycle requires POSIX")
def test_successful_subprocess_reaps_fork_child_that_inherits_progress_pipe(tmp_path):
    pid_path = tmp_path / "forked-descendant.pid"
    benchmark = _ForkedDescendantBenchmark()
    benchmark.pid_path = str(pid_path)
    harness, config = _cpu_harness(measurement_timeout_seconds=5)
    child_pid = None

    try:
        result = harness._benchmark_with_subprocess(benchmark, config)
        assert not result.errors, result.errors
        assert pid_path.exists(), "forked descendant did not start"
        child_pid = int(pid_path.read_text(encoding="utf-8"))
        assert _wait_for_pid_exit(child_pid), f"forked descendant {child_pid} survived"
    finally:
        if child_pid is None and pid_path.exists():
            child_pid = int(pid_path.read_text(encoding="utf-8"))
        if child_pid is not None and _pid_exists(child_pid):
            os.kill(child_pid, signal.SIGKILL)


def test_isolated_subprocess_preserves_a_skip_before_device_execution():
    harness, config = _cpu_harness()

    with pytest.raises(RuntimeError, match="^SKIPPED: required launcher is unavailable$"):
        harness._benchmark_with_subprocess(_UnavailableBenchmark(), config)


@pytest.mark.parametrize("isolated", [False, True])
def test_non_timeout_worker_failure_has_no_timeout_receipt(isolated):
    harness, config = _cpu_harness(measurement_timeout_seconds=5)

    result = (
        harness._benchmark_with_subprocess(_HardFailureBenchmark(), config)
        if isolated
        else harness.benchmark(_HardFailureBenchmark())
    )

    assert any("hard setup failure" in error for error in result.errors)
    assert result.timeout_stage is None
    assert result.timeout_duration_seconds is None
    assert result.timeout_limit_seconds is None


@pytest.mark.skipif(os.name != "posix", reason="process-group lifecycle requires POSIX")
def test_finalization_timeout_reaps_gil_blocked_worker_and_descendant(tmp_path):
    pid_path = tmp_path / "teardown-descendant.pid"
    benchmark = _TermResistantTeardownBenchmark()
    benchmark.pid_path = str(pid_path)
    harness, config = _cpu_harness(
        measurement_timeout_seconds=1,
        setup_timeout_seconds=None,
    )
    child_pid = None

    try:
        result = harness._benchmark_with_subprocess(benchmark, config)
        assert result.timeout_stage == "finalization"
        assert result.timeout_limit_seconds == 1
        assert result.timeout_duration_seconds is not None
        assert result.timeout_duration_seconds >= 1
        assert '"budget_stage": "measurement"' in (result.validation_message or "")
        assert pid_path.exists(), "teardown descendant did not start before timeout"
        child_pid = int(pid_path.read_text(encoding="utf-8"))
        assert _wait_for_pid_exit(child_pid), f"timed-out descendant {child_pid} survived"
    finally:
        if child_pid is None and pid_path.exists():
            child_pid = int(pid_path.read_text(encoding="utf-8"))
        if child_pid is not None and _pid_exists(child_pid):
            os.kill(child_pid, signal.SIGKILL)


def test_thread_finalization_timeout_keeps_structured_stage():
    benchmark = _SlowThreadTeardownBenchmark()
    harness, _ = _cpu_harness(measurement_timeout_seconds=0.2)

    result = harness.benchmark(benchmark)

    assert result.timeout_stage == "finalization"
    assert result.timeout_limit_seconds == pytest.approx(0.2)
    assert result.timeout_duration_seconds is not None
    assert result.timeout_duration_seconds >= 0.2
    assert benchmark.teardown_finished.wait(2)


@pytest.mark.skipif(os.name != "posix", reason="process-group lifecycle requires POSIX")
@pytest.mark.parametrize("setup_timeout_seconds", [300, None])
def test_subprocess_timeout_reaps_term_resistant_descendant(tmp_path, setup_timeout_seconds):
    pid_path = tmp_path / "descendant.pid"
    benchmark = _TermResistantDescendantBenchmark()
    benchmark.pid_path = str(pid_path)
    harness, config = _cpu_harness(measurement_timeout_seconds=1, setup_timeout_seconds=setup_timeout_seconds)
    child_pid = None

    try:
        result = harness._benchmark_with_subprocess(benchmark, config)
        assert result.timeout_stage == "measurement"
        assert pid_path.exists(), "benchmark descendant did not start before timeout"
        child_pid = int(pid_path.read_text(encoding="utf-8"))
        assert _wait_for_pid_exit(child_pid), f"timed-out descendant {child_pid} survived"
    finally:
        if child_pid is None and pid_path.exists():
            child_pid = int(pid_path.read_text(encoding="utf-8"))
        if child_pid is not None and _pid_exists(child_pid):
            os.kill(child_pid, signal.SIGKILL)


@pytest.mark.skipif(os.name != "posix", reason="process-group lifecycle requires POSIX")
def test_cuda_binary_capture_timeout_reaps_compiler_descendants(tmp_path):
    pid_path = tmp_path / "compiler-descendant.pid"
    child_code = (
        "import os,pathlib,signal,sys,time;"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN);"
        "pathlib.Path(sys.argv[1]).write_text(str(os.getpid()), encoding='utf-8');"
        "time.sleep(60)"
    )
    parent_code = (
        "import subprocess,sys,time;"
        "subprocess.Popen([sys.executable, '-c', sys.argv[1], sys.argv[2]], "
        "stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL);"
        "time.sleep(60)"
    )
    child_pid = None

    try:
        with pytest.raises(subprocess.TimeoutExpired):
            _run_subprocess_capture(
                [sys.executable, "-c", parent_code, child_code, str(pid_path)],
                cwd=tmp_path,
                timeout=3,
            )
        assert pid_path.exists(), "compiler descendant did not start before timeout"
        child_pid = int(pid_path.read_text(encoding="utf-8"))
        assert _wait_for_pid_exit(child_pid), f"timed-out compiler descendant {child_pid} survived"
    finally:
        if child_pid is None and pid_path.exists():
            child_pid = int(pid_path.read_text(encoding="utf-8"))
        if child_pid is not None and _pid_exists(child_pid):
            os.kill(child_pid, signal.SIGKILL)


@pytest.mark.parametrize("invalid_sample", [math.nan, math.inf, -0.001])
def test_timing_statistics_reject_invalid_samples(invalid_sample):
    harness, config = _cpu_harness()

    with pytest.raises(ValueError, match="finite and nonnegative"):
        harness._compute_stats([1.0, invalid_sample], config)


def test_full_benchmark_loop_does_not_credit_nan_reported_time():
    harness, _ = _cpu_harness()

    with pytest.raises(ValueError, match="finite and nonnegative"):
        harness.benchmark(_InvalidReportedTimingBenchmark())


def test_output_comparison_rejects_unbounded_tolerance():
    expected = torch.tensor([0.0])
    different = torch.tensor([1_000_000.0])

    with pytest.raises(ValueError, match="finite and nonnegative"):
        VerifyRunner().compare_perf_outputs(
            expected,
            different,
            tolerance=(math.inf, math.inf),
        )
