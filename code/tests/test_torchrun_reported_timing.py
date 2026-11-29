from __future__ import annotations

import json
import os
import signal
import socket
import sys
import threading
from pathlib import Path

import psutil
import pytest
import torch

from core.benchmark.bench_commands import _apply_suite_timeout
from core.benchmark.expectations import RunProvenance
from core.benchmark.models import BenchmarkResult
from core.harness.benchmark_harness import (
    BenchmarkConfig,
    BenchmarkHarness,
    BenchmarkMode,
    TorchrunLaunchSpec,
    _benchmark_config_receipt,
)
from core.harness.run_benchmarks import (
    _expectation_provenance_from_result,
    _timing_configuration_receipt,
)
from core.harness.suite_deadline import SuiteDeadlineExceeded


class _CpuTorchrunTarget:
    name = "reported_timing_cpu_control"

    def __init__(
        self,
        script_path: Path,
        *,
        timing_iterations_per_sample: int,
    ) -> None:
        self.script_path = script_path
        self.timing_iterations_per_sample = timing_iterations_per_sample

    def get_torchrun_spec(self, config: BenchmarkConfig) -> TorchrunLaunchSpec:
        return TorchrunLaunchSpec(
            script_path=self.script_path,
            script_args=[str(self.script_path.with_suffix(".timing"))],
            config_arg_map={
                "iterations": "--iterations",
                "warmup": "--warmup",
            },
            name=self.name,
            timing_source="rank0_time_per_iter_ms",
            timing_iterations_per_sample=self.timing_iterations_per_sample,
        )


def _cpu_harness(*, iterations: int = 6) -> tuple[BenchmarkHarness, BenchmarkConfig]:
    config = BenchmarkConfig(
        device=torch.device("cpu"),
        iterations=iterations,
        warmup=5,
        nproc_per_node=1,
        measurement_timeout_seconds=60,
        enable_profiling=False,
        enable_memory_tracking=False,
        use_subprocess=False,
        enforce_environment_validation=False,
    )
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        config.rdzv_endpoint = f"127.0.0.1:{listener.getsockname()[1]}"
    return BenchmarkHarness(mode=BenchmarkMode.CUSTOM, config=config), config


def test_real_torchrun_uses_declared_worker_iteration_mean(tmp_path: Path) -> None:
    script_path = tmp_path / "cpu_timing_worker.py"
    timing_path = script_path.with_suffix(".timing")
    script_path.write_text(
        """import argparse
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("timing_path", type=Path)
parser.add_argument("--iterations", type=int, required=True)
parser.add_argument("--warmup", type=int, required=True)
args = parser.parse_args()

def work():
    return sum(value * value for value in range(20_000))

for _ in range(args.warmup):
    work()
samples_ms = []
for _ in range(args.iterations):
    start_ns = time.perf_counter_ns()
    result = work()
    samples_ms.append((time.perf_counter_ns() - start_ns) / 1_000_000.0)
if result <= 0:
    raise RuntimeError("CPU timing control did not execute")
mean_ms = sum(samples_ms) / len(samples_ms)
encoded = f"{mean_ms:.9f}"
args.timing_path.write_text(encoded, encoding="utf-8")
print(f"rank0 time_per_iter_ms: {encoded}", flush=True)
""",
        encoding="utf-8",
    )
    harness, config = _cpu_harness(iterations=6)

    result = harness._benchmark_with_torchrun(
        _CpuTorchrunTarget(
            script_path,
            timing_iterations_per_sample=config.iterations,
        ),
        config,
    )

    reported_ms = float(timing_path.read_text(encoding="utf-8"))
    assert not result.errors, result.errors
    assert result.timing.mean_ms == pytest.approx(reported_ms)
    assert result.timing.raw_times_ms == pytest.approx([reported_ms])
    assert result.timing.sample_scope == "rank0_iteration_mean"
    assert result.timing.iterations == 1
    assert result.timing.iterations_per_sample == config.iterations
    assert result.timing.percentiles == {}
    assert result.timing.p50_ms is None
    assert result.timing.p99_ms is None
    assert result.custom_metrics["torchrun.process_wall_ms"] > 0
    restored = BenchmarkResult.model_validate_json(result.model_dump_json())
    assert restored.timing.sample_scope == "rank0_iteration_mean"
    assert restored.timing.iterations_per_sample == config.iterations


def test_real_torchrun_leaves_unreported_warmup_unknown(tmp_path: Path) -> None:
    script_path = tmp_path / "cpu_worker_reports_only_timing.py"
    script_path.write_text('print("rank0 time_per_iter_ms: 1.0", flush=True)\n')

    class TimingOnlyTarget(_CpuTorchrunTarget):
        def get_torchrun_spec(self, config: BenchmarkConfig) -> TorchrunLaunchSpec:
            return TorchrunLaunchSpec(
                script_path=self.script_path,
                timing_source="rank0_time_per_iter_ms",
                timing_iterations_per_sample=self.timing_iterations_per_sample,
            )

    harness, config = _cpu_harness(iterations=6)
    config.warmup = 7
    run = harness._benchmark_with_torchrun(
        TimingOnlyTarget(script_path, timing_iterations_per_sample=6),
        config,
    )
    assert not run.errors
    assert run.timing.sample_scope == "rank0_iteration_mean"
    assert run.timing.warmup_iterations is None
    restored = BenchmarkResult.model_validate_json(run.model_dump_json())
    assert restored.timing.warmup_iterations is None

    receipt = _timing_configuration_receipt(
        iterations=config.iterations,
        warmup=config.warmup,
        adaptive_iterations=config.adaptive_iterations,
        timing=run.timing,
        applied_config=_benchmark_config_receipt(config, source="launcher"),
    )
    assert receipt["launcher_config"]["warmup"] == 7
    assert receipt["observed_warmup_iterations"] is None
    provenance = _expectation_provenance_from_result(
        {"baseline_timing_configuration": receipt},
        git_commit="a" * 40,
        hardware_key="cpu",
        profile_name="none",
        timestamp="2026-11-27T00:00:00+00:00",
    )
    assert provenance.iterations == 1
    assert provenance.warmup_iterations is None
    assert RunProvenance.from_dict(provenance.to_dict()) == provenance


def test_real_torchrun_preserves_fractional_measurement_timeout(tmp_path: Path) -> None:
    script_path = tmp_path / "cpu_worker_hangs.py"
    script_path.write_text(
        "import threading\nthreading.Event().wait()\n",
        encoding="utf-8",
    )
    harness, config = _cpu_harness(iterations=1)
    config.measurement_timeout_seconds = 0.25

    prior_handler = signal.signal(signal.SIGTERM, signal.SIG_IGN)
    try:
        result = harness._benchmark_with_torchrun(
            _CpuTorchrunTarget(
                script_path,
                timing_iterations_per_sample=1,
            ),
            config,
        )
        assert signal.getsignal(signal.SIGTERM) == signal.SIG_IGN
    finally:
        signal.signal(signal.SIGTERM, prior_handler)

    # An elastic agent that inherited SIG_IGN could have launched the rank
    # after the coordinator took its first cleanup snapshot.
    surviving = []
    for process in psutil.process_iter(["cmdline", "status"]):
        argv = process.info["cmdline"] or []
        if (
            "core.harness.torchrun_wrapper" in argv and str(script_path) in argv
            and process.info["status"] != psutil.STATUS_ZOMBIE
        ):
            try:
                process.kill()
            except psutil.NoSuchProcess:
                continue
            surviving.append(process.pid)
    assert not surviving, f"Torchrun left benchmark ranks running after timeout: {surviving}"

    assert result.timeout_stage == "measurement"
    assert result.timeout_limit_seconds == pytest.approx(0.25)
    assert "Torchrun launch exceeded timeout" in result.errors


def _write_cancellable_rank(script_path: Path) -> None:
    script_path.write_text(
        """import json
import os
import signal
import sys
import threading
from pathlib import Path

import psutil

def exit_after_diagnostics(_signum, _frame):
    print("rank cleanup stdout", flush=True)
    print("rank cleanup stderr", file=sys.stderr, flush=True)
    raise SystemExit(0)

signal.signal(
    signal.SIGTERM,
    exit_after_diagnostics if os.environ.get("AISP_TEST_TORCHRUN_EXIT_ON_TERM") == "1" else signal.SIG_IGN,
)
print("rank reached stdout", flush=True)
print("rank reached stderr", file=sys.stderr, flush=True)
marker = Path(sys.argv[1])
temporary = marker.with_suffix(".tmp")
temporary.write_text(json.dumps({
    "pid": os.getpid(),
    "pgid": os.getpgrp(),
    "parent": os.getppid(),
    "created": psutil.Process().create_time(),
}))
temporary.replace(marker)
threading.Event().wait()
""",
        encoding="utf-8",
    )


def _assert_owned_rank_exited(script_path: Path) -> None:
    receipt = json.loads(script_path.with_suffix(".timing").read_text(encoding="utf-8"))
    still_running = False
    try:
        rank = psutil.Process(receipt["pid"])
        if rank.create_time() == receipt["created"] and rank.status() != psutil.STATUS_ZOMBIE:
            still_running = True
            rank.kill()
    except psutil.NoSuchProcess:
        pass
    assert receipt["pid"] == receipt["pgid"] != receipt["parent"]
    assert not still_running, "Torchrun left the detached rank running"


def test_real_torchrun_timeout_reaps_detached_rank_and_retains_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AISP_CAPTURE_SUBPROCESS_STDOUT", raising=False)
    monkeypatch.delenv("AISP_CAPTURE_SUBPROCESS_STDERR", raising=False)
    monkeypatch.delenv("AISP_TEST_TORCHRUN_EXIT_ON_TERM", raising=False)
    script_path = tmp_path / "cpu_worker_ignores_sigterm.py"
    _write_cancellable_rank(script_path)
    harness, config = _cpu_harness(iterations=1)
    # Exercise the configured timeout after PyTorch starts the actual rank.
    config.measurement_timeout_seconds = 10.0
    config.subprocess_stderr_dir = tmp_path / "worker_logs"
    target = _CpuTorchrunTarget(script_path, timing_iterations_per_sample=1)

    result = harness._benchmark_with_torchrun(target, config)

    _assert_owned_rank_exited(script_path)
    assert result.timeout_stage == "measurement"
    assert result.errors == ["Torchrun launch exceeded timeout"]
    for stream in ("stdout", "stderr"):
        log = config.subprocess_stderr_dir / f"torchrun_{target.name}_subprocess.{stream}.log"
        assert f"rank reached {stream}" in log.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("interrupt_signal", "expected_error"),
    ((signal.SIGALRM, SuiteDeadlineExceeded), (signal.SIGINT, KeyboardInterrupt), (signal.SIGTERM, SystemExit)),
)
def test_real_torchrun_interrupt_reaps_the_rank_and_retains_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interrupt_signal, expected_error,
) -> None:
    monkeypatch.delenv("AISP_CAPTURE_SUBPROCESS_STDOUT", raising=False)
    monkeypatch.delenv("AISP_CAPTURE_SUBPROCESS_STDERR", raising=False)
    graceful = interrupt_signal == signal.SIGINT
    monkeypatch.setenv("AISP_TEST_TORCHRUN_EXIT_ON_TERM", "1" if graceful else "0")
    script_path = tmp_path / "cpu_worker_cancellation.py"
    _write_cancellable_rank(script_path)
    harness, config = _cpu_harness(iterations=1)
    config.subprocess_stderr_dir = tmp_path / "worker_logs"
    target = _CpuTorchrunTarget(script_path, timing_iterations_per_sample=1)
    restore_alarm = _apply_suite_timeout(config.measurement_timeout_seconds)
    # Deliver the actual suite handler when the live rank reports readiness.
    signal.setitimer(signal.ITIMER_REAL, 0)
    stopped = threading.Event()

    def interrupt_after_launch() -> None:
        while not stopped.wait(0.01):
            if script_path.with_suffix(".timing").is_file():
                os.kill(os.getpid(), interrupt_signal)
                return

    interrupter = threading.Thread(target=interrupt_after_launch)
    interrupter.start()
    try:
        with pytest.raises(expected_error) as interruption:
            harness._benchmark_with_torchrun(target, config)
    finally:
        stopped.set()
        interrupter.join()
        restore_alarm()
        if script_path.with_suffix(".timing").is_file():
            _assert_owned_rank_exited(script_path)

    if interrupt_signal == signal.SIGTERM:
        assert interruption.value.code == 128 + signal.SIGTERM
    for stream in ("stdout", "stderr"):
        log = config.subprocess_stderr_dir / f"torchrun_{target.name}_subprocess.{stream}.log"
        captured = log.read_text(encoding="utf-8")
        assert f"rank reached {stream}" in captured
        if graceful:
            assert f"rank cleanup {stream}" in captured


def test_real_torchrun_rejects_missing_declared_worker_timing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AISP_CAPTURE_SUBPROCESS_STDERR", raising=False)
    script_path = tmp_path / "cpu_worker_without_timing.py"
    script_path.write_text(
        """import argparse
import sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("timing_path", type=Path)
parser.add_argument("--iterations", type=int, required=True)
parser.add_argument("--warmup", type=int, required=True)
args = parser.parse_args()
value = sum(item * item for item in range(args.iterations + args.warmup))
args.timing_path.write_text(str(value), encoding="utf-8")
print("worker completed without a timing record", file=sys.stderr, flush=True)
""",
        encoding="utf-8",
    )
    harness, config = _cpu_harness(iterations=2)
    config.subprocess_stderr_dir = tmp_path / "worker_logs"
    target = _CpuTorchrunTarget(script_path, timing_iterations_per_sample=config.iterations)

    with pytest.raises(RuntimeError, match="requires exactly one"):
        harness._benchmark_with_torchrun(target, config)
    stderr_log = config.subprocess_stderr_dir / f"torchrun_{target.name}_subprocess.stderr.log"
    assert "worker completed without a timing record" in stderr_log.read_text(encoding="utf-8")


def test_missing_torchrun_python_is_a_launch_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    script = tmp_path / "rank.py"
    script.write_text("print('unused rank')\n")
    harness, config = _cpu_harness(iterations=1)
    missing = tmp_path / "missing-python"
    monkeypatch.setattr(sys, "executable", str(missing))
    target = _CpuTorchrunTarget(script, timing_iterations_per_sample=1)

    with pytest.raises(RuntimeError, match="selected Python interpreter is missing") as failure:
        harness._benchmark_with_torchrun(target, config)

    assert "SKIPPED" not in str(failure.value)
    assert isinstance(failure.value.__cause__, FileNotFoundError)
    assert failure.value.__cause__.filename == str(missing)


def test_missing_torchrun_worker_log_keeps_its_own_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    script = tmp_path / "rank.py"
    script.write_text("print('rank0 time_per_iter_ms: 1.0', flush=True)\n")
    harness, config = _cpu_harness(iterations=1)
    target = _CpuTorchrunTarget(script, timing_iterations_per_sample=1)
    real_read_text = Path.read_text

    def lose_stdout(path, *args, **kwargs):
        if path.name == "stdout" and path.parent.name.startswith("aisp-torchrun-"):
            path.unlink()
        return real_read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", lose_stdout)
    with pytest.raises(FileNotFoundError) as failure:
        harness._benchmark_with_torchrun(target, config)

    assert Path(failure.value.filename).name == "stdout"


@pytest.mark.parametrize(
    ("kwargs", "message"),
    (
        (
            {"timing_source": "rank0_time_per_iter_ms"},
            "requires a positive timing_iterations_per_sample",
        ),
        (
            {"timing_source": "rank0_time_per_iter_ms", "timing_iterations_per_sample": 0},
            "requires a positive timing_iterations_per_sample",
        ),
        (
            {"timing_source": "process_wall", "timing_iterations_per_sample": 2},
            "process_wall timing cannot declare",
        ),
        ({"timing_source": "unknown"}, "Unsupported torchrun timing_source"),
    ),
)
def test_torchrun_timing_spec_rejects_ambiguous_contracts(
    kwargs: dict[str, object],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        TorchrunLaunchSpec(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize("encoded", ("nan", "inf", "0", "-2", "not-a-number"))
def test_rank0_worker_timing_rejects_invalid_values(encoded: str) -> None:
    with pytest.raises(RuntimeError, match="numeric|finite and positive"):
        BenchmarkHarness._extract_rank0_time_per_iter_ms(
            [f"rank0 time_per_iter_ms: {encoded}"]
        )
