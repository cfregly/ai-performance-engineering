"""Verify clock-owning CLI wrappers wait for their child to exit."""

from __future__ import annotations

import contextlib
import json
import os
import selectors
import signal
import socket
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import pytest

from tests.signal_test_utils import reset_child_signals_preexec

_PERSISTENT_SIGNAL_CASES = (
    signal.SIGINT,
    signal.SIGTERM,
    signal.SIGHUP,
    signal.SIGQUIT,
)

_RESTORE_FAILURE_NOTE = (
    "GPU clock state cleanup failed after 0.001s: restore readback failed"
)


_FIXTURE_OWNER = """
from contextlib import contextmanager
from importlib import import_module
import logging
import os
from pathlib import Path
import sys
import warnings

from core.utils.cooperative_subprocess import unwind_on_process_termination

state = Path(os.environ["AISP_TEST_CLOCK_CUSTODY_DIRECTORY"]) / "clocks"

if os.environ.get("AISP_TEST_CONFIGURE_LOGGING") == "1":
    logging.basicConfig(level=logging.WARNING)


@contextmanager
def lock_clocks(*args, **kwargs):
    with unwind_on_process_termination():
        state.write_text("locked")
        try:
            yield 1.0, 1.0
        finally:
            state.write_text("restored")
            diagnostic_mode = os.environ.get("AISP_TEST_CLOCK_RESTORE_DIAGNOSTIC")
            if diagnostic_mode == "logging":
                logging.getLogger("core.harness.benchmark_harness").warning(
                    "GPU clock cleanup probe warning"
                )
            elif diagnostic_mode == "warning":
                warnings.warn("NVML shutdown probe warning", RuntimeWarning)


wrapper = import_module(sys.argv[1])
wrapper.lock_gpu_clocks = lock_clocks
wrapper._resolve_physical_device_index = lambda _device: 0
wrapper._app_clock_snapshot = lambda _device: {}
if hasattr(wrapper, "torch"):
    wrapper.torch.cuda.is_available = lambda: True
    wrapper.torch.cuda.device_count = lambda: 1
else:
    wrapper.resolve_local_rank = lambda **_: 0
sys.argv = [sys.argv[1], *sys.argv[2:]]
raise SystemExit(wrapper.main())
"""

_FIXTURE_LOCK_EXCEPTION_OWNER = r"""
from importlib import import_module
import os
from pathlib import Path
import sys

wrapper_name, child_marker_raw = sys.argv[1:3]
child_marker = Path(child_marker_raw)


def failed_lock(*args, **kwargs):
    error = RuntimeError("clock acquisition failed")
    error.add_note(os.environ["AISP_TEST_RESTORE_NOTE"])
    raise error


wrapper = import_module(wrapper_name)
wrapper.lock_gpu_clocks = failed_lock
wrapper._resolve_physical_device_index = lambda _device: 0
wrapper._app_clock_snapshot = lambda _device: {}
if hasattr(wrapper, "torch"):
    wrapper.torch.cuda.is_available = lambda: True
    wrapper.torch.cuda.device_count = lambda: 1
else:
    wrapper.resolve_local_rank = lambda **_: 0
sys.argv = [wrapper_name, *sys.argv[3:]]
raise SystemExit(wrapper.main())
"""

_FIXTURE_ACQUISITION_RESTORE_NOTE_OWNER = r"""
from contextlib import contextmanager
from importlib import import_module
import os
from pathlib import Path
import signal
import socket
import sys

wrapper_name, state_raw, address = sys.argv[1:4]
state = Path(state_raw)


@contextmanager
def lock_with_restore_note(*args, **kwargs):
    state.write_text("locked")
    with socket.socket(socket.AF_UNIX) as connection:
        connection.connect(address)
        connection.sendall(f"{os.getpid()}\n".encode())
    try:
        signal.pause()
        raise AssertionError("clock acquisition resumed without a signal")
    except BaseException as error:
        error.add_note(os.environ["AISP_TEST_RESTORE_NOTE"])
        raise
    finally:
        state.write_text("restored")


wrapper = import_module(wrapper_name)
wrapper.lock_gpu_clocks = lock_with_restore_note
wrapper._resolve_physical_device_index = lambda _device: 0
wrapper._app_clock_snapshot = lambda _device: {}
if hasattr(wrapper, "torch"):
    wrapper.torch.cuda.is_available = lambda: True
    wrapper.torch.cuda.device_count = lambda: 1
else:
    wrapper.resolve_local_rank = lambda **_: 0
sys.argv = [wrapper_name, *sys.argv[4:]]
raise SystemExit(wrapper.main())
"""

_FIXTURE_RECORDED_SIGNAL_RESTORE_ERROR_OWNER = r"""
from contextlib import contextmanager
from importlib import import_module
import os
import signal
import sys

wrapper_name = sys.argv[1]


@contextmanager
def lock_then_fail_restore(*args, **kwargs):
    yield 1.0, 1.0
    error = RuntimeError("clock restore failed")
    error.add_note(os.environ["AISP_TEST_RESTORE_NOTE"])
    raise error


def command_after_recorded_signal(*args, state_callback=None, **kwargs):
    state_callback("started", {"process_id": os.getpid()})
    os.kill(os.getpid(), signal.SIGTERM)
    return {
        "returncode": 0,
        "execution": {"process_group_id": None},
    }


wrapper = import_module(wrapper_name)
wrapper.lock_gpu_clocks = lock_then_fail_restore
wrapper.run_cooperative_process = command_after_recorded_signal
wrapper._resolve_physical_device_index = lambda _device: 0
wrapper._app_clock_snapshot = lambda _device: {}
if hasattr(wrapper, "torch"):
    wrapper.torch.cuda.is_available = lambda: True
    wrapper.torch.cuda.device_count = lambda: 1
else:
    wrapper.resolve_local_rank = lambda **_: 0
sys.argv = [wrapper_name, *sys.argv[2:]]
raise SystemExit(wrapper.main())
"""

_FIXTURE_SYNCHRONIZED_WRAPPER_ERROR_OWNER = r"""
from contextlib import contextmanager
from importlib import import_module
import json
import os
import runpy
import socket
import sys
from types import ModuleType

wrapper_name, error_phase, address, invocation = sys.argv[1:5]


def synchronize_error():
    with socket.socket(socket.AF_UNIX) as connection:
        connection.connect(address)
        connection.sendall(b"ready\n")
        if connection.recv(1) != b"g":
            raise AssertionError("error fixture was not released")


@contextmanager
def lock_with_error(*args, **kwargs):
    if error_phase == "pre_lock":
        synchronize_error()
        raise RuntimeError("clock acquisition failed")
    yield 1.0, 1.0
    synchronize_error()
    raise RuntimeError("clock restore failed")


sys.argv = [wrapper_name, *sys.argv[5:]]

if invocation == "api":
    wrapper = import_module(wrapper_name)
    wrapper.lock_gpu_clocks = lock_with_error
    wrapper._resolve_physical_device_index = lambda _device: 0
    wrapper._app_clock_snapshot = lambda _device: {}
    if hasattr(wrapper, "torch"):
        wrapper.torch.cuda.is_available = lambda: True
        wrapper.torch.cuda.device_count = lambda: 1
    else:
        wrapper.resolve_local_rank = lambda **_: 0
    try:
        wrapper.main()
    except RuntimeError as error:
        print(f"DIRECT_API_ERROR {json.dumps({'error': str(error)})}")
        raise SystemExit(0)
    raise AssertionError("direct wrapper API did not raise the clock error")

from core.harness import benchmark_harness
import torch

benchmark_harness.lock_gpu_clocks = lock_with_error
benchmark_harness._resolve_physical_device_index = lambda _device: 0
torch.cuda.is_available = lambda: True
torch.cuda.device_count = lambda: 1

pynvml = ModuleType("pynvml")
pynvml.NVML_CLOCK_SM = 0
pynvml.NVML_CLOCK_MEM = 1
pynvml.nvmlInit = lambda: None
pynvml.nvmlShutdown = lambda: None
pynvml.nvmlDeviceGetHandleByIndex = lambda _device: 0
pynvml.nvmlDeviceGetApplicationsClock = lambda _handle, _clock: 0
pynvml.nvmlDeviceGetClockInfo = lambda _handle, _clock: 0
sys.modules["pynvml"] = pynvml

runpy.run_module(wrapper_name, run_name="__main__")
"""

_FIXTURE_BEFORE_COMMAND_OWNER = r"""
from contextlib import contextmanager
from importlib import import_module
import json
import os
from pathlib import Path
import signal
import socket
import sys

from core.utils.cooperative_subprocess import (
    CooperativeProcessInterrupted,
    unwind_on_process_termination,
)

wrapper_name, state_raw, marker_raw, address = sys.argv[1:5]
state = Path(state_raw)
marker = Path(marker_raw)


@contextmanager
def lock_clocks(*args, **kwargs):
    with unwind_on_process_termination():
        state.write_text("locked")
        try:
            yield 1.0, 1.0
        finally:
            state.write_text("restored")


def before_command(*args, state_callback=None, **kwargs):
    with socket.socket(socket.AF_UNIX) as connection:
        connection.connect(address)
        connection.sendall(f"{os.getpid()}\n".encode())
    signal.pause()
    cancelled = []
    state_callback("starting", {"cancel": cancelled.append})
    if cancelled:
        received = signal.Signals(cancelled[0])
        result = {
            "returncode": None,
            "execution": {
                "process_id": None,
                "process_group_id": None,
                "start_new_session": True,
                "launch_skipped": True,
            },
            "cancellation": {
                "signal": received.name,
                "received_signal": received.name,
                "process_group_id": None,
                "status": "not_started",
                "repeated_interrupts": 0,
                "signal_forwarded": False,
            },
        }
        state_callback("cleanup_completed", {
            "process_id": None,
            "returncode": None,
            "launch_skipped": True,
        })
        raise CooperativeProcessInterrupted(result)
    marker.write_text("command owner started")
    return {
        "returncode": 0,
        "execution": {"process_group_id": None},
    }


wrapper = import_module(wrapper_name)
wrapper.lock_gpu_clocks = lock_clocks
wrapper.run_cooperative_process = before_command
wrapper._resolve_physical_device_index = lambda _device: 0
wrapper._app_clock_snapshot = lambda _device: {}
if hasattr(wrapper, "torch"):
    wrapper.torch.cuda.is_available = lambda: True
    wrapper.torch.cuda.device_count = lambda: 1
else:
    wrapper.resolve_local_rank = lambda **_: 0
sys.argv = [wrapper_name, *sys.argv[5:]]
raise SystemExit(wrapper.main())
"""

_FIXTURE_CHILD = r"""
import json
import os
from pathlib import Path
import signal
import socket
import sys
import time

state, receipt, address = sys.argv[1:]

def finish(signum, frame):
    time.sleep(0.4)
    Path(receipt).write_text(json.dumps({
        "signum": signum, "clocks_when_child_exited": Path(state).read_text(),
    }))
    raise SystemExit(23)

for signum in (signal.SIGTERM, signal.SIGHUP):
    signal.signal(signum, finish)
with socket.socket(socket.AF_UNIX) as connection:
    connection.connect(address)
    connection.sendall(f"{os.getpid()}\n".encode())
signal.pause()
"""

_FIXTURE_CLOSED_STDERR_CHILD = r"""
import json
import os
from pathlib import Path
import signal
import socket
import sys
import time

state, receipt, ready_address, finished_address = sys.argv[1:]


def finish(signum, frame):
    time.sleep(0.4)
    Path(receipt).write_text(json.dumps({
        "signum": signum,
        "clocks_when_child_exited": Path(state).read_text(),
    }))
    with socket.socket(socket.AF_UNIX) as connection:
        connection.connect(finished_address)
        connection.sendall(f"{os.getpid()}\n".encode())
    raise SystemExit(23)


signal.signal(signal.SIGTERM, finish)
with socket.socket(socket.AF_UNIX) as connection:
    connection.connect(ready_address)
    connection.sendall(f"{os.getpid()}\n".encode())
signal.pause()
"""

_FIXTURE_ORPHAN_CHILD = r"""
import json
import os
from pathlib import Path
import signal
import socket
import sys

state, receipt, address, owner_pid = sys.argv[1:]

def finish(signum, frame):
    Path(receipt).write_text(json.dumps({
        "signum": signum, "clocks_when_child_exited": Path(state).read_text(),
    }))
    raise SystemExit(23)

signal.signal(signal.SIGTERM, finish)
with socket.socket(socket.AF_UNIX) as connection:
    connection.connect(address)
    connection.sendall(f"{os.getpid()}\n".encode())
os.kill(int(owner_pid), signal.SIGUSR1)
signal.pause()
"""

_FIXTURE_SLOW_ORPHAN_CHILD = r"""
import json
import os
from pathlib import Path
import signal
import socket
import sys
import time

state, receipt, address, cleanup_address, owner_pid = sys.argv[1:]

def finish(signum, frame):
    with socket.socket(socket.AF_UNIX) as connection:
        connection.connect(cleanup_address)
        connection.sendall(f"{os.getpid()}\n".encode())
    time.sleep(0.4)
    Path(receipt).write_text(json.dumps({
        "signum": signum, "clocks_when_child_exited": Path(state).read_text(),
    }))
    raise SystemExit(23)

signal.signal(signal.SIGTERM, finish)
with socket.socket(socket.AF_UNIX) as connection:
    connection.connect(address)
    connection.sendall(f"{os.getpid()}\n".encode())
os.kill(int(owner_pid), signal.SIGUSR1)
signal.pause()
"""

_FIXTURE_ENTRYPOINT_PYTHON = r"""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import signal
import socket
import sys
import time

from cluster.scripts import lock_and_run

state = Path(os.environ["AISP_TEST_CLOCK_STATE"])
address = os.environ["AISP_TEST_CLOCK_READY_SOCKET"]
mode = os.environ["AISP_TEST_CLOCK_ACQUISITION_MODE"]


@contextmanager
def lock_clocks(*args, **kwargs):
    state.write_text(json.dumps({"clocks": "locked", "persistence": True}))
    with socket.socket(socket.AF_UNIX) as connection:
        connection.connect(address)
        connection.sendall(f"{os.getpid()}\n".encode())
    try:
        if mode == "interrupt":
            signal.pause()
            raise AssertionError("clock acquisition resumed without a signal")
        yield 1.0, 1.0
    finally:
        restore_started = time.monotonic()
        time.sleep(0.05)
        restore_elapsed = time.monotonic() - restore_started
        state.write_text(json.dumps({
            "clocks": "original",
            "persistence": False,
            "standin_restore_elapsed_seconds": restore_elapsed,
        }))


lock_and_run.lock_gpu_clocks = lock_clocks
lock_and_run._resolve_physical_device_index = lambda _device: 0
lock_and_run._app_clock_snapshot = lambda _device: {}
lock_and_run.torch.cuda.is_available = lambda: True
lock_and_run.torch.cuda.device_count = lambda: 1
sys.argv = [sys.argv[1], *sys.argv[2:]]
raise SystemExit(lock_and_run.main())
"""

_FIXTURE_TWO_DEVICE_RESTORE = r"""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import signal
import socket
import sys

from cluster.scripts import lock_and_run
from core.utils.cooperative_subprocess import defer_process_signals

state = Path(os.environ["AISP_TEST_CLOCK_STATE"])
address = os.environ["AISP_TEST_CLOCK_RESTORE_SOCKET"]


def update_state(device, value, *, restored=False):
    if state.exists():
        payload = json.loads(state.read_text())
    else:
        payload = {
            "devices": {"0": "original", "1": "original"},
            "restore_order": [],
        }
    payload["devices"][str(device)] = value
    if restored:
        payload["restore_order"].append(device)
    state.write_text(json.dumps(payload))


@contextmanager
def lock_clocks(*, device, **kwargs):
    update_state(device, "locked")
    try:
        yield 1.0, 1.0
    finally:
        with defer_process_signals():
            if device == 1:
                with socket.socket(socket.AF_UNIX) as connection:
                    connection.connect(address)
                    connection.sendall(f"{os.getpid()}\n".encode())
                signal.pause()
            update_state(device, "original", restored=True)


lock_and_run.lock_gpu_clocks = lock_clocks
lock_and_run._resolve_physical_device_index = lambda device: device
lock_and_run._app_clock_snapshot = lambda _device: {}
lock_and_run.torch.cuda.is_available = lambda: True
lock_and_run.torch.cuda.device_count = lambda: 2
sys.argv = [sys.argv[1], *sys.argv[2:]]
raise SystemExit(lock_and_run.main())
"""


def _clock_entrypoint_python(tmp_path: Path) -> Path:
    entrypoint = tmp_path / "fixture-python"
    entrypoint.write_text(f"#!{sys.executable}\n{_FIXTURE_ENTRYPOINT_PYTHON}")
    entrypoint.chmod(0o700)
    return entrypoint


def _two_device_restore_python(tmp_path: Path) -> Path:
    entrypoint = tmp_path / "two-device-fixture-python"
    entrypoint.write_text(f"#!{sys.executable}\n{_FIXTURE_TWO_DEVICE_RESTORE}")
    entrypoint.chmod(0o700)
    return entrypoint


def _clock_command_result(log: str) -> dict:
    prefix = "CLOCK_COMMAND_RESULT "
    result_lines = [line[len(prefix):] for line in log.splitlines() if line.startswith(prefix)]
    assert len(result_lines) == 1
    return json.loads(result_lines[0])


def _accept_or_process_exit(
    listener: socket.socket,
    process: subprocess.Popen,
    *,
    log=None,
):
    read_fd, write_fd = os.pipe()

    def observe_exit() -> None:
        process.wait()
        with contextlib.suppress(BrokenPipeError):
            os.write(write_fd, b"exited")
        os.close(write_fd)

    threading.Thread(target=observe_exit, daemon=True).start()
    try:
        with selectors.DefaultSelector() as selector:
            selector.register(listener, selectors.EVENT_READ, "ready")
            selector.register(read_fd, selectors.EVENT_READ, "exit")
            events = selector.select()
        if any(key.data == "ready" for key, _ in events):
            return listener.accept()
        output = ""
        if log is not None:
            log.flush()
            log.seek(0)
            output = log.read()
        raise AssertionError(
            f"fixture process exited with status {process.returncode} before readiness\n{output}"
        )
    finally:
        os.close(read_fd)


def _run_synchronized_wrapper_error(
    tmp_path: Path,
    *,
    wrapper: str,
    error_phase: str,
    invocation: str,
    close_stderr: bool,
    environment_overrides: dict[str, str | None] | None = None,
) -> tuple[int, str, dict]:
    metadata = tmp_path / f"{wrapper}-{error_phase}-{invocation}.json"
    wrapper_options = (
        ["--lock-meta-out", str(metadata)] if wrapper == "lock_and_run" else []
    )
    with (
        tempfile.TemporaryDirectory(prefix="aisp-clock-error-", dir="/tmp") as scratch,
        socket.socket(socket.AF_UNIX) as error_ready,
        (tmp_path / f"{wrapper}-{error_phase}-{invocation}.log").open(
            "w+", encoding="utf-8"
        ) as log,
    ):
        address = str(Path(scratch) / "ready")
        error_ready.bind(address)
        error_ready.listen(1)
        environment = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": "",
            "OMPI_COMM_WORLD_LOCAL_RANK": "0",
            "OMPI_COMM_WORLD_RANK": "0",
            "OMPI_COMM_WORLD_SIZE": "1",
            "PYTHONPATH": str(Path(__file__).resolve().parents[1]),
            "RAMP_GPU_CLOCKS": "0",
        }
        for key, value in (environment_overrides or {}).items():
            if value is None:
                environment.pop(key, None)
            else:
                environment[key] = value
        process = subprocess.Popen(
            [
                sys.executable,
                "-c",
                _FIXTURE_SYNCHRONIZED_WRAPPER_ERROR_OWNER,
                f"cluster.scripts.{wrapper}",
                error_phase,
                address,
                invocation,
                *wrapper_options,
                "--",
                sys.executable,
                "-c",
                "raise SystemExit(0)",
            ],
            stdout=log,
            stderr=subprocess.PIPE if close_stderr else log,
            start_new_session=True,
            preexec_fn=reset_child_signals_preexec(),
            env=environment,
        )
        try:
            connection, _ = _accept_or_process_exit(error_ready, process, log=log)
            with connection, connection.makefile("r") as ready:
                assert ready.readline() == "ready\n"
                if close_stderr:
                    assert process.stderr is not None
                    process.stderr.close()
                connection.sendall(b"g")
            returncode = process.wait()
            log.seek(0)
            output = log.read()
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()

    receipt = (
        json.loads(metadata.read_text())
        if wrapper == "lock_and_run"
        else _clock_command_result(output)
    )
    return returncode, output, receipt


def _clock_entrypoint_command(
    tmp_path: Path,
    ready_address: str,
    *,
    mode: str,
) -> tuple[list[str], dict[str, str], Path, Path, Path]:
    script = Path(__file__).resolve().parents[1] / "cluster" / "scripts" / "run_with_gpu_clocks.sh"
    entrypoint = _clock_entrypoint_python(tmp_path)
    state = tmp_path / "clock-state.json"
    metadata = tmp_path / "clock-lock.json"
    child_marker = tmp_path / "child-started"
    command = [
        str(script),
        "--lock-meta-out",
        str(metadata),
        "--",
        sys.executable,
        "-c",
        "from pathlib import Path; import sys; Path(sys.argv[1]).write_text('started'); raise SystemExit(37)",
        str(child_marker),
    ]
    environment = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "VENV_PY": str(entrypoint),
        "PYTHONPATH": str(Path(__file__).resolve().parents[1]),
        "AISP_TEST_CLOCK_STATE": str(state),
        "AISP_TEST_CLOCK_READY_SOCKET": ready_address,
        "AISP_TEST_CLOCK_ACQUISITION_MODE": mode,
    }
    return command, environment, state, metadata, child_marker


@pytest.mark.skipif(os.name != "posix", reason="requires UNIX sockets and process-group signals")
@pytest.mark.parametrize("wrapper", ["lock_and_run", "nccl_lock_wrapper"])
@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT])
def test_clock_wrapper_reaps_the_command_before_restoring(
    tmp_path: Path, wrapper: str, signum: signal.Signals,
) -> None:
    state = tmp_path / "clocks"
    child_receipt = tmp_path / "child.json"
    metadata = tmp_path / "lock.json"
    wrapper_options = (
        ["--lock-meta-out", str(metadata)] if wrapper == "lock_and_run" else []
    )
    child_pid = None

    with (
        tempfile.TemporaryDirectory(prefix="aisp-clock-", dir="/tmp") as scratch,
        socket.socket(socket.AF_UNIX) as signal_ready,
        (tmp_path / "wrapper.log").open("w+", encoding="utf-8") as log,
    ):
        address = str(Path(scratch) / "ready")
        signal_ready.bind(address)
        signal_ready.listen(1)
        workload = [
            sys.executable,
            "-c",
            _FIXTURE_CHILD,
            str(state),
            str(child_receipt),
            address,
        ]
        process = subprocess.Popen(
            [
                sys.executable, "-c", _FIXTURE_OWNER, f"cluster.scripts.{wrapper}",
                *wrapper_options, "--",
                "bash", "-c", '"$@"; exit $?', "bash", *workload,
            ],
            stdout=log, stderr=log, start_new_session=True,
            preexec_fn=reset_child_signals_preexec(),
            env={
                **os.environ,
                "CUDA_VISIBLE_DEVICES": "",
                "RAMP_GPU_CLOCKS": "0",
                "AISP_TEST_CLOCK_CUSTODY_DIRECTORY": str(tmp_path),
            },
        )
        try:
            connection, _ = _accept_or_process_exit(signal_ready, process, log=log)
            with connection, connection.makefile("r") as ready:
                child_pid = int(ready.readline())
            if wrapper == "lock_and_run":
                os.killpg(process.pid, signum)
            else:
                process.send_signal(signum)
            assert process.wait() == 128 + signum
            assert state.read_text() == "restored"
            assert child_receipt.exists(), "The wrapper restored clocks before the command's cleanup"
            assert json.loads(child_receipt.read_text()) == {
                "signum": signal.SIGTERM if signum == signal.SIGQUIT else signum,
                "clocks_when_child_exited": "locked",
            }
            with pytest.raises(ProcessLookupError):
                os.kill(child_pid, 0)
            if wrapper == "lock_and_run":
                lock = json.loads(metadata.read_text())
                assert lock["returncode"] == 128 + signum
                survivors = lock["process_group_cleanup"]["survivors_after_direct_child"]
                assert [row["pid"] for row in survivors] == [child_pid]
                assert all(row["name"] for row in survivors)
                assert lock["process_group_cleanup"]["status"] == (
                    "drained_after_forwarded_signal"
                )
                assert lock["clock_restore_elapsed_seconds"] >= 0
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            if child_pid is not None:
                with contextlib.suppress(ProcessLookupError):
                    os.kill(child_pid, signal.SIGKILL)


@pytest.mark.skipif(os.name != "posix", reason="requires UNIX sockets and process groups")
@pytest.mark.parametrize(
    ("wrapper", "diagnostic_mode", "configured_handler"),
    [
        ("lock_and_run", "none", False),
        ("lock_and_run", "logging", False),
        ("lock_and_run", "logging", True),
        ("nccl_lock_wrapper", "none", False),
        ("nccl_lock_wrapper", "warning", False),
    ],
)
def test_closed_stderr_cannot_interrupt_live_descendant_drain(
    tmp_path: Path,
    wrapper: str,
    diagnostic_mode: str,
    configured_handler: bool,
) -> None:
    state = tmp_path / "clocks"
    child_receipt = tmp_path / "child.json"
    metadata = tmp_path / "lock.json"
    wrapper_options = ["--lock-meta-out", str(metadata)] if wrapper == "lock_and_run" else []
    child_pid = None

    with (
        tempfile.TemporaryDirectory(prefix="aisp-clock-closed-stderr-", dir="/tmp") as scratch,
        socket.socket(socket.AF_UNIX) as child_ready,
        socket.socket(socket.AF_UNIX) as child_finished,
        (tmp_path / "wrapper.log").open("w+", encoding="utf-8") as log,
    ):
        ready_address = str(Path(scratch) / "ready")
        finished_address = str(Path(scratch) / "finished")
        child_ready.bind(ready_address)
        child_ready.listen(1)
        child_finished.bind(finished_address)
        child_finished.listen(1)
        process = subprocess.Popen(
            [
                sys.executable,
                "-c",
                _FIXTURE_OWNER,
                f"cluster.scripts.{wrapper}",
                *wrapper_options,
                "--",
                "bash",
                "-c",
                '"$@"; exit $?',
                "bash",
                sys.executable,
                "-c",
                _FIXTURE_CLOSED_STDERR_CHILD,
                str(state),
                str(child_receipt),
                ready_address,
                finished_address,
            ],
            stdout=log,
            stderr=subprocess.PIPE,
            start_new_session=True,
            preexec_fn=reset_child_signals_preexec(),
            env={
                **os.environ,
                "AISP_TEST_CLOCK_CUSTODY_DIRECTORY": str(tmp_path),
                "AISP_TEST_CLOCK_RESTORE_DIAGNOSTIC": diagnostic_mode,
                "AISP_TEST_CONFIGURE_LOGGING": "1" if configured_handler else "0",
                "CUDA_VISIBLE_DEVICES": "",
                "PYTHONPATH": str(Path(__file__).resolve().parents[1]),
                "RAMP_GPU_CLOCKS": "0",
            },
        )
        try:
            connection, _ = _accept_or_process_exit(child_ready, process, log=log)
            with connection, connection.makefile("r") as ready:
                child_pid = int(ready.readline())

            assert process.stderr is not None
            process.stderr.close()
            if wrapper == "lock_and_run":
                os.killpg(process.pid, signal.SIGTERM)
            else:
                process.send_signal(signal.SIGTERM)

            connection, _ = _accept_or_process_exit(child_finished, process, log=log)
            with connection, connection.makefile("r") as finished:
                assert int(finished.readline()) == child_pid

            assert process.wait() == 128 + signal.SIGTERM
            assert state.read_text() == "restored"
            assert json.loads(child_receipt.read_text()) == {
                "signum": signal.SIGTERM,
                "clocks_when_child_exited": "locked",
            }
            with pytest.raises(ProcessLookupError):
                os.kill(child_pid, 0)

            if wrapper == "lock_and_run":
                receipt = json.loads(metadata.read_text())
            else:
                log.seek(0)
                receipt = _clock_command_result(log.read())
            assert receipt["outcome"] == "command_interrupted"
            assert receipt["returncode"] == 128 + signal.SIGTERM
            assert receipt["cancellation"]["received_signal"] == signal.SIGTERM.name
            cleanup = receipt["process_group_cleanup"]
            assert cleanup["status"] == "drained_after_forwarded_signal"
            assert [row["pid"] for row in cleanup["survivors_after_direct_child"]] == [
                child_pid
            ]
            assert receipt["clock_restore_elapsed_seconds"] >= 0
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            if child_pid is not None:
                with contextlib.suppress(ProcessLookupError):
                    os.kill(child_pid, signal.SIGKILL)


@pytest.mark.parametrize(
    ("wrapper", "diagnostic_mode", "configured_handler", "expected_diagnostic"),
    [
        ("lock_and_run", "logging", False, "GPU clock cleanup probe warning"),
        ("lock_and_run", "logging", True, "GPU clock cleanup probe warning"),
        ("nccl_lock_wrapper", "warning", False, "NVML shutdown probe warning"),
    ],
)
def test_clock_wrapper_keeps_healthy_restore_diagnostic(
    tmp_path: Path,
    wrapper: str,
    diagnostic_mode: str,
    configured_handler: bool,
    expected_diagnostic: str,
) -> None:
    state = tmp_path / "clocks"
    metadata = tmp_path / "lock.json"
    wrapper_options = (
        ["--lock-meta-out", str(metadata)] if wrapper == "lock_and_run" else []
    )
    with (tmp_path / "wrapper.log").open("w+", encoding="utf-8") as log:
        process = subprocess.run(
            [
                sys.executable,
                "-c",
                _FIXTURE_OWNER,
                f"cluster.scripts.{wrapper}",
                *wrapper_options,
                "--",
                sys.executable,
                "-c",
                "raise SystemExit(0)",
            ],
            stdout=log,
            stderr=log,
            env={
                **os.environ,
                "AISP_TEST_CLOCK_CUSTODY_DIRECTORY": str(tmp_path),
                "AISP_TEST_CLOCK_RESTORE_DIAGNOSTIC": diagnostic_mode,
                "AISP_TEST_CONFIGURE_LOGGING": "1" if configured_handler else "0",
                "CUDA_VISIBLE_DEVICES": "",
                "PYTHONPATH": str(Path(__file__).resolve().parents[1]),
                "RAMP_GPU_CLOCKS": "0",
            },
        )
        assert process.returncode == 0
        log.seek(0)
        output = log.read()

    assert output.count(expected_diagnostic) == 1
    assert state.read_text() == "restored"
    if wrapper == "lock_and_run":
        receipt = json.loads(metadata.read_text())
    else:
        receipt = _clock_command_result(output)
    assert receipt["outcome"] == "command_completed"
    assert receipt["returncode"] == 0


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX signal status")
@pytest.mark.parametrize("wrapper", ["lock_and_run", "nccl_lock_wrapper"])
def test_clock_wrapper_normalizes_a_direct_child_signal_status(
    tmp_path: Path,
    wrapper: str,
) -> None:
    state = tmp_path / "clocks"
    metadata = tmp_path / "lock.json"
    wrapper_options = (
        ["--lock-meta-out", str(metadata)] if wrapper == "lock_and_run" else []
    )
    with (tmp_path / "wrapper.log").open("w+", encoding="utf-8") as log:
        process = subprocess.run(
            [
                sys.executable,
                "-c",
                _FIXTURE_OWNER,
                f"cluster.scripts.{wrapper}",
                *wrapper_options,
                "--",
                sys.executable,
                "-c",
                "import os, signal; os.kill(os.getpid(), signal.SIGKILL)",
            ],
            stdout=log,
            stderr=log,
            start_new_session=True,
            preexec_fn=reset_child_signals_preexec(),
            env={
                **os.environ,
                "AISP_TEST_CLOCK_CUSTODY_DIRECTORY": str(tmp_path),
                "CUDA_VISIBLE_DEVICES": "",
                "PYTHONPATH": str(Path(__file__).resolve().parents[1]),
                "RAMP_GPU_CLOCKS": "0",
            },
        )
        log.seek(0)
        output = log.read()

    receipt = (
        json.loads(metadata.read_text())
        if wrapper == "lock_and_run"
        else _clock_command_result(output)
    )
    expected_returncode = 128 + signal.SIGKILL

    assert state.read_text() == "restored"
    assert receipt["outcome"] == "command_completed"
    assert receipt["process_returncode"] == -signal.SIGKILL
    assert (process.returncode, receipt["returncode"]) == (
        expected_returncode,
        expected_returncode,
    )


@pytest.mark.skipif(os.name != "posix", reason="requires UNIX sockets and process groups")
@pytest.mark.parametrize("wrapper", ["lock_and_run", "nccl_lock_wrapper"])
@pytest.mark.parametrize(
    ("leader_action", "expected_process_returncode", "expected_returncode"),
    [
        pytest.param("exit 0", 0, 1, id="normal-leader"),
        pytest.param(
            "kill -KILL $$",
            -signal.SIGKILL,
            128 + signal.SIGKILL,
            id="signaled-leader",
        ),
    ],
)
def test_direct_child_exit_reports_and_drains_its_live_workload(
    tmp_path: Path,
    wrapper: str,
    leader_action: str,
    expected_process_returncode: int,
    expected_returncode: int,
) -> None:
    state = tmp_path / "clocks"
    child_receipt = tmp_path / "child.json"
    metadata = tmp_path / "lock.json"
    wrapper_options = (
        ["--lock-meta-out", str(metadata)] if wrapper == "lock_and_run" else []
    )
    child_pid = None
    with (
        tempfile.TemporaryDirectory(prefix="aisp-clock-", dir="/tmp") as scratch,
        socket.socket(socket.AF_UNIX) as signal_ready,
        (tmp_path / "wrapper.log").open("w+", encoding="utf-8") as log,
    ):
        address = str(Path(scratch) / "ready")
        signal_ready.bind(address)
        signal_ready.listen(1)
        workload = [
            sys.executable,
            "-c",
            _FIXTURE_ORPHAN_CHILD,
            str(state),
            str(child_receipt),
            address,
        ]
        process = subprocess.Popen(
            [
                sys.executable,
                "-c",
                _FIXTURE_OWNER,
                f"cluster.scripts.{wrapper}",
                *wrapper_options,
                "--",
                "bash",
                "-c",
                f"trap '{leader_action}' USR1; \"$@\" \"$$\" & wait",
                "bash",
                *workload,
            ],
            stdout=log,
            stderr=log,
            start_new_session=True,
            preexec_fn=reset_child_signals_preexec(),
            env={
                **os.environ,
                "AISP_TEST_CLOCK_CUSTODY_DIRECTORY": str(tmp_path),
                "CUDA_VISIBLE_DEVICES": "",
                "PYTHONPATH": str(Path(__file__).resolve().parents[1]),
                "RAMP_GPU_CLOCKS": "0",
            },
        )
        try:
            connection, _ = _accept_or_process_exit(signal_ready, process, log=log)
            with connection, connection.makefile("r") as ready:
                child_pid = int(ready.readline())

            assert process.wait() == expected_returncode
            assert state.read_text() == "restored"
            assert json.loads(child_receipt.read_text()) == {
                "signum": signal.SIGTERM,
                "clocks_when_child_exited": "locked",
            }
            with pytest.raises(ProcessLookupError):
                os.kill(child_pid, 0)
            if wrapper == "lock_and_run":
                receipt = json.loads(metadata.read_text())
            else:
                log.seek(0)
                receipt = _clock_command_result(log.read())
            assert receipt["outcome"] == "process_group_custody_error"
            assert receipt["process_returncode"] == expected_process_returncode
            assert receipt["returncode"] == expected_returncode
            cleanup = receipt["process_group_cleanup"]
            assert cleanup["status"] == "custody_error_drained"
            assert cleanup["signal_sent_after_direct_child"] == signal.SIGTERM.name
            assert [row["pid"] for row in cleanup["survivors_after_direct_child"]] == [
                child_pid
            ]
            assert all(row["name"] for row in cleanup["survivors_after_direct_child"])
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            if child_pid is not None:
                with contextlib.suppress(ProcessLookupError):
                    os.kill(child_pid, signal.SIGKILL)


@pytest.mark.skipif(os.name != "posix", reason="requires UNIX sockets and process groups")
def test_clock_signal_owner_preserves_an_inherited_ignored_signal() -> None:
    from cluster.scripts.process_group_custody import ClockSignalOwner

    previous = signal.signal(signal.SIGQUIT, signal.SIG_IGN)
    try:
        with ClockSignalOwner(lambda _signum: None):
            assert signal.getsignal(signal.SIGQUIT) == signal.SIG_IGN
        assert signal.getsignal(signal.SIGQUIT) == signal.SIG_IGN
    finally:
        signal.signal(signal.SIGQUIT, previous)


@pytest.mark.skipif(os.name != "posix", reason="requires UNIX sockets and process groups")
@pytest.mark.parametrize("wrapper", ["lock_and_run", "nccl_lock_wrapper"])
@pytest.mark.parametrize("signum", _PERSISTENT_SIGNAL_CASES)
def test_wrapper_records_signal_before_command_owner_starts(
    tmp_path: Path,
    wrapper: str,
    signum: signal.Signals,
) -> None:
    state = tmp_path / "clocks"
    child_marker = tmp_path / "command-owner-started"
    metadata = tmp_path / "lock.json"
    with (
        tempfile.TemporaryDirectory(prefix="aisp-clock-before-command-", dir="/tmp") as scratch,
        socket.socket(socket.AF_UNIX) as signal_ready,
        (tmp_path / "wrapper.log").open("w+", encoding="utf-8") as log,
    ):
        address = str(Path(scratch) / "ready")
        signal_ready.bind(address)
        signal_ready.listen(1)
        wrapper_options = ["--lock-meta-out", str(metadata)] if wrapper == "lock_and_run" else []
        process = subprocess.Popen(
            [
                sys.executable,
                "-c",
                _FIXTURE_BEFORE_COMMAND_OWNER,
                f"cluster.scripts.{wrapper}",
                str(state),
                str(child_marker),
                address,
                *wrapper_options,
                "--",
                sys.executable,
                "-c",
                "raise AssertionError('command must not start')",
            ],
            stdout=log,
            stderr=log,
            start_new_session=True,
            preexec_fn=reset_child_signals_preexec(),
            env={
                **os.environ,
                "CUDA_VISIBLE_DEVICES": "",
                "RAMP_GPU_CLOCKS": "0",
            },
        )
        try:
            connection, _ = _accept_or_process_exit(signal_ready, process, log=log)
            with connection, connection.makefile("r") as ready:
                assert int(ready.readline()) == process.pid

            process.send_signal(signum)

            assert process.wait() == 128 + signum
            assert state.read_text() == "restored"
            assert not child_marker.exists()
            if wrapper == "lock_and_run":
                receipt = json.loads(metadata.read_text())
            else:
                log.seek(0)
                receipt = _clock_command_result(log.read())
            assert receipt["outcome"] == "interrupted_before_command"
            assert receipt["process_returncode"] is None
            assert receipt["returncode"] == 128 + signum
            assert receipt["cancellation"]["received_signal"] == signum.name
            assert receipt["cancellation"]["status"] == "not_started"
            if wrapper == "nccl_lock_wrapper":
                assert receipt["process_group_cleanup"]["status"] == "not_recorded"
            assert receipt["clock_restore_elapsed_seconds"] >= 0
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()


@pytest.mark.skipif(os.name != "posix", reason="requires UNIX sockets and process groups")
@pytest.mark.parametrize("wrapper", ["lock_and_run", "nccl_lock_wrapper"])
@pytest.mark.parametrize("signum", _PERSISTENT_SIGNAL_CASES)
def test_wrapper_finishes_group_drain_after_a_second_signal(
    tmp_path: Path,
    wrapper: str,
    signum: signal.Signals,
) -> None:
    state = tmp_path / "clocks"
    child_receipt = tmp_path / "child.json"
    metadata = tmp_path / "lock.json"
    child_pid = None
    with (
        tempfile.TemporaryDirectory(prefix="aisp-clock-", dir="/tmp") as scratch,
        socket.socket(socket.AF_UNIX) as signal_ready,
        socket.socket(socket.AF_UNIX) as cleanup_ready,
        (tmp_path / "wrapper.log").open("w+", encoding="utf-8") as log,
    ):
        address = str(Path(scratch) / "ready")
        cleanup_address = str(Path(scratch) / "cleanup-ready")
        signal_ready.bind(address)
        signal_ready.listen(1)
        cleanup_ready.bind(cleanup_address)
        cleanup_ready.listen(1)
        wrapper_options = ["--lock-meta-out", str(metadata)] if wrapper == "lock_and_run" else []
        workload = [
            sys.executable,
            "-c",
            _FIXTURE_SLOW_ORPHAN_CHILD,
            str(state),
            str(child_receipt),
            address,
            cleanup_address,
        ]
        process = subprocess.Popen(
            [
                sys.executable,
                "-c",
                _FIXTURE_OWNER,
                f"cluster.scripts.{wrapper}",
                *wrapper_options,
                "--",
                "bash",
                "-c",
                "trap 'exit 0' USR1; \"$@\" \"$$\" & wait",
                "bash",
                *workload,
            ],
            stdout=log,
            stderr=log,
            start_new_session=True,
            preexec_fn=reset_child_signals_preexec(),
            env={
                **os.environ,
                "CUDA_VISIBLE_DEVICES": "",
                "RAMP_GPU_CLOCKS": "0",
                "AISP_TEST_CLOCK_CUSTODY_DIRECTORY": str(tmp_path),
            },
        )
        try:
            connection, _ = _accept_or_process_exit(signal_ready, process, log=log)
            with connection, connection.makefile("r") as ready:
                child_pid = int(ready.readline())
            connection, _ = _accept_or_process_exit(cleanup_ready, process, log=log)
            with connection, connection.makefile("r") as ready:
                assert int(ready.readline()) == child_pid

            process.send_signal(signum)

            assert process.wait() == 128 + signum
            assert state.read_text() == "restored"
            assert json.loads(child_receipt.read_text()) == {
                "signum": signal.SIGTERM,
                "clocks_when_child_exited": "locked",
            }
            with pytest.raises(ProcessLookupError):
                os.kill(child_pid, 0)
            if wrapper == "lock_and_run":
                receipt = json.loads(metadata.read_text())
            else:
                log.seek(0)
                receipt = _clock_command_result(log.read())
            assert receipt["outcome"] == "interrupted_after_command"
            assert receipt["process_returncode"] == 0
            assert receipt["returncode"] == 128 + signum
            assert receipt["cancellation"]["received_signal"] == signum.name
            assert receipt["process_group_cleanup"]["status"] == "custody_error_drained"
            assert receipt["clock_restore_elapsed_seconds"] >= 0
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            if child_pid is not None:
                with contextlib.suppress(ProcessLookupError):
                    os.kill(child_pid, signal.SIGKILL)


@pytest.mark.skipif(os.name != "posix", reason="requires UNIX sockets and process signals")
@pytest.mark.parametrize("signum", _PERSISTENT_SIGNAL_CASES)
def test_wrapper_restores_both_devices_after_signal_during_first_restore(
    tmp_path: Path,
    signum: signal.Signals,
) -> None:
    script = Path(__file__).resolve().parents[1] / "cluster" / "scripts" / "run_with_gpu_clocks.sh"
    entrypoint = _two_device_restore_python(tmp_path)
    metadata = tmp_path / "clock-lock.json"
    state = tmp_path / "clock-state.json"
    with (
        tempfile.TemporaryDirectory(prefix="aisp-clock-restore-", dir="/tmp") as scratch,
        socket.socket(socket.AF_UNIX) as restore_ready,
        (tmp_path / "wrapper.log").open("w+", encoding="utf-8") as log,
    ):
        address = str(Path(scratch) / "restore-ready")
        restore_ready.bind(address)
        restore_ready.listen(1)
        process = subprocess.Popen(
            [
                str(script),
                "--devices",
                "0,1",
                "--lock-meta-out",
                str(metadata),
                "--",
                sys.executable,
                "-c",
                "raise SystemExit(0)",
            ],
            stdout=log,
            stderr=log,
            start_new_session=True,
            preexec_fn=reset_child_signals_preexec(),
            env={
                **os.environ,
                "CUDA_VISIBLE_DEVICES": "",
                "VENV_PY": str(entrypoint),
                "PYTHONPATH": str(Path(__file__).resolve().parents[1]),
                "AISP_TEST_CLOCK_STATE": str(state),
                "AISP_TEST_CLOCK_RESTORE_SOCKET": address,
            },
        )
        try:
            connection, _ = _accept_or_process_exit(restore_ready, process, log=log)
            with connection, connection.makefile("r") as ready:
                assert int(ready.readline()) == process.pid

            process.send_signal(signum)

            assert process.wait() == 128 + signum
            restored = json.loads(state.read_text())
            assert restored["devices"] == {"0": "original", "1": "original"}
            assert restored["restore_order"] == [1, 0]
            receipt = json.loads(metadata.read_text())
            assert receipt["outcome"] == "interrupted_after_command"
            assert receipt["process_returncode"] == 0
            assert receipt["returncode"] == 128 + signum
            assert receipt["cancellation"]["received_signal"] == signum.name
            assert receipt["clock_restore_elapsed_seconds"] >= 0
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()


@pytest.mark.skipif(os.name != "posix", reason="requires UNIX sockets and process-group signals")
@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGHUP])
def test_shell_entrypoint_records_acquisition_interruption(
    tmp_path: Path,
    signum: signal.Signals,
) -> None:
    with (
        tempfile.TemporaryDirectory(prefix="aisp-clock-entrypoint-", dir="/tmp") as scratch,
        socket.socket(socket.AF_UNIX) as signal_ready,
        (tmp_path / "wrapper.log").open("w+", encoding="utf-8") as log,
    ):
        address = str(Path(scratch) / "ready")
        signal_ready.bind(address)
        signal_ready.listen(1)
        command, environment, state, metadata, child_marker = _clock_entrypoint_command(
            tmp_path,
            address,
            mode="interrupt",
        )
        process = subprocess.Popen(
            command,
            stdout=log,
            stderr=log,
            start_new_session=True,
            preexec_fn=reset_child_signals_preexec(),
            env=environment,
        )
        try:
            connection, _ = _accept_or_process_exit(signal_ready, process, log=log)
            with connection, connection.makefile("r") as ready:
                wrapper_pid = int(ready.readline())

            os.killpg(process.pid, signum)

            returncode = process.wait()
            assert wrapper_pid == process.pid, "The shell did not exec the Python clock owner"
            assert returncode == 128 + signum
            restored = json.loads(state.read_text())
            assert restored["clocks"] == "original"
            assert restored["persistence"] is False
            assert not child_marker.exists()
            receipt = json.loads(metadata.read_text())
            assert receipt["outcome"] == "interrupted_before_command"
            assert receipt["process_returncode"] is None
            assert receipt["returncode"] == 128 + signum
            assert receipt["cancellation"]["received_signal"] == signum.name
            assert receipt["cancellation"]["status"] == "not_started"
            assert receipt["clock_restore_elapsed_seconds"] >= restored[
                "standin_restore_elapsed_seconds"
            ]
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()


@pytest.mark.skipif(os.name != "posix", reason="requires UNIX sockets and process groups")
def test_shell_entrypoint_preserves_child_exit_and_restore_receipt(tmp_path: Path) -> None:
    with (
        tempfile.TemporaryDirectory(prefix="aisp-clock-entrypoint-", dir="/tmp") as scratch,
        socket.socket(socket.AF_UNIX) as signal_ready,
        (tmp_path / "wrapper.log").open("w+", encoding="utf-8") as log,
    ):
        address = str(Path(scratch) / "ready")
        signal_ready.bind(address)
        signal_ready.listen(1)
        command, environment, state, metadata, child_marker = _clock_entrypoint_command(
            tmp_path,
            address,
            mode="run",
        )
        process = subprocess.Popen(
            command,
            stdout=log,
            stderr=log,
            start_new_session=True,
            preexec_fn=reset_child_signals_preexec(),
            env=environment,
        )
        try:
            connection, _ = _accept_or_process_exit(signal_ready, process, log=log)
            with connection, connection.makefile("r") as ready:
                wrapper_pid = int(ready.readline())

            returncode = process.wait()
            assert wrapper_pid == process.pid, "The shell did not exec the Python clock owner"
            assert returncode == 37
            restored = json.loads(state.read_text())
            receipt = json.loads(metadata.read_text())
            assert child_marker.read_text() == "started"
            assert restored["clocks"] == "original"
            assert restored["persistence"] is False
            assert receipt["outcome"] == "command_completed"
            assert receipt["process_returncode"] == 37
            assert receipt["returncode"] == 37
            assert receipt["clock_restore_elapsed_seconds"] >= restored[
                "standin_restore_elapsed_seconds"
            ]
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()


@pytest.mark.parametrize("wrapper", ["lock_and_run", "nccl_lock_wrapper"])
@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGHUP])
def test_wrapper_interrupt_receipt_keeps_restore_exception_note(
    tmp_path: Path,
    wrapper: str,
    signum: signal.Signals,
) -> None:
    state = tmp_path / "clocks"
    metadata = tmp_path / "lock.json"
    wrapper_options = ["--lock-meta-out", str(metadata)] if wrapper == "lock_and_run" else []
    with (
        tempfile.TemporaryDirectory(prefix="aisp-clock-note-", dir="/tmp") as scratch,
        socket.socket(socket.AF_UNIX) as signal_ready,
        (tmp_path / "wrapper.log").open("w+", encoding="utf-8") as log,
    ):
        address = str(Path(scratch) / "ready")
        signal_ready.bind(address)
        signal_ready.listen(1)
        process = subprocess.Popen(
            [
                sys.executable,
                "-c",
                _FIXTURE_ACQUISITION_RESTORE_NOTE_OWNER,
                f"cluster.scripts.{wrapper}",
                str(state),
                address,
                *wrapper_options,
                "--",
                sys.executable,
                "-c",
                "raise AssertionError('command must not start')",
            ],
            stdout=log,
            stderr=log,
            start_new_session=True,
            preexec_fn=reset_child_signals_preexec(),
            env={
                **os.environ,
                "AISP_TEST_RESTORE_NOTE": _RESTORE_FAILURE_NOTE,
                "CUDA_VISIBLE_DEVICES": "",
                "PYTHONPATH": str(Path(__file__).resolve().parents[1]),
                "RAMP_GPU_CLOCKS": "0",
            },
        )
        try:
            connection, _ = _accept_or_process_exit(signal_ready, process, log=log)
            with connection, connection.makefile("r") as ready:
                assert int(ready.readline()) == process.pid

            process.send_signal(signum)

            assert process.wait() == 128 + signum
            assert state.read_text() == "restored"
            if wrapper == "lock_and_run":
                receipt = json.loads(metadata.read_text())
            else:
                log.seek(0)
                receipt = _clock_command_result(log.read())
            assert receipt["outcome"] == "interrupted_before_command"
            assert receipt["returncode"] == 128 + signum
            assert receipt["process_returncode"] is None
            assert receipt["cleanup_diagnostics"] == [_RESTORE_FAILURE_NOTE]
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()


@pytest.mark.parametrize("wrapper", ["lock_and_run", "nccl_lock_wrapper"])
def test_wrapper_lock_exception_emits_terminal_receipt(
    tmp_path: Path,
    wrapper: str,
) -> None:
    child_marker = tmp_path / "child-started"
    metadata = tmp_path / "lock.json"
    wrapper_options = ["--lock-meta-out", str(metadata)] if wrapper == "lock_and_run" else []
    with (tmp_path / "wrapper.log").open("w+", encoding="utf-8") as log:
        process = subprocess.Popen(
            [
                sys.executable,
                "-c",
                _FIXTURE_LOCK_EXCEPTION_OWNER,
                f"cluster.scripts.{wrapper}",
                str(child_marker),
                *wrapper_options,
                "--",
                sys.executable,
                "-c",
                "from pathlib import Path; Path(__import__('sys').argv[1]).touch()",
                str(child_marker),
            ],
            stdout=log,
            stderr=log,
            start_new_session=True,
            preexec_fn=reset_child_signals_preexec(),
            env={
                **os.environ,
                "AISP_TEST_RESTORE_NOTE": _RESTORE_FAILURE_NOTE,
                "CUDA_VISIBLE_DEVICES": "",
                "PYTHONPATH": str(Path(__file__).resolve().parents[1]),
                "RAMP_GPU_CLOCKS": "0",
            },
        )
        assert process.wait() == 1
        assert not child_marker.exists()
        if wrapper == "lock_and_run":
            receipt = json.loads(metadata.read_text())
        else:
            log.seek(0)
            receipt = _clock_command_result(log.read())

    assert receipt["outcome"] == "error"
    assert receipt["error"] == "clock acquisition failed"
    assert receipt["cleanup_diagnostics"] == [_RESTORE_FAILURE_NOTE]
    assert receipt["process_returncode"] is None
    assert receipt["returncode"] == 1
    if wrapper == "nccl_lock_wrapper":
        assert receipt["process_group_cleanup"]["status"] == "not_started"


@pytest.mark.parametrize("wrapper", ["lock_and_run", "nccl_lock_wrapper"])
def test_wrapper_restore_error_keeps_error_outcome_after_recorded_signal(
    tmp_path: Path,
    wrapper: str,
) -> None:
    metadata = tmp_path / "lock.json"
    wrapper_options = (
        ["--lock-meta-out", str(metadata)] if wrapper == "lock_and_run" else []
    )
    with (tmp_path / "wrapper.log").open("w+", encoding="utf-8") as log:
        process = subprocess.Popen(
            [
                sys.executable,
                "-c",
                _FIXTURE_RECORDED_SIGNAL_RESTORE_ERROR_OWNER,
                f"cluster.scripts.{wrapper}",
                *wrapper_options,
                "--",
                sys.executable,
                "-c",
                "raise AssertionError('fixture replaces this command')",
            ],
            env={
                **os.environ,
                "AISP_TEST_RESTORE_NOTE": _RESTORE_FAILURE_NOTE,
                "CUDA_VISIBLE_DEVICES": "",
                "PYTHONPATH": str(Path(__file__).resolve().parents[1]),
                "RAMP_GPU_CLOCKS": "0",
            },
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            preexec_fn=reset_child_signals_preexec(),
        )
        assert process.wait() == 1
        if wrapper == "lock_and_run":
            receipt = json.loads(metadata.read_text())
        else:
            log.seek(0)
            receipt = _clock_command_result(log.read())

    assert receipt["outcome"] == "error"
    assert receipt["error"] == "clock restore failed"
    assert receipt["cleanup_diagnostics"] == [_RESTORE_FAILURE_NOTE]
    assert receipt["process_returncode"] == 0
    assert receipt["returncode"] == 1
    assert receipt["cancellation"]["received_signal"] == signal.SIGTERM.name


@pytest.mark.skipif(os.name != "posix", reason="requires UNIX sockets")
def test_wrapper_handshake_reports_an_exit_before_readiness(tmp_path: Path) -> None:
    with pytest.raises(
        AssertionError,
        match="fixture process exited with status 1 before readiness",
    ) as raised:
        _run_synchronized_wrapper_error(
            tmp_path,
            wrapper="nccl_lock_wrapper",
            error_phase="pre_lock",
            invocation="executable",
            close_stderr=False,
            environment_overrides={
                "OMPI_COMM_WORLD_LOCAL_RANK": None,
                "OMPI_COMM_WORLD_RANK": None,
                "OMPI_COMM_WORLD_SIZE": "2",
            },
        )

    assert (
        "OMPI_COMM_WORLD_LOCAL_RANK must be set when OMPI_COMM_WORLD_SIZE > 1"
        in str(raised.value)
    )


@pytest.mark.skipif(os.name != "posix", reason="requires UNIX sockets")
@pytest.mark.parametrize("wrapper", ["lock_and_run", "nccl_lock_wrapper"])
@pytest.mark.parametrize(
    ("error_phase", "expected_error", "expected_process_returncode"),
    [
        ("pre_lock", "clock acquisition failed", None),
        ("restore", "clock restore failed", 0),
    ],
)
def test_closed_stderr_cannot_replace_uncaught_wrapper_error_status(
    tmp_path: Path,
    wrapper: str,
    error_phase: str,
    expected_error: str,
    expected_process_returncode: int | None,
) -> None:
    returncode, _output, receipt = _run_synchronized_wrapper_error(
        tmp_path,
        wrapper=wrapper,
        error_phase=error_phase,
        invocation="executable",
        close_stderr=True,
    )

    assert receipt["outcome"] == "error"
    assert receipt["error"] == expected_error
    assert receipt["process_returncode"] == expected_process_returncode
    assert receipt["returncode"] == 1
    assert returncode == receipt["returncode"], {
        "process_returncode": returncode,
        "receipt": receipt,
    }


@pytest.mark.skipif(os.name != "posix", reason="requires UNIX sockets")
@pytest.mark.parametrize("wrapper", ["lock_and_run", "nccl_lock_wrapper"])
@pytest.mark.parametrize(
    ("error_phase", "expected_error"),
    [
        ("pre_lock", "clock acquisition failed"),
        ("restore", "clock restore failed"),
    ],
)
def test_wrapper_executable_keeps_healthy_exception_diagnostic(
    tmp_path: Path,
    wrapper: str,
    error_phase: str,
    expected_error: str,
) -> None:
    returncode, output, receipt = _run_synchronized_wrapper_error(
        tmp_path,
        wrapper=wrapper,
        error_phase=error_phase,
        invocation="executable",
        close_stderr=False,
    )

    assert returncode == 1
    assert "Traceback (most recent call last):" in output
    assert f"RuntimeError: {expected_error}" in output
    assert receipt["outcome"] == "error"
    assert receipt["returncode"] == 1


@pytest.mark.skipif(os.name != "posix", reason="requires UNIX sockets")
@pytest.mark.parametrize("wrapper", ["lock_and_run", "nccl_lock_wrapper"])
@pytest.mark.parametrize(
    ("error_phase", "expected_error"),
    [
        ("pre_lock", "clock acquisition failed"),
        ("restore", "clock restore failed"),
    ],
)
def test_wrapper_direct_api_still_raises_clock_error(
    tmp_path: Path,
    wrapper: str,
    error_phase: str,
    expected_error: str,
) -> None:
    returncode, output, receipt = _run_synchronized_wrapper_error(
        tmp_path,
        wrapper=wrapper,
        error_phase=error_phase,
        invocation="api",
        close_stderr=False,
    )

    assert returncode == 0
    direct_api_lines = [
        line.removeprefix("DIRECT_API_ERROR ")
        for line in output.splitlines()
        if line.startswith("DIRECT_API_ERROR ")
    ]
    assert direct_api_lines == [json.dumps({"error": expected_error})]
    assert receipt["outcome"] == "error"
    assert receipt["returncode"] == 1


def test_process_group_drain_retains_confirmed_survivors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cluster.scripts import process_group_custody

    survivor = {"pid": 4321, "name": "worker"}
    monkeypatch.setattr(
        process_group_custody,
        "_member_receipts",
        lambda _process_group_id: ([survivor], True),
    )

    monkeypatch.setattr(
        process_group_custody,
        "_process_group_has_live_members",
        lambda _process_group_id: False,
    )

    receipt, custody_error = process_group_custody.drain_owned_process_group(
        {
            "execution": {"process_group_id": 1234},
            "cancellation": {"received_signal": signal.SIGTERM.name},
        }
    )
    assert custody_error is False
    assert receipt["status"] == "drained_after_forwarded_signal"
    assert receipt["survivors_after_direct_child"] == [survivor]


@pytest.mark.parametrize(
    ("observed_token", "expected_actions"),
    [
        (
            "owned-token",
            [
                "kill --signal TERM container-id",
                "wait container-id",
                "rm container-id",
            ],
        ),
        ("different-token", []),
    ],
)
def test_container_cleanup_targets_only_the_named_owned_container(
    tmp_path: Path,
    observed_token: str,
    expected_actions: list[str],
) -> None:
    helper = (
        Path(__file__).resolve().parents[1]
        / "cluster"
        / "scripts"
        / "lib_owned_container_custody.sh"
    )
    action_log = tmp_path / "docker-actions.log"
    shell = r'''
set -euo pipefail
docker_exec() {
  if [[ "$1" == "inspect" ]]; then
    printf 'container-id|/owned-container|%s\n' "$OBSERVED_TOKEN"
    return 0
  fi
  printf '%s\n' "$*" >> "$ACTION_LOG"
}
source "$CUSTODY_HELPER"
stop_owned_container_and_wait owned-container owned-token
'''

    completed = subprocess.run(
        ["bash", "-c", shell],
        env={
            **os.environ,
            "ACTION_LOG": str(action_log),
            "CUSTODY_HELPER": str(helper),
            "OBSERVED_TOKEN": observed_token,
        },
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    actions = action_log.read_text().splitlines() if action_log.exists() else []
    assert actions == expected_actions


def test_vllm_sweeps_name_and_label_containers_before_signal_cleanup() -> None:
    scripts = Path(__file__).resolve().parents[1] / "cluster" / "scripts" / "repro"
    for name in (
        "run_vllm_serve_sweep_container.sh",
        "run_vllm_serve_request_rate_sweep_container.sh",
    ):
        source = (scripts / name).read_text(encoding="utf-8")
        assert 'trap \'on_container_signal 143\' TERM' in source
        assert 'trap \'on_container_signal 129\' HUP' in source
        assert 'trap \'on_container_signal 130\' INT' in source
        assert '--name "$safe_name"' in source
        assert '--label "ai.performance.wrapper-owner=${owner_token}"' in source
        assert (
            'stop_owned_container_and_wait "$CURRENT_CONTAINER_NAME" '
            '"$CURRENT_CONTAINER_OWNER_TOKEN"'
        ) in source


def test_gemv_eval_keeps_the_score_fd_and_both_command_streams(tmp_path: Path) -> None:
    from labs.nvfp4_gemv.local_eval import _run_official_eval

    (tmp_path / "eval.py").write_text(
        "import os, sys\n"
        "assert sys.argv[1:] == ['leaderboard', 'benchmarks.txt']\n"
        "assert os.environ['POPCORN_SEED'] == '7'\n"
        "print('x' * 262144, flush=True)\n"
        "print('diagnostic', file=sys.stderr, flush=True)\n"
        "os.write(int(os.environ['POPCORN_FD']), b'score-ready')\n",
        encoding="utf-8",
    )

    code, log = _run_official_eval(work_dir=tmp_path, seed=7)

    assert code == 0
    assert log == "score-ready\n[eval.stdout]\n" + ("x" * 262144) + "\n\n[eval.stderr]\ndiagnostic\n"
