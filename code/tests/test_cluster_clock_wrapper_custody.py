"""Verify clock-owning CLI wrappers wait for their child to exit."""

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile

import pytest


_FIXTURE_OWNER = """
from contextlib import contextmanager
from importlib import import_module
import os
from pathlib import Path
import sys

from core.utils.cooperative_subprocess import unwind_on_process_termination

state = Path(os.environ["AISP_TEST_CLOCK_CUSTODY_DIRECTORY"]) / "clocks"


@contextmanager
def lock_clocks(*args, **kwargs):
    with unwind_on_process_termination():
        state.write_text("locked")
        try:
            yield 1.0, 1.0
        finally:
            state.write_text("restored")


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


def _clock_entrypoint_python(tmp_path: Path) -> Path:
    entrypoint = tmp_path / "fixture-python"
    entrypoint.write_text(f"#!{sys.executable}\n{_FIXTURE_ENTRYPOINT_PYTHON}")
    entrypoint.chmod(0o700)
    return entrypoint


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
    wrapper_options = ["--lock-meta-out", str(metadata)] if wrapper == "lock_and_run" else []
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
            env={
                **os.environ,
                "CUDA_VISIBLE_DEVICES": "",
                "RAMP_GPU_CLOCKS": "0",
                "AISP_TEST_CLOCK_CUSTODY_DIRECTORY": str(tmp_path),
            },
        )
        try:
            connection, _ = signal_ready.accept()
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
def test_normal_direct_child_exit_reports_and_drains_its_live_workload(tmp_path: Path) -> None:
    state = tmp_path / "clocks"
    child_receipt = tmp_path / "child.json"
    metadata = tmp_path / "lock.json"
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
                "cluster.scripts.lock_and_run",
                "--lock-meta-out",
                str(metadata),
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
            env={
                **os.environ,
                "CUDA_VISIBLE_DEVICES": "",
                "AISP_TEST_CLOCK_CUSTODY_DIRECTORY": str(tmp_path),
            },
        )
        try:
            connection, _ = signal_ready.accept()
            with connection, connection.makefile("r") as ready:
                child_pid = int(ready.readline())

            assert process.wait() == 1
            assert state.read_text() == "restored"
            assert json.loads(child_receipt.read_text()) == {
                "signum": signal.SIGTERM,
                "clocks_when_child_exited": "locked",
            }
            with pytest.raises(ProcessLookupError):
                os.kill(child_pid, 0)
            receipt = json.loads(metadata.read_text())
            assert receipt["outcome"] == "process_group_custody_error"
            assert receipt["process_returncode"] == 0
            assert receipt["returncode"] == 1
            assert receipt["process_group_cleanup"]["signal_sent_after_direct_child"] == (
                signal.SIGTERM.name
            )
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            if child_pid is not None:
                with contextlib.suppress(ProcessLookupError):
                    os.kill(child_pid, signal.SIGKILL)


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
            env=environment,
        )
        try:
            connection, _ = signal_ready.accept()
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
            env=environment,
        )
        try:
            connection, _ = signal_ready.accept()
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


@pytest.mark.parametrize(
    ("observed_token", "expected_actions"),
    [
        (
            "owned-token",
            [
                "kill --signal TERM owned-container",
                "wait owned-container",
                "rm owned-container",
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
    printf '%s\n' "$OBSERVED_TOKEN"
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
