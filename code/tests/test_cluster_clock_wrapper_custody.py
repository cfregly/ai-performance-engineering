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
        process = subprocess.Popen(
            [
                sys.executable, "-c", _FIXTURE_OWNER, f"cluster.scripts.{wrapper}",
                *wrapper_options, "--",
                sys.executable, "-c", _FIXTURE_CHILD, str(state), str(child_receipt), address,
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
                assert lock["process_returncode"] == 23
                assert lock["returncode"] == 128 + signum
                assert lock["clock_restore_elapsed_seconds"] >= 0
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            if child_pid is not None:
                with contextlib.suppress(ProcessLookupError):
                    os.kill(child_pid, signal.SIGKILL)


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
