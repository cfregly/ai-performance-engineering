from __future__ import annotations

import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest

from core.utils import cooperative_subprocess
from tests.signal_test_utils import default_signal_dispositions


def test_interactive_launcher_streams_output_and_preserves_exit_code(capfd) -> None:
    returncode = cooperative_subprocess.run_interactive_cooperative_process(
        [
            sys.executable,
            "-c",
            "import sys; print('interactive stdout', flush=True); "
            "print('interactive stderr', file=sys.stderr, flush=True); raise SystemExit(7)",
        ]
    )

    captured = capfd.readouterr()
    assert returncode == 7
    assert captured.out == "interactive stdout\n"
    assert captured.err == "interactive stderr\n"


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX child exit status")
def test_interactive_launcher_reports_shell_exit_for_direct_child_signal() -> None:
    returncode = cooperative_subprocess.run_interactive_cooperative_process(
        [sys.executable, "-c", "import os, signal; os.kill(os.getpid(), signal.SIGKILL)"]
    )

    assert returncode == 128 + signal.SIGKILL


@pytest.mark.skipif(os.name != "posix", reason="pass_fds requires POSIX descriptor inheritance")
def test_owned_process_inherits_explicit_file_descriptors() -> None:
    read_fd, write_fd = os.pipe()
    try:
        os.write(write_fd, b"owned descriptor payload")
        os.close(write_fd)
        write_fd = -1

        result = cooperative_subprocess.run_cooperative_process(
            [
                sys.executable,
                "-c",
                "import os, sys; print(os.read(int(sys.argv[1]), 4096).decode())",
                str(read_fd),
            ],
            pass_fds=(read_fd,),
        )
    finally:
        os.close(read_fd)
        if write_fd >= 0:
            os.close(write_fd)

    assert result["returncode"] == 0, result["stderr"]
    assert result["stdout"] == "owned descriptor payload\n"


def test_owner_cancellation_before_spawn_prevents_process_launch() -> None:
    states: list[str] = []

    def publish(state: str, details: dict[str, object]) -> None:
        states.append(state)
        if state == "starting":
            details["cancel"](signal.SIGTERM)  # type: ignore[operator]

    with pytest.raises(cooperative_subprocess.CooperativeProcessInterrupted) as interrupted:
        cooperative_subprocess.run_cooperative_process(
            ["this-command-must-not-launch"],
            cancellation_signal=None,
            state_callback=publish,
        )

    result = interrupted.value.result
    assert states == ["starting", "cleanup_completed"]
    assert result["execution"]["launch_skipped"] is True
    assert result["cancellation"]["received_signal"] == signal.SIGTERM.name
    assert result["cancellation"]["status"] == "not_started"
    assert result["cancellation"]["signal_forwarded"] is False


def test_owner_registration_failure_prevents_process_launch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spawned = False

    def reject_spawn(*_args, **_kwargs):
        nonlocal spawned
        spawned = True
        raise AssertionError("child must not start without registered ownership")

    def fail_registration(state: str, _details: dict[str, object]) -> None:
        if state == "starting":
            raise RuntimeError("owner registration failed")

    monkeypatch.setattr(cooperative_subprocess.subprocess, "Popen", reject_spawn)
    with pytest.raises(RuntimeError, match="owner registration failed"):
        cooperative_subprocess.run_cooperative_process(
            ["this-command-must-not-launch"],
            state_callback=fail_registration,
        )

    assert spawned is False


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX process groups")
@pytest.mark.parametrize("hard_deadline", [False, True])
def test_unhandled_owner_abort_reaps_the_real_child(tmp_path, monkeypatch, hard_deadline) -> None:
    marker = tmp_path / "restored"
    monkeypatch.setenv("AISP_ABORT_TEST_MARKER", str(marker))
    script = (
        "import os, signal\n"
        "from pathlib import Path\n"
        "def restore(*_):\n"
        "    Path(os.environ['AISP_ABORT_TEST_MARKER']).touch()\n"
        "    raise SystemExit(23)\n"
        f"signal.signal(signal.SIGTERM, {'signal.SIG_IGN' if hard_deadline else 'restore'})\n"
        "print('ready', flush=True)\n"
        "signal.pause()\n"
    )
    real_popen = subprocess.Popen
    spawned = []
    states = []
    abort = SystemExit(47)

    def spawn(*args, **kwargs):
        child = real_popen(*args, **kwargs)
        spawned.append(child)
        assert child.stdout.readline() == "ready\n"
        communicate = child.communicate
        bounded_cleanup_started = False

        def cleanup_wait(timeout=None):
            nonlocal bounded_cleanup_started
            if hard_deadline and not bounded_cleanup_started:
                assert timeout is not None, "Abort cleanup dropped the configured hard deadline"
                bounded_cleanup_started = True
            return communicate(timeout=timeout)

        def interrupt_wait(timeout=None):
            child.communicate = cleanup_wait
            raise abort

        child.communicate = interrupt_wait
        return child

    monkeypatch.setattr(cooperative_subprocess.subprocess, "Popen", spawn)
    try:
        with pytest.raises(SystemExit) as error:
            cooperative_subprocess.run_cooperative_process(
                [sys.executable, "-c", script],
                cancellation_signal=None,
                timeout_seconds=1 if hard_deadline else None,
                deadline_signal=signal.SIGKILL if hard_deadline else signal.SIGTERM,
                state_callback=lambda state, details: states.append(state),
            )
        assert error.value is abort
        if hard_deadline:
            assert spawned[0].poll() == -signal.SIGKILL
            assert states == ["starting", "started", "deadline_reached", "cleanup_completed"]
        else:
            assert spawned[0].poll() == 23
            assert marker.exists()
    finally:
        for child in spawned:
            if child.poll() is None:
                child.kill()
                child.wait()


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX process groups")
@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGHUP], ids=["SIGTERM", "SIGHUP"])
def test_unexpected_owner_error_keeps_shutdown_received_during_cleanup(monkeypatch, signum) -> None:
    real_popen = subprocess.Popen
    spawned = []
    owner_error = RuntimeError("unexpected owner error")
    owner_error.add_note("owner cleanup details")
    script = (
        "import signal, sys\n"
        "def restore(*_):\n"
        "    print('cleanup stdout', flush=True)\n"
        "    print('cleanup stderr', file=sys.stderr, flush=True)\n"
        "    raise SystemExit(23)\n"
        "signal.signal(signal.SIGTERM, restore)\n"
        "print('ready', flush=True)\n"
        "signal.pause()\n"
    )

    def spawn(*args, **kwargs):
        child = real_popen(*args, **kwargs)
        spawned.append(child)
        assert child.stdout.readline() == "ready\n"
        communicate = child.communicate

        def finish_cleanup(*args, **kwargs):
            signal.raise_signal(signum)
            return communicate(*args, **kwargs)

        def fail_first_wait(*args, **kwargs):
            child.communicate = finish_cleanup
            raise owner_error

        child.communicate = fail_first_wait
        return child

    monkeypatch.setattr(cooperative_subprocess.subprocess, "Popen", spawn)
    try:
        with default_signal_dispositions(signum):
            with pytest.raises(cooperative_subprocess.CooperativeProcessInterrupted) as error:
                cooperative_subprocess.run_cooperative_process(
                    [sys.executable, "-c", script], cancellation_signal=None,
                )
        assert error.value.__cause__ is owner_error
        result = error.value.result
        assert result["owner_error"] == {
            "type": "RuntimeError",
            "message": "unexpected owner error",
            "notes": ["owner cleanup details"],
        }
        assert result["returncode"] == 23
        assert result["cancellation"]["received_signal"] == signum.name
        assert result["cancellation"]["signal"] == signal.SIGTERM.name
        assert result["stdout"] == "cleanup stdout\n"
        assert result["stderr"] == "cleanup stderr\n"
    finally:
        for child in spawned:
            if child.poll() is None:
                child.kill()
                child.wait()


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX process groups")
def test_configured_hard_deadline_reaps_a_child_after_owner_cancels(monkeypatch) -> None:
    real_popen = subprocess.Popen
    real_killpg = os.killpg
    spawned = []
    signals = []
    states = []

    def spawn(*args, **kwargs):
        child = real_popen(*args, **kwargs)
        spawned.append(child)
        assert child.stdout.readline() == "ready\n"
        communicate = child.communicate
        deadline_reached = False

        def reach_configured_deadline(timeout=None):
            nonlocal deadline_reached
            if not deadline_reached:
                deadline_reached = True
                assert timeout is not None
                raise subprocess.TimeoutExpired(child.args, timeout)
            assert signals == [signal.SIGTERM, signal.SIGKILL]
            return communicate()

        child.communicate = reach_configured_deadline
        return child

    def signal_group(group, signum):
        signals.append(signum)
        real_killpg(group, signum)

    def publish(state, details):
        states.append(state)
        if state == "started":
            details["cancel"](signal.SIGTERM)

    monkeypatch.setattr(cooperative_subprocess.subprocess, "Popen", spawn)
    monkeypatch.setattr(cooperative_subprocess.os, "killpg", signal_group)
    try:
        with pytest.raises(cooperative_subprocess.CooperativeProcessInterrupted) as error:
            cooperative_subprocess.run_cooperative_process(
                [
                    sys.executable, "-c",
                    "import signal\n"
                    "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                    "print('ready', flush=True)\n"
                    "signal.pause()",
                ],
                cancellation_signal=None,
                timeout_seconds=10,
                deadline_signal=signal.SIGKILL,
                state_callback=publish,
            )
        assert states == ["starting", "started", "deadline_reached", "cleanup_completed"]
        assert error.value.result["timeout_hit"] is True
        assert error.value.result["returncode"] == -signal.SIGKILL
        assert error.value.result["cancellation"]["received_signal"] == signal.SIGTERM.name
    finally:
        for child in spawned:
            if child.poll() is None:
                child.kill()
                child.wait()


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX child signal defaults")
@pytest.mark.parametrize("signum", cooperative_subprocess.PROCESS_TERMINATION_SIGNALS)
def test_owned_child_does_not_inherit_ignored_termination(signum) -> None:
    previous = signal.signal(signum, signal.SIG_IGN)
    try:
        result = cooperative_subprocess.run_cooperative_process(
            [
                sys.executable,
                "-c",
                "import signal, sys; print(signal.getsignal(int(sys.argv[1])) == signal.SIG_DFL)",
                str(int(signum)),
            ],
        )
    finally:
        signal.signal(signum, previous)
    assert result["returncode"] == 0, result["stderr"]
    assert result["stdout"].strip() == "True"


@pytest.mark.skipif(not hasattr(signal, "SIGALRM"), reason="requires POSIX suite alarms")
def test_explicit_abort_during_owned_cleanup_takes_precedence(monkeypatch) -> None:
    original_popen = subprocess.Popen

    def spawn(*args, **kwargs):
        process = original_popen(*args, **kwargs)
        signal.raise_signal(signal.SIGALRM)
        signal.raise_signal(signal.SIGINT)
        return process

    monkeypatch.setattr(cooperative_subprocess.subprocess, "Popen", spawn)
    with pytest.raises(cooperative_subprocess.CooperativeProcessInterrupted) as interrupted:
        cooperative_subprocess.run_cooperative_process(
            [sys.executable, "-c", "import signal; signal.pause()"],
            cancellation_signal=signal.SIGTERM,
            interrupt_signals=(signal.SIGALRM, signal.SIGINT),
        )
    cancellation = interrupted.value.result["cancellation"]
    assert cancellation["received_signal"] == "SIGINT"
    assert cancellation["repeated_interrupts"] == 1


@pytest.mark.skipif(os.name != "posix", reason="Cooperative cancellation uses POSIX signals")
@pytest.mark.parametrize("start_new_session", [False, True], ids=["caller-group", "owned-group"])
@pytest.mark.parametrize("interrupt_phase", ["launch", "forward"])
def test_interrupt_reaps_child_and_keeps_output(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    start_new_session: bool,
    interrupt_phase: str,
) -> None:
    child_script = tmp_path / "child.py"
    ready = tmp_path / "ready"
    child_script.write_text(
        """
import os
from pathlib import Path
import signal
import sys

def cleanup(_signal, _frame):
    if sys.argv[2] == "forward":
        os.kill(os.getppid(), signal.SIGINT)
    print("stdout from cleanup", flush=True)
    print("stderr from cleanup", file=sys.stderr, flush=True)
    raise SystemExit(7)

signal.signal(signal.SIGTERM, cleanup)
print("stdout before cancellation", flush=True)
print("stderr before cancellation", file=sys.stderr, flush=True)
Path(sys.argv[1]).touch()
while True:
    signal.pause()
""",
        encoding="utf-8",
    )
    original_popen = subprocess.Popen
    original_killpg = os.killpg
    children = []
    forwards = []
    original_sigint_handler = signal.getsignal(signal.SIGINT)

    def forward(original, target, requested_signal):
        forwards.append((target, requested_signal))
        if interrupt_phase == "forward" and len(forwards) == 1:
            signal.raise_signal(signal.SIGINT)
        original(requested_signal)

    def spawn(*args, **kwargs):
        child = original_popen(*args, **kwargs)
        children.append(child)
        while not ready.exists() and child.poll() is None:
            time.sleep(0.01)
        assert ready.exists()
        assert os.getpgid(child.pid) == (child.pid if start_new_session else os.getpgrp())

        if interrupt_phase == "launch":
            # Deliver before the owner can assign the spawned process.
            signal.raise_signal(signal.SIGINT)
        else:
            communicate = child.communicate
            calls = 0

            def interruptible_communicate():
                nonlocal calls
                calls += 1
                if calls == 1:
                    signal.raise_signal(signal.SIGINT)
                return communicate()

            child.communicate = interruptible_communicate

        if not start_new_session:
            send_signal = child.send_signal
            child.send_signal = lambda signum: forward(send_signal, child.pid, signum)
        return child

    def kill_group(group, signum):
        forward(lambda sig: original_killpg(group, sig), group, signum)

    monkeypatch.setattr(cooperative_subprocess.subprocess, "Popen", spawn)
    monkeypatch.setattr(cooperative_subprocess.os, "killpg", kill_group)

    try:
        try:
            cooperative_subprocess.run_cooperative_process(
                [sys.executable, str(child_script), str(ready), interrupt_phase],
                start_new_session=start_new_session,
                cancellation_signal=signal.SIGTERM,
            )
        except cooperative_subprocess.CooperativeProcessInterrupted as error:
            result = error.result
        except KeyboardInterrupt:
            pytest.fail("A bare KeyboardInterrupt escaped while the child was owned")
        else:
            pytest.fail("The subprocess call discarded cancellation")
        assert result["returncode"] == 7
        assert result["stdout"] == "stdout before cancellation\nstdout from cleanup\n"
        assert result["stderr"] == "stderr before cancellation\nstderr from cleanup\n"
        assert result["execution"]["start_new_session"] is start_new_session
        assert result["cancellation"]["status"] == "cleanup_completed"
        assert result["cancellation"]["repeated_interrupts"] == (0 if interrupt_phase == "launch" else 2)
        child = children[0]
        assert forwards == [(child.pid, signal.SIGTERM)]
        assert child.poll() == 7
        assert signal.getsignal(signal.SIGINT) is original_sigint_handler
    finally:
        for child in children:
            if child.poll() is None:
                os.kill(child.pid, signal.SIGKILL)
                child.wait()


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires POSIX fork and waitpid")
def test_forked_copy_cannot_run_the_signal_owners_finally_block(tmp_path):
    cleanup = tmp_path / "child-attempted-owner-cleanup"
    with cooperative_subprocess.unwind_on_process_termination():
        pid = os.fork()
        if pid == 0:
            try:
                os.kill(os.getpid(), signal.SIGTERM)
            finally:
                cleanup.touch()
                os._exit(99)
        _, status = os.waitpid(pid, 0)
    assert os.waitstatus_to_exitcode(status) == 128 + signal.SIGTERM
    assert not cleanup.exists()


def test_a_second_signal_can_abort_after_an_intermediate_handler_catches_the_first():
    with cooperative_subprocess.unwind_on_process_termination():
        with pytest.raises(SystemExit) as first:
            signal.raise_signal(signal.SIGTERM)
        assert first.value.code == 128 + signal.SIGTERM
        with pytest.raises(SystemExit) as second:
            signal.raise_signal(signal.SIGTERM)
        assert second.value.code == 128 + signal.SIGTERM


@pytest.mark.skipif(not hasattr(signal, "SIGALRM"), reason="requires POSIX suite alarms")
@pytest.mark.parametrize("deadline_already_raised", [False, True])
def test_abort_during_cleanup_takes_precedence_over_recoverable_suite_deadline(deadline_already_raised):
    from core.harness.suite_deadline import SuiteDeadlineAlarm

    class RequestedAbort(BaseException):
        pass

    def abort(_signum, _frame):
        raise RequestedAbort

    suite_alarm = SuiteDeadlineAlarm(60)
    previous_alarm = signal.signal(signal.SIGALRM, suite_alarm)
    previous_term = signal.signal(signal.SIGTERM, abort)
    resources = []
    try:
        with pytest.raises(RequestedAbort):
            try:
                if deadline_already_raised:
                    signal.raise_signal(signal.SIGALRM)
            finally:
                with cooperative_subprocess.defer_process_signals():
                    if not deadline_already_raised:
                        signal.raise_signal(signal.SIGALRM)
                    signal.raise_signal(signal.SIGTERM)
                    resources.append("restored")
    finally:
        signal.signal(signal.SIGTERM, previous_term)
        signal.signal(signal.SIGALRM, previous_alarm)
    assert resources == ["restored"]
