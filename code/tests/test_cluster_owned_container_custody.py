from __future__ import annotations

from contextlib import suppress
import csv
import json
import os
from pathlib import Path
import shlex
import signal
import stat
import subprocess
import sys

import pytest

from tests.signal_test_utils import reset_child_signals_preexec


REPO_CODE = Path(__file__).resolve().parents[1]
CUSTODY_HELPER = REPO_CODE / "cluster" / "scripts" / "lib_owned_container_custody.sh"


def _write_executable(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


@pytest.mark.parametrize(
    ("kill_rc", "wait_rc", "expected_message"),
    [
        (41, 0, "docker kill rc=41"),
        (0, 42, "docker wait rc=42"),
    ],
)
def test_cleanup_reports_docker_action_failures(
    tmp_path: Path,
    kill_rc: int,
    wait_rc: int,
    expected_message: str,
) -> None:
    action_log = tmp_path / "actions.log"
    shell = r'''
set -u
docker_exec() {
  if [[ "$1" == "inspect" ]]; then
    printf '%s\n' 'owned-id|/owned-container|owned-token'
    return 0
  fi
  printf '%s\n' "$*" >> "$ACTION_LOG"
  case "$1" in
    kill) return "$KILL_RC" ;;
    wait) return "$WAIT_RC" ;;
    rm) return 0 ;;
  esac
}
source "$CUSTODY_HELPER"
stop_owned_container_and_wait owned-container owned-token
'''
    completed = subprocess.run(
        ["bash", "-c", shell],
        env={
            **os.environ,
            "ACTION_LOG": str(action_log),
            "CUSTODY_HELPER": str(CUSTODY_HELPER),
            "KILL_RC": str(kill_rc),
            "WAIT_RC": str(wait_rc),
        },
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode != 0
    assert expected_message in completed.stderr
    assert action_log.read_text(encoding="utf-8").splitlines()[:2] == [
        "kill --signal TERM owned-id",
        "wait owned-id",
    ]


def test_cleanup_reports_when_docker_cannot_verify_ownership(tmp_path: Path) -> None:
    shell = r'''
set -u
docker_exec() {
  case "$1" in
    inspect) return 55 ;;
    ps) return 56 ;;
    *) return 99 ;;
  esac
}
source "$CUSTODY_HELPER"
stop_owned_container_and_wait owned-container owned-token
'''
    completed = subprocess.run(
        ["bash", "-c", shell],
        env={**os.environ, "CUSTODY_HELPER": str(CUSTODY_HELPER)},
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode != 0
    assert "docker inspect rc=55, docker ps rc=56" in completed.stderr


def test_cleanup_targets_immutable_id_after_exact_name_verification(
    tmp_path: Path,
) -> None:
    action_log = tmp_path / "actions.log"
    shell = r'''
set -u
docker_exec() {
  if [[ "$1" == "inspect" ]]; then
    printf '%s\n' 'original-id|/exact-name|owner-token'
    return 0
  fi
  printf '%s\n' "$*" >> "$ACTION_LOG"
  return 0
}
source "$CUSTODY_HELPER"
stop_owned_container_and_wait exact-name owner-token
'''
    completed = subprocess.run(
        ["bash", "-c", shell],
        env={
            **os.environ,
            "ACTION_LOG": str(action_log),
            "CUSTODY_HELPER": str(CUSTODY_HELPER),
        },
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert action_log.read_text(encoding="utf-8").splitlines() == [
        "kill --signal TERM original-id",
        "wait original-id",
        "rm original-id",
    ]


def _write_fake_docker(path: Path) -> None:
    _write_executable(
        path,
        f"""#!{sys.executable}
import json
import os
from pathlib import Path
import signal
import sys


args = sys.argv[1:]
with Path(os.environ["DOCKER_ACTION_LOG"]).open("a", encoding="utf-8") as stream:
    stream.write(json.dumps(args) + "\\n")

command = args[0]
if command == "inspect":
    inspect_rc = int(os.environ.get("DOCKER_INSPECT_RC", "0"))
    if inspect_rc:
        raise SystemExit(inspect_rc)
    explicit_record = os.environ.get("DOCKER_INSPECT_RECORD")
    if explicit_record is not None:
        print(explicit_record)
        raise SystemExit(0)
    container_id = os.environ.get("DOCKER_CONTAINER_ID", "container-id")
    container_name = os.environ.get("DOCKER_CONTAINER_NAME", "exact-name")
    print(f"{{container_id}}|/{{container_name}}|{{os.environ['DOCKER_OBSERVED_TOKEN']}}")
    raise SystemExit(0)
if command == "ps":
    print(os.environ.get("DOCKER_PS_NAMES", ""))
    raise SystemExit(int(os.environ.get("DOCKER_PS_RC", "0")))
if command == "run":
    print("READY", flush=True)
    if os.environ.get("DOCKER_BLOCK_RUN") != "1":
        raise SystemExit(0)
    for signum in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT, signal.SIGQUIT):
        signal.signal(signum, lambda received, frame: sys.exit(128 + received))
    while True:
        signal.pause()
if command == "kill":
    ready_fifo = os.environ.get("DOCKER_CLEANUP_READY_FIFO")
    release_fifo = os.environ.get("DOCKER_CLEANUP_RELEASE_FIFO")
    if ready_fifo and release_fifo:
        with Path(ready_fifo).open("w", encoding="utf-8") as stream:
            stream.write("cleanup-ready\\n")
        with Path(release_fifo).open("r", encoding="utf-8") as stream:
            stream.readline()
    raise SystemExit(int(os.environ.get("DOCKER_KILL_RC", "0")))
if command == "wait":
    raise SystemExit(int(os.environ.get("DOCKER_WAIT_RC", "0")))
if command == "rm":
    raise SystemExit(int(os.environ.get("DOCKER_RM_RC", "0")))
if command == "stop":
    raise SystemExit(int(os.environ.get("DOCKER_STOP_RC", "0")))
raise SystemExit(64)
""",
    )


def _write_stateful_fake_docker_dispatcher(path: Path) -> None:
    _write_executable(
        path,
        f"""#!{sys.executable}
import json
import os
from pathlib import Path
import sys


args = sys.argv[1:]
action_log = Path(os.environ["DOCKER_ACTION_LOG"])
state_path = Path(os.environ["DOCKER_STATE_PATH"])
mode = os.environ["DOCKER_DISPATCH_MODE"]
with action_log.open("a", encoding="utf-8") as stream:
    stream.write(json.dumps(args) + "\\n")

command = args[0]
state = state_path.read_text(encoding="utf-8").strip()
if command == "inspect":
    if state == "gone":
        raise SystemExit(55)
    if state == "unverifiable":
        raise SystemExit(56)
    token = "foreign-token" if state == "foreign" else "owner-token"
    print(f"container-id|/exact-name|{{token}}")
    raise SystemExit(0)
if command == "ps":
    if state == "gone":
        print("")
        raise SystemExit(0)
    if state == "unverifiable":
        raise SystemExit(57)
    print("exact-name")
    raise SystemExit(0)
if command == "exec":
    if mode == "exec-disappears":
        state_path.write_text("gone\\n", encoding="utf-8")
        raise SystemExit(137)
    raise SystemExit(0)
if command == "stop":
    next_state = {{
        "stop-disappears": "gone",
        "stop-foreign": "foreign",
        "stop-unverifiable": "unverifiable",
    }}.get(mode)
    if next_state is not None:
        state_path.write_text(next_state + "\\n", encoding="utf-8")
    if mode in {{"stop-disappears", "stop-remains", "stop-foreign", "stop-unverifiable"}}:
        raise SystemExit(44)
    state_path.write_text("gone\\n", encoding="utf-8")
    raise SystemExit(0)
raise SystemExit(64)
""",
    )


def _write_fake_ssh_dispatcher(path: Path) -> None:
    _write_executable(
        path,
        """#!/usr/bin/env bash
set -u
shift
bash -c "$1"
""",
    )


def test_run_owned_cli_adds_exact_identity_and_preserves_arguments(tmp_path: Path) -> None:
    fake_bin = tmp_path / "bin"
    action_log = tmp_path / "docker.jsonl"
    _write_fake_docker(fake_bin / "docker")
    env = {
        **os.environ,
        "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
        "DOCKER_ACTION_LOG": str(action_log),
        "DOCKER_OBSERVED_TOKEN": "owner-token",
    }

    completed = subprocess.run(
        [
            "bash",
            str(CUSTODY_HELPER),
            "run-owned",
            "exact-name",
            "owner-token",
            "--",
            "image@sha256:digest",
            "python",
            "argument with spaces",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    actions = [json.loads(line) for line in action_log.read_text(encoding="utf-8").splitlines()]
    assert actions == [
        [
            "run",
            "--rm",
            "--name",
            "exact-name",
            "--label",
            "ai.performance.wrapper-owner=owner-token",
            "image@sha256:digest",
            "python",
            "argument with spaces",
        ]
    ]


def test_signal_cleanup_reports_failures_without_replacing_signal(tmp_path: Path) -> None:
    fake_bin = tmp_path / "bin"
    action_log = tmp_path / "docker.jsonl"
    _write_fake_docker(fake_bin / "docker")
    env = {
        **os.environ,
        "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
        "DOCKER_ACTION_LOG": str(action_log),
        "DOCKER_OBSERVED_TOKEN": "owner-token",
        "DOCKER_BLOCK_RUN": "1",
        "DOCKER_KILL_RC": "41",
        "DOCKER_WAIT_RC": "42",
    }
    process = subprocess.Popen(
        [
            "bash",
            str(CUSTODY_HELPER),
            "run-owned",
            "exact-name",
            "owner-token",
            "--",
            "image@sha256:digest",
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
        preexec_fn=reset_child_signals_preexec(),
    )
    assert process.stdout is not None
    assert process.stdout.readline().strip() == "READY"

    os.killpg(process.pid, signal.SIGTERM)
    stdout, stderr = process.communicate()

    assert process.returncode == 128 + signal.SIGTERM, (stdout, stderr)
    assert "docker kill rc=41" in stderr
    assert "docker wait rc=42" in stderr
    assert "preserving signal exit code 143" in stderr


@pytest.mark.parametrize(
    ("primary_signal", "repeated_signal"),
    [
        (signal.SIGTERM, signal.SIGTERM),
        (signal.SIGTERM, signal.SIGHUP),
        (signal.SIGHUP, signal.SIGTERM),
        (signal.SIGHUP, signal.SIGHUP),
    ],
)
def test_repeated_signal_does_not_interrupt_owned_cleanup(
    tmp_path: Path,
    primary_signal: signal.Signals,
    repeated_signal: signal.Signals,
) -> None:
    fake_bin = tmp_path / "bin"
    action_log = tmp_path / "docker.jsonl"
    cleanup_ready = tmp_path / "cleanup-ready.fifo"
    cleanup_release = tmp_path / "cleanup-release.fifo"
    os.mkfifo(cleanup_ready)
    os.mkfifo(cleanup_release)
    _write_fake_docker(fake_bin / "docker")
    env = {
        **os.environ,
        "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
        "DOCKER_ACTION_LOG": str(action_log),
        "DOCKER_OBSERVED_TOKEN": "owner-token",
        "DOCKER_BLOCK_RUN": "1",
        "DOCKER_CLEANUP_READY_FIFO": str(cleanup_ready),
        "DOCKER_CLEANUP_RELEASE_FIFO": str(cleanup_release),
    }
    process = subprocess.Popen(
        [
            "bash",
            str(CUSTODY_HELPER),
            "run-owned",
            "exact-name",
            "owner-token",
            "--",
            "image@sha256:digest",
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
        preexec_fn=reset_child_signals_preexec(),
    )
    assert process.stdout is not None
    assert process.stdout.readline().strip() == "READY"

    os.killpg(process.pid, primary_signal)
    assert cleanup_ready.read_text(encoding="utf-8").strip() == "cleanup-ready"
    release_fd = os.open(cleanup_release, os.O_WRONLY)
    os.killpg(process.pid, repeated_signal)
    try:
        os.write(release_fd, b"continue\n")
    except BrokenPipeError:
        pass
    finally:
        os.close(release_fd)
    stdout, stderr = process.communicate()

    assert process.returncode == 128 + primary_signal, (stdout, stderr)
    repeated_name = "TERM" if repeated_signal == signal.SIGTERM else "HUP"
    assert f"deferred repeated {repeated_name}" in stderr
    actions = [json.loads(line) for line in action_log.read_text(encoding="utf-8").splitlines()]
    commands = [args[0] for args in actions]
    assert commands.count("kill") == 1
    assert commands.count("wait") == 1
    assert commands.count("rm") == 1


def test_sourced_run_preserves_launch_status_under_errexit_when_cleanup_fails(
    tmp_path: Path,
) -> None:
    action_log = tmp_path / "actions.log"
    shell = r'''
set -euo pipefail
docker_exec() {
  if [[ "$1" == "inspect" ]]; then
    printf '%s\n' 'container-id|/exact-name|owned-token'
    return 0
  fi
  printf '%s\n' "$*" >> "$ACTION_LOG"
  case "$1" in
    run) return 37 ;;
    kill) return 41 ;;
    wait) return 42 ;;
    rm) return 43 ;;
  esac
}
source "$CUSTODY_HELPER"
run_owned_container exact-name owned-token image@sha256:digest
'''
    completed = subprocess.run(
        ["bash", "-c", shell],
        env={
            **os.environ,
            "ACTION_LOG": str(action_log),
            "CUSTODY_HELPER": str(CUSTODY_HELPER),
        },
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 37
    assert "docker run rc=37" in completed.stderr
    assert "docker kill rc=41" in completed.stderr
    assert "docker wait rc=42" in completed.stderr
    assert "docker rm rc=43" in completed.stderr


def test_exec_owned_cli_refuses_a_same_name_container_with_another_owner(
    tmp_path: Path,
) -> None:
    fake_bin = tmp_path / "bin"
    action_log = tmp_path / "docker.jsonl"
    _write_fake_docker(fake_bin / "docker")
    env = {
        **os.environ,
        "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
        "DOCKER_ACTION_LOG": str(action_log),
        "DOCKER_OBSERVED_TOKEN": "another-owner",
    }

    completed = subprocess.run(
        [
            "bash",
            str(CUSTODY_HELPER),
            "exec-owned",
            "exact-name",
            "owner-token",
            "--",
            "ray",
            "stop",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 3
    assert "owner label does not match" in completed.stderr
    actions = [json.loads(line) for line in action_log.read_text(encoding="utf-8").splitlines()]
    assert len(actions) == 1
    assert actions[0][0] == "inspect"


@pytest.mark.parametrize(("stop_rc", "expected_rc"), [(0, 0), (44, 1)])
def test_stop_owned_with_grace_preserves_existing_caller_policy(
    tmp_path: Path,
    stop_rc: int,
    expected_rc: int,
) -> None:
    fake_bin = tmp_path / "bin"
    action_log = tmp_path / "docker.jsonl"
    _write_fake_docker(fake_bin / "docker")
    env = {
        **os.environ,
        "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
        "DOCKER_ACTION_LOG": str(action_log),
        "DOCKER_OBSERVED_TOKEN": "owner-token",
        "DOCKER_STOP_RC": str(stop_rc),
    }

    completed = subprocess.run(
        [
            "bash",
            str(CUSTODY_HELPER),
            "stop-owned-with-grace",
            "exact-name",
            "owner-token",
            "30",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == expected_rc
    actions = [json.loads(line) for line in action_log.read_text(encoding="utf-8").splitlines()]
    assert ["stop", "-t", "30", "container-id"] in actions
    if stop_rc:
        assert [args[0] for args in actions] == ["inspect", "stop", "inspect"]
        assert "docker stop rc=44" in completed.stderr
    else:
        assert [args[0] for args in actions] == ["inspect", "stop"]


def test_stop_owned_with_grace_refuses_a_foreign_same_name_container(
    tmp_path: Path,
) -> None:
    fake_bin = tmp_path / "bin"
    action_log = tmp_path / "docker.jsonl"
    _write_fake_docker(fake_bin / "docker")
    env = {
        **os.environ,
        "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
        "DOCKER_ACTION_LOG": str(action_log),
        "DOCKER_OBSERVED_TOKEN": "another-owner",
    }

    completed = subprocess.run(
        [
            "bash",
            str(CUSTODY_HELPER),
            "stop-owned-with-grace",
            "exact-name",
            "owner-token",
            "30",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 3
    assert "owner label does not match" in completed.stderr
    actions = [json.loads(line) for line in action_log.read_text(encoding="utf-8").splitlines()]
    assert len(actions) == 1
    assert actions[0][0] == "inspect"


def test_stop_owned_with_grace_treats_an_already_gone_container_as_clean(
    tmp_path: Path,
) -> None:
    fake_bin = tmp_path / "bin"
    action_log = tmp_path / "docker.jsonl"
    _write_fake_docker(fake_bin / "docker")
    env = {
        **os.environ,
        "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
        "DOCKER_ACTION_LOG": str(action_log),
        "DOCKER_OBSERVED_TOKEN": "owner-token",
        "DOCKER_INSPECT_RC": "55",
        "DOCKER_PS_NAMES": "",
    }

    completed = subprocess.run(
        [
            "bash",
            str(CUSTODY_HELPER),
            "stop-owned-with-grace",
            "exact-name",
            "owner-token",
            "30",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert "already gone" in completed.stderr
    actions = [json.loads(line) for line in action_log.read_text(encoding="utf-8").splitlines()]
    assert [args[0] for args in actions] == ["inspect", "ps"]


def test_exec_owned_treats_an_already_gone_cleanup_target_as_clean(
    tmp_path: Path,
) -> None:
    fake_bin = tmp_path / "bin"
    action_log = tmp_path / "docker.jsonl"
    _write_fake_docker(fake_bin / "docker")
    env = {
        **os.environ,
        "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
        "DOCKER_ACTION_LOG": str(action_log),
        "DOCKER_OBSERVED_TOKEN": "owner-token",
        "DOCKER_INSPECT_RC": "55",
        "DOCKER_PS_NAMES": "",
    }

    completed = subprocess.run(
        [
            "bash",
            str(CUSTODY_HELPER),
            "exec-owned",
            "exact-name",
            "owner-token",
            "--",
            "ray",
            "stop",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert "already gone" in completed.stderr
    actions = [json.loads(line) for line in action_log.read_text(encoding="utf-8").splitlines()]
    assert [args[0] for args in actions] == ["inspect", "ps"]


@pytest.mark.parametrize(
    ("dispatch_mode", "expected_rc"),
    [
        ("exec-disappears", 0),
        ("stop-disappears", 0),
        ("stop-remains", 1),
        ("stop-foreign", 1),
        ("stop-unverifiable", 1),
    ],
)
def test_stop_remote_worker_uses_the_final_owned_stop_status(
    tmp_path: Path,
    dispatch_mode: str,
    expected_rc: int,
) -> None:
    script = (
        REPO_CODE
        / "cluster"
        / "scripts"
        / "repro"
        / "run_vllm_serve_multinode_container.sh"
    )
    function_source = _extract_bash_function(
        script.read_text(encoding="utf-8"),
        "stop_remote_worker",
    )
    fake_bin = tmp_path / "bin"
    action_log = tmp_path / "docker.jsonl"
    state_path = tmp_path / "container-state.txt"
    state_path.write_text("owned\n", encoding="utf-8")
    _write_stateful_fake_docker_dispatcher(fake_bin / "docker")
    _write_fake_ssh_dispatcher(fake_bin / "fake-ssh")
    shell = f"""
set -u
{function_source}
SSH_BASE=("$FAKE_SSH")
WORKER_TARGET=fake-worker
CONTAINER_CUSTODY_HELPER="$CUSTODY_HELPER"
WORKER_CONTAINER_NAME=exact-name
WORKER_CONTAINER_OWNER_TOKEN=owner-token
WORKER_SSH_PID=4242
WORKER_STOP_REQUESTED=0
worker_probe_count=0
kill() {{
  if [[ "${{1:-}}" == "-0" ]]; then
    worker_probe_count=$((worker_probe_count + 1))
    if [[ "$worker_probe_count" -eq 1 ]]; then
      return 0
    fi
    return 1
  fi
  return 0
}}
stop_remote_worker 0
"""
    completed = subprocess.run(
        ["bash", "-c", shell],
        env={
            **os.environ,
            "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
            "CUSTODY_HELPER": str(CUSTODY_HELPER),
            "DOCKER_ACTION_LOG": str(action_log),
            "DOCKER_DISPATCH_MODE": dispatch_mode,
            "DOCKER_STATE_PATH": str(state_path),
            "FAKE_SSH": str(fake_bin / "fake-ssh"),
        },
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == expected_rc, completed.stderr
    actions = [json.loads(line) for line in action_log.read_text(encoding="utf-8").splitlines()]
    commands = [args[0] for args in actions]
    if dispatch_mode == "exec-disappears":
        assert commands == ["inspect", "exec", "inspect", "ps"]
        assert "rc=137" in completed.stderr
    else:
        assert ["stop", "-t", "30", "container-id"] in actions
        assert commands[:4] == ["inspect", "exec", "inspect", "stop"]
    if dispatch_mode == "stop-disappears":
        assert commands[4:] == ["inspect", "ps"]
        assert "already gone" in completed.stderr
    if dispatch_mode in {"stop-remains", "stop-foreign", "stop-unverifiable"}:
        assert "owned worker container cleanup failed" in completed.stderr


def test_signal_cleanup_preserves_first_signal_when_stderr_reader_is_closed(
    tmp_path: Path,
) -> None:
    fake_bin = tmp_path / "bin"
    action_log = tmp_path / "docker.jsonl"
    _write_fake_docker(fake_bin / "docker")
    process = subprocess.Popen(
        [
            "bash",
            str(CUSTODY_HELPER),
            "run-owned",
            "exact-name",
            "owner-token",
            "--",
            "image@sha256:digest",
        ],
        env={
            **os.environ,
            "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
            "DOCKER_ACTION_LOG": str(action_log),
            "DOCKER_BLOCK_RUN": "1",
            "DOCKER_INSPECT_RC": "55",
            "DOCKER_OBSERVED_TOKEN": "owner-token",
        },
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
        preexec_fn=reset_child_signals_preexec(),
    )
    try:
        assert process.stdout is not None
        assert process.stderr is not None
        assert process.stdout.readline().strip() == "READY"
        process.stderr.close()
        os.killpg(process.pid, signal.SIGTERM)
        returncode = process.wait()
    finally:
        if process.poll() is None:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()

    assert returncode == 128 + signal.SIGTERM
    actions = [json.loads(line) for line in action_log.read_text(encoding="utf-8").splitlines()]
    assert [args[0] for args in actions] == ["run", "inspect", "ps"]


def test_token_only_inspect_record_is_rejected(tmp_path: Path) -> None:
    fake_bin = tmp_path / "bin"
    action_log = tmp_path / "docker.jsonl"
    _write_fake_docker(fake_bin / "docker")
    env = {
        **os.environ,
        "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
        "DOCKER_ACTION_LOG": str(action_log),
        "DOCKER_OBSERVED_TOKEN": "owner-token",
        "DOCKER_INSPECT_RECORD": "owner-token",
    }

    completed = subprocess.run(
        [
            "bash",
            str(CUSTODY_HELPER),
            "stop-owned-with-grace",
            "exact-name",
            "owner-token",
            "30",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 1
    assert "unable to verify" in completed.stderr
    actions = [json.loads(line) for line in action_log.read_text(encoding="utf-8").splitlines()]
    assert [args[0] for args in actions] == ["inspect"]


@pytest.mark.parametrize(
    ("leader_rc", "worker_rc", "existing_csv_schema"),
    [
        (0, 0, None),
        (0, 23, None),
        (17, 23, None),
        (0, 0, "legacy"),
        (0, 0, "unknown"),
    ],
)
def test_multinode_finalizer_publishes_original_status_after_cleanup_failure(
    tmp_path: Path,
    leader_rc: int,
    worker_rc: int,
    existing_csv_schema: str | None,
) -> None:
    script = (
        REPO_CODE
        / "cluster"
        / "scripts"
        / "repro"
        / "run_vllm_serve_multinode_container.sh"
    )
    source = script.read_text(encoding="utf-8")
    tail_start = source.index("\nstop_remote_worker 0") + 1
    tail = source[tail_start:]

    raw_dir = tmp_path / "raw"
    structured_dir = tmp_path / "structured"
    raw_dir.mkdir()
    structured_dir.mkdir()
    result_raw = raw_dir / "bench_result.json"
    result_structured = structured_dir / "bench_result.json"
    leader_lock = structured_dir / "leader-lock.json"
    worker_lock = structured_dir / "worker-lock.json"
    leader_log = raw_dir / "leader.log"
    worker_log = raw_dir / "worker.log"
    server_log = raw_dir / "server.log"
    bench_log = raw_dir / "bench.log"
    summary_json = structured_dir / "summary.json"
    summary_csv = structured_dir / "summary.csv"
    summary_jsonl = structured_dir / "summary.jsonl"
    legacy_csv_fields = [
        "model",
        "tp",
        "isl",
        "osl",
        "concurrency",
        "num_prompts",
        "request_throughput",
        "output_throughput",
        "total_token_throughput",
        "mean_ttft_ms",
        "median_ttft_ms",
        "p99_ttft_ms",
        "mean_tpot_ms",
        "median_tpot_ms",
        "p99_tpot_ms",
        "gpu_util_mean_pct",
        "gpu_util_p95_pct",
        "mem_used_mean_mb",
        "mem_used_max_mb",
        "completed",
        "failed",
        "status",
        "leader_label",
        "worker_label",
        "leader_app_sm_mhz",
        "leader_app_mem_mhz",
        "worker_app_sm_mhz",
        "worker_app_mem_mhz",
        "failure_reason",
    ]
    prior_csv = ""
    if existing_csv_schema == "legacy":
        with summary_csv.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(legacy_csv_fields)
            writer.writerow([f"prior-{field}" for field in legacy_csv_fields])
        prior_csv = summary_csv.read_text(encoding="utf-8")
    elif existing_csv_schema == "unknown":
        prior_csv = "unknown,columns\nkeep,this\n"
        summary_csv.write_text(prior_csv, encoding="utf-8")
    result_raw.write_text('{"request_throughput": 12.5}\n', encoding="utf-8")
    lock_payload = {"returncode": 0, "locks": [{"lock": {"locked": True}}]}
    leader_lock.write_text(json.dumps(lock_payload), encoding="utf-8")
    worker_lock.write_text(json.dumps(lock_payload), encoding="utf-8")
    for log_path in (leader_log, worker_log, server_log, bench_log):
        log_path.write_text("", encoding="utf-8")

    def quoted(path: Path) -> str:
        return shlex.quote(str(path))

    prefix = f"""#!/usr/bin/env bash
set -euo pipefail
FAKE_CLEANUP_RC=1
FAKE_WORKER_RC={worker_rc}
WORKER_STOP_REQUESTED=0
WORKER_CLEANUP_RC=0
stop_remote_worker() {{
  WORKER_STOP_REQUESTED=1
  return "$FAKE_CLEANUP_RC"
}}
wait() {{
  return "$FAKE_WORKER_RC"
}}
WORKER_SSH_PID=99999
SSH_BASE=(false)
WORKER_TARGET=unused
REMOTE_WORKER_LOCK={quoted(tmp_path / 'remote-worker-lock.json')}
LEADER_RC={leader_rc}
RESULT_JSON_RAW={quoted(result_raw)}
RESULT_JSON_STRUCT={quoted(result_structured)}
LEADER_LOCK_META={quoted(leader_lock)}
WORKER_LOCK_META={quoted(worker_lock)}
LEADER_LOG={quoted(leader_log)}
WORKER_LOG={quoted(worker_log)}
SERVER_LOG={quoted(server_log)}
BENCH_LOG={quoted(bench_log)}
SUMMARY_JSON={quoted(summary_json)}
SUMMARY_CSV={quoted(summary_csv)}
SUMMARY_JSONL={quoted(summary_jsonl)}
RUN_ID=fake-run
LEADER_HOST=leader
WORKER_HOST=worker
LEADER_LABEL=leader-label
WORKER_LABEL=worker-label
MODEL=fake-model
TP=2
ISL=16
OSL=8
CONCURRENCY=1
NUM_PROMPTS=1
REQUESTED_IMAGE=fake-image
PINNED_IMAGE=fake-image@sha256:abc
PINNED_DIGEST=sha256:abc
LEADER_IMAGE_ID=leader-image-id
WORKER_IMAGE_ID=worker-image-id
LEADER_IMAGE_REPODIGEST=fake-image@sha256:abc
WORKER_IMAGE_REPODIGEST=fake-image@sha256:abc
"""
    driver = tmp_path / "multinode-finalizer.sh"
    _write_executable(driver, prefix + tail)

    # Homebrew Bash can block while feeding this extracted Python heredoc on
    # macOS. The system Bash runs the same source without that pipe-backed race.
    completed = subprocess.run(
        ["/bin/bash", str(driver)],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 1, completed.stdout + completed.stderr
    if existing_csv_schema == "unknown":
        assert summary_csv.read_text(encoding="utf-8") == prior_csv
        assert "refusing to append" in completed.stderr
        assert not summary_json.exists()
        assert not summary_jsonl.exists()
        return

    payload = json.loads(summary_json.read_text(encoding="utf-8"))
    assert payload["return_codes"] == {
        "leader": leader_rc,
        "worker": worker_rc,
        "worker_cleanup": 1,
    }
    assert payload["status"] == "failed"
    with summary_csv.open(encoding="utf-8", newline="") as stream:
        csv_rows = list(csv.reader(stream))
    if existing_csv_schema == "legacy":
        assert csv_rows[0] == legacy_csv_fields
        assert csv_rows[1] == [f"prior-{field}" for field in legacy_csv_fields]
        appended = dict(zip(csv_rows[0], csv_rows[2], strict=True))
        assert appended["failure_reason"] == "worker cleanup failed with return code 1"
    else:
        assert "worker_cleanup_rc" in csv_rows[0]
        assert len(csv_rows) == 2
        assert len(csv_rows[1]) == len(csv_rows[0])
        appended = dict(zip(csv_rows[0], csv_rows[1], strict=True))
        assert appended["worker_cleanup_rc"] == "1"
        assert appended["failure_reason"] == "worker cleanup failed with return code 1"
    jsonl_payload = json.loads(summary_jsonl.read_text(encoding="utf-8").splitlines()[-1])
    assert jsonl_payload["return_codes"]["worker_cleanup"] == 1


def test_vllm_sweep_handlers_defer_repeated_cleanup_signals() -> None:
    scripts = REPO_CODE / "cluster" / "scripts" / "repro"
    for name in (
        "run_vllm_serve_sweep_container.sh",
        "run_vllm_serve_request_rate_sweep_container.sh",
    ):
        source = (scripts / name).read_text(encoding="utf-8")
        assert "begin_owned_container_signal_cleanup" in source
        assert "trap - TERM HUP INT" not in source
        assert "trap 'on_container_signal 131' QUIT" in source


def _extract_bash_function(source: str, name: str) -> str:
    start = source.index(f"\n{name}() {{") + 1
    end = source.index("\n}\n", start) + 3
    return source[start:end]


@pytest.mark.parametrize(
    ("script_name", "repeated_signal"),
    [
        ("run_vllm_serve_sweep_container.sh", signal.SIGTERM),
        ("run_vllm_serve_sweep_container.sh", signal.SIGHUP),
        ("run_vllm_serve_request_rate_sweep_container.sh", signal.SIGTERM),
        ("run_vllm_serve_request_rate_sweep_container.sh", signal.SIGHUP),
    ],
)
def test_vllm_sweep_handler_finishes_cleanup_after_a_repeated_signal(
    tmp_path: Path,
    script_name: str,
    repeated_signal: signal.Signals,
) -> None:
    source = (
        REPO_CODE / "cluster" / "scripts" / "repro" / script_name
    ).read_text(encoding="utf-8")
    functions = "\n".join(
        _extract_bash_function(source, name)
        for name in ("stop_current_container", "on_container_signal")
    )
    trap_lines = "\n".join(
        line for line in source.splitlines() if line.startswith("trap 'on_container_signal")
    )
    action_log = tmp_path / "actions.log"
    run_block = tmp_path / "run-block.fifo"
    cleanup_ready = tmp_path / "cleanup-ready.fifo"
    cleanup_release = tmp_path / "cleanup-release.fifo"
    for path in (run_block, cleanup_ready, cleanup_release):
        os.mkfifo(path)
    shell = f"""
set -u
source "$CUSTODY_HELPER"
docker_exec() {{
  if [[ "$1" == "inspect" ]]; then
    printf '%s\n' 'container-id|/owned-container|owner-token'
    return 0
  fi
  printf '%s\n' "$*" >> "$ACTION_LOG"
  if [[ "$1" == "kill" ]]; then
    printf '%s\n' cleanup-ready > "$CLEANUP_READY"
    read -r _ < "$CLEANUP_RELEASE"
  fi
  return 0
}}
CURRENT_CONTAINER_NAME=owned-container
CURRENT_CONTAINER_OWNER_TOKEN=owner-token
TAIL_PID=""
POLLER_PID=""
{functions}
{trap_lines}
printf '%s\n' READY
read -r _ < "$RUN_BLOCK"
"""
    process = subprocess.Popen(
        ["bash", "-c", shell],
        env={
            **os.environ,
            "ACTION_LOG": str(action_log),
            "CLEANUP_READY": str(cleanup_ready),
            "CLEANUP_RELEASE": str(cleanup_release),
            "CUSTODY_HELPER": str(CUSTODY_HELPER),
            "RUN_BLOCK": str(run_block),
        },
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
        preexec_fn=reset_child_signals_preexec(),
    )
    try:
        assert process.stdout is not None
        assert process.stdout.readline().strip() == "READY"
        with run_block.open("wb", buffering=0) as run_gate:
            os.kill(process.pid, signal.SIGTERM)
            # The trap may release the initial FIFO before the write.
            with suppress(BrokenPipeError):
                run_gate.write(b"continue\n")
        assert cleanup_ready.read_text(encoding="utf-8").strip() == "cleanup-ready"
        with cleanup_release.open("wb", buffering=0) as cleanup_gate:
            os.kill(process.pid, repeated_signal)
            cleanup_gate.write(b"continue\n")
        stdout, stderr = process.communicate()
    finally:
        if process.poll() is None:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.communicate()

    assert process.returncode == 128 + signal.SIGTERM, (stdout, stderr)
    repeated_name = "TERM" if repeated_signal == signal.SIGTERM else "HUP"
    assert f"deferred repeated {repeated_name}" in stderr
    assert action_log.read_text(encoding="utf-8").splitlines() == [
        "kill --signal TERM container-id",
        "wait container-id",
        "rm container-id",
    ]


def test_direct_container_scripts_route_runs_through_owned_custody() -> None:
    scripts = REPO_CODE / "cluster" / "scripts"
    paths = [
        scripts / "run_cluster_perf_grouped_gemm.sh",
        scripts / "run_cluster_perf_fp4_smoke.sh",
        scripts / "repro" / "run_nvbandwidth_bundle.sh",
        scripts / "repro" / "run_vllm_serve_multinode_container.sh",
    ]

    for path in paths:
        source = path.read_text(encoding="utf-8")
        assert "lib_owned_container_custody.sh" in source, path
        assert "run-owned" in source, path

    for path in paths[:3]:
        source = path.read_text(encoding="utf-8")
        assert '"$container_name" "$container_owner_token" --' in source, path

    multinode = paths[3].read_text(encoding="utf-8")
    assert 'run-owned "$CONTAINER_NAME" "$CONTAINER_OWNER_TOKEN" --' in multinode
    assert '"$LEADER_CONTAINER_NAME" "$LEADER_CONTAINER_OWNER_TOKEN" --' in multinode
    assert "stop-owned-with-grace" in multinode
    assert "'$WORKER_CONTAINER_OWNER_TOKEN' '30'" in multinode
    assert "local cleanup_rc=0" in multinode
    assert 'return "$cleanup_rc"' in multinode

    assert "docker run --rm" not in paths[0].read_text(encoding="utf-8")
    assert "docker run --rm" not in paths[1].read_text(encoding="utf-8")
    assert "docker run --rm" not in paths[2].read_text(encoding="utf-8")
    assert "docker run --rm --name" not in paths[3].read_text(encoding="utf-8")
