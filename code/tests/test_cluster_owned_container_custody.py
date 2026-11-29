from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import stat
import subprocess
import sys

import pytest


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
    printf '%s\n' owned-token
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
        "kill --signal TERM owned-container",
        "wait owned-container",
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
    if [[ "$*" == *".Id"* ]]; then
      printf '%s\n' 'original-id|/exact-name|owner-token'
    else
      printf '%s\n' owner-token
    fi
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
    print(os.environ["DOCKER_OBSERVED_TOKEN"])
    raise SystemExit(0)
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
    printf '%s\n' owned-token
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
    assert actions[-1] == ["stop", "-t", "30", "exact-name"]
    if stop_rc:
        assert "docker stop rc=44" in completed.stderr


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
