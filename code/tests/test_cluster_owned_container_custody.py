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
    raise SystemExit(int(os.environ.get("DOCKER_KILL_RC", "0")))
if command == "wait":
    raise SystemExit(int(os.environ.get("DOCKER_WAIT_RC", "0")))
if command == "rm":
    raise SystemExit(int(os.environ.get("DOCKER_RM_RC", "0")))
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

    assert "docker run --rm" not in paths[0].read_text(encoding="utf-8")
    assert "docker run --rm" not in paths[1].read_text(encoding="utf-8")
    assert "docker run --rm" not in paths[2].read_text(encoding="utf-8")
    assert "docker run --rm --name" not in paths[3].read_text(encoding="utf-8")
