#!/usr/bin/env bash

_OWNED_CONTAINER_INSPECT_RC=0
_OWNED_CONTAINER_LIST_RC=0

owned_container_match_status() {
  local container_name="${1:-}"
  local owner_token="${2:-}"
  local listed_names=""
  local observed_token
  if [[ -z "$container_name" || -z "$owner_token" ]]; then
    return 1
  fi
  if observed_token="$(
    docker_exec inspect \
      --format '{{ index .Config.Labels "ai.performance.wrapper-owner" }}' \
      "$container_name" 2>/dev/null
  )"; then
    _OWNED_CONTAINER_INSPECT_RC=0
  else
    _OWNED_CONTAINER_INSPECT_RC=$?
    if listed_names="$(docker_exec ps -a \
      --filter "name=^/${container_name}$" \
      --format '{{.Names}}' 2>/dev/null)"; then
      _OWNED_CONTAINER_LIST_RC=0
      if [[ -z "$listed_names" ]]; then
        return 1
      fi
      return 2
    else
      _OWNED_CONTAINER_LIST_RC=$?
      return 2
    fi
  fi
  [[ "$observed_token" == "$owner_token" ]]
}

owned_container_matches_token() {
  if owned_container_match_status "$1" "$2"; then
    return 0
  fi
  return 1
}

report_owned_container_verification_failure() {
  local container_name="$1"
  echo "ERROR: unable to verify the owner label for Docker container '${container_name}' (docker inspect rc=${_OWNED_CONTAINER_INSPECT_RC}, docker ps rc=${_OWNED_CONTAINER_LIST_RC})." >&2
}

stop_owned_container_and_wait() {
  local container_name="${1:-}"
  local owner_token="${2:-}"
  local action_rc=0
  local cleanup_rc=0
  local match_rc=0
  if owned_container_match_status "$container_name" "$owner_token"; then
    match_rc=0
  else
    match_rc=$?
    if [[ "$match_rc" -eq 2 ]]; then
      report_owned_container_verification_failure "$container_name"
      return 1
    fi
    return 0
  fi

  if docker_exec kill --signal TERM "$container_name" >/dev/null; then
    :
  else
    action_rc=$?
    cleanup_rc=1
    echo "ERROR: failed to signal owned Docker container '${container_name}' (docker kill rc=${action_rc})." >&2
  fi

  if owned_container_match_status "$container_name" "$owner_token"; then
    if docker_exec wait "$container_name" >/dev/null; then
      :
    else
      action_rc=$?
      cleanup_rc=1
      echo "ERROR: failed to wait for owned Docker container '${container_name}' (docker wait rc=${action_rc})." >&2
    fi
  else
    match_rc=$?
    if [[ "$match_rc" -eq 2 ]]; then
      report_owned_container_verification_failure "$container_name"
      cleanup_rc=1
    fi
  fi

  if owned_container_match_status "$container_name" "$owner_token"; then
    if docker_exec rm "$container_name" >/dev/null; then
      :
    else
      action_rc=$?
      cleanup_rc=1
      echo "ERROR: failed to remove owned Docker container '${container_name}' (docker rm rc=${action_rc})." >&2
    fi
  else
    match_rc=$?
    if [[ "$match_rc" -eq 2 ]]; then
      report_owned_container_verification_failure "$container_name"
      cleanup_rc=1
    fi
  fi

  return "$cleanup_rc"
}

_OWNED_CONTAINER_ACTIVE_NAME=""
_OWNED_CONTAINER_ACTIVE_TOKEN=""

_owned_container_signal_exit() {
  local exit_code="$1"
  local cleanup_rc=0
  trap - TERM HUP INT QUIT
  set +e
  stop_owned_container_and_wait \
    "$_OWNED_CONTAINER_ACTIVE_NAME" \
    "$_OWNED_CONTAINER_ACTIVE_TOKEN"
  cleanup_rc=$?
  if [[ "$cleanup_rc" -ne 0 ]]; then
    echo "ERROR: owned Docker container cleanup failed while preserving signal exit code ${exit_code}." >&2
  fi
  exit "$exit_code"
}

run_owned_container() {
  local container_name="${1:-}"
  local owner_token="${2:-}"
  local run_rc=0
  local cleanup_rc=0
  shift 2 || true

  if [[ -z "$container_name" || -z "$owner_token" || "$#" -eq 0 ]]; then
    echo "ERROR: run-owned requires a container name, owner token and Docker run arguments." >&2
    return 2
  fi

  _OWNED_CONTAINER_ACTIVE_NAME="$container_name"
  _OWNED_CONTAINER_ACTIVE_TOKEN="$owner_token"
  trap '_owned_container_signal_exit 143' TERM
  trap '_owned_container_signal_exit 129' HUP
  trap '_owned_container_signal_exit 130' INT
  trap '_owned_container_signal_exit 131' QUIT

  if docker_exec run --rm \
    --name "$container_name" \
    --label "ai.performance.wrapper-owner=${owner_token}" \
    "$@"; then
    run_rc=0
  else
    run_rc=$?
  fi

  trap - TERM HUP INT QUIT
  if [[ "$run_rc" -ne 0 ]]; then
    stop_owned_container_and_wait "$container_name" "$owner_token"
    cleanup_rc=$?
    if [[ "$cleanup_rc" -ne 0 ]]; then
      echo "ERROR: owned Docker container cleanup failed after docker run rc=${run_rc}." >&2
    fi
  fi
  _OWNED_CONTAINER_ACTIVE_NAME=""
  _OWNED_CONTAINER_ACTIVE_TOKEN=""
  return "$run_rc"
}

exec_owned_container() {
  local container_name="${1:-}"
  local owner_token="${2:-}"
  shift 2 || true

  if [[ -z "$container_name" || -z "$owner_token" || "$#" -eq 0 ]]; then
    echo "ERROR: exec-owned requires a container name, owner token and command." >&2
    return 2
  fi
  if ! owned_container_matches_token "$container_name" "$owner_token"; then
    echo "ERROR: refusing to exec in Docker container '${container_name}' because its owner label does not match." >&2
    return 3
  fi
  docker_exec exec "$container_name" "$@"
}

_owned_container_cli_usage() {
  echo "Usage: $0 run-owned <name> <owner-token> -- <docker-run-args...>" >&2
  echo "       $0 stop-owned <name> <owner-token>" >&2
  echo "       $0 exec-owned <name> <owner-token> -- <command...>" >&2
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  docker_exec() {
    docker "$@"
  }

  action="${1:-}"
  case "$action" in
    run-owned)
      if [[ "$#" -lt 5 || "${4:-}" != "--" ]]; then
        _owned_container_cli_usage
        exit 2
      fi
      container_name="$2"
      owner_token="$3"
      shift 4
      run_owned_container "$container_name" "$owner_token" "$@"
      exit $?
      ;;
    stop-owned)
      if [[ "$#" -ne 3 ]]; then
        _owned_container_cli_usage
        exit 2
      fi
      stop_owned_container_and_wait "$2" "$3"
      exit $?
      ;;
    exec-owned)
      if [[ "$#" -lt 5 || "${4:-}" != "--" ]]; then
        _owned_container_cli_usage
        exit 2
      fi
      container_name="$2"
      owner_token="$3"
      shift 4
      exec_owned_container "$container_name" "$owner_token" "$@"
      exit $?
      ;;
    *)
      _owned_container_cli_usage
      exit 2
      ;;
  esac
fi
