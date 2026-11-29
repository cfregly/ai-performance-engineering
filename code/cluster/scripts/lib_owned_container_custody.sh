#!/usr/bin/env bash

_OWNED_CONTAINER_INSPECT_RC=0
_OWNED_CONTAINER_LIST_RC=0
_OWNED_CONTAINER_MATCHED_ID=""
_OWNED_CONTAINER_SIGNAL_CLEANUP=0

owned_container_docker_exec() {
  if [[ "$_OWNED_CONTAINER_SIGNAL_CLEANUP" -eq 1 ]]; then
    (
      trap '' TERM HUP INT QUIT
      docker_exec "$@"
    )
    return $?
  fi
  docker_exec "$@"
}

owned_container_match_status() {
  local lookup_ref="${1:-}"
  local owner_token="${2:-}"
  local expected_name="${3:-${1:-}}"
  local listed_names=""
  local observed_id=""
  local observed_identity=""
  local observed_name=""
  local observed_token=""
  _OWNED_CONTAINER_INSPECT_RC=0
  _OWNED_CONTAINER_LIST_RC=0
  _OWNED_CONTAINER_MATCHED_ID=""
  if [[ -z "$lookup_ref" || -z "$owner_token" || -z "$expected_name" ]]; then
    return 1
  fi
  if observed_identity="$(owned_container_docker_exec inspect --format '{{.Id}}|{{.Name}}|{{ index .Config.Labels "ai.performance.wrapper-owner" }}' "$lookup_ref" 2>/dev/null)"; then
    _OWNED_CONTAINER_INSPECT_RC=0
    IFS='|' read -r observed_id observed_name observed_token <<<"$observed_identity"
    if [[ -z "$observed_id" || -z "$observed_name" ]]; then
      return 2
    fi
    if [[ "$observed_name" != "/${expected_name#/}" ]]; then
      return 1
    fi
    _OWNED_CONTAINER_MATCHED_ID="$observed_id"
  else
    _OWNED_CONTAINER_INSPECT_RC=$?
    if listed_names="$(owned_container_docker_exec ps -a --filter "name=^/${expected_name#/}$" --format '{{.Names}}' 2>/dev/null)"; then
      _OWNED_CONTAINER_LIST_RC=0
      if [[ -z "$listed_names" ]]; then
        return 3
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

report_owned_container_already_gone() {
  local container_name="$1"
  echo "INFO: owned Docker container '${container_name}' is already gone." >&2
}

stop_owned_container_and_wait() {
  local container_name="${1:-}"
  local owner_token="${2:-}"
  local action_rc=0
  local cleanup_rc=0
  local container_id=""
  local match_rc=0
  if owned_container_match_status "$container_name" "$owner_token"; then
    match_rc=0
  else
    match_rc=$?
    if [[ "$match_rc" -eq 2 ]]; then
      report_owned_container_verification_failure "$container_name"
      return 1
    fi
    if [[ "$match_rc" -eq 3 ]]; then
      report_owned_container_already_gone "$container_name"
    fi
    return 0
  fi
  container_id="$_OWNED_CONTAINER_MATCHED_ID"

  if owned_container_docker_exec kill --signal TERM "$container_id" >/dev/null; then
    :
  else
    action_rc=$?
    cleanup_rc=1
    echo "ERROR: failed to signal owned Docker container '${container_name}' (docker kill rc=${action_rc})." >&2
  fi

  if owned_container_match_status "$container_id" "$owner_token" "$container_name"; then
    if owned_container_docker_exec wait "$container_id" >/dev/null; then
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

  if owned_container_match_status "$container_id" "$owner_token" "$container_name"; then
    if owned_container_docker_exec rm "$container_id" >/dev/null; then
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

_owned_container_defer_repeat_signal() {
  local signal_name="$1"
  echo "INFO: deferred repeated ${signal_name} while finishing owned Docker container cleanup." >&2
}

begin_owned_container_signal_cleanup() {
  trap '' PIPE
  trap '_owned_container_defer_repeat_signal TERM' TERM
  trap '_owned_container_defer_repeat_signal HUP' HUP
  trap '_owned_container_defer_repeat_signal INT' INT
  trap '_owned_container_defer_repeat_signal QUIT' QUIT
  _OWNED_CONTAINER_SIGNAL_CLEANUP=1
}

_owned_container_signal_exit() {
  local exit_code="$1"
  local cleanup_rc=0
  begin_owned_container_signal_cleanup
  set +e
  if stop_owned_container_and_wait \
    "$_OWNED_CONTAINER_ACTIVE_NAME" \
    "$_OWNED_CONTAINER_ACTIVE_TOKEN"; then
    cleanup_rc=0
  else
    cleanup_rc=$?
  fi
  _OWNED_CONTAINER_SIGNAL_CLEANUP=0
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

  if owned_container_docker_exec run --rm \
    --name "$container_name" \
    --label "ai.performance.wrapper-owner=${owner_token}" \
    "$@"; then
    run_rc=0
  else
    run_rc=$?
  fi

  trap - TERM HUP INT QUIT
  if [[ "$run_rc" -ne 0 ]]; then
    if stop_owned_container_and_wait "$container_name" "$owner_token"; then
      cleanup_rc=0
    else
      cleanup_rc=$?
    fi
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
  local match_rc=0
  if owned_container_match_status "$container_name" "$owner_token"; then
    :
  else
    match_rc=$?
    if [[ "$match_rc" -eq 2 ]]; then
      report_owned_container_verification_failure "$container_name"
      return 1
    fi
    if [[ "$match_rc" -eq 3 ]]; then
      report_owned_container_already_gone "$container_name"
      return 0
    fi
    echo "ERROR: refusing to exec in Docker container '${container_name}' because its owner label does not match." >&2
    return 3
  fi
  owned_container_docker_exec exec "$_OWNED_CONTAINER_MATCHED_ID" "$@"
}

stop_owned_container_with_grace() {
  local container_name="${1:-}"
  local owner_token="${2:-}"
  local grace_seconds="${3:-}"
  local action_rc=0
  local container_id=""
  local match_rc=0

  if [[ -z "$container_name" || -z "$owner_token" || ! "$grace_seconds" =~ ^[0-9]+$ ]]; then
    echo "ERROR: stop-owned-with-grace requires a name, owner token and nonnegative grace seconds." >&2
    return 2
  fi
  if owned_container_match_status "$container_name" "$owner_token"; then
    :
  else
    match_rc=$?
    if [[ "$match_rc" -eq 2 ]]; then
      report_owned_container_verification_failure "$container_name"
      return 1
    fi
    if [[ "$match_rc" -eq 3 ]]; then
      report_owned_container_already_gone "$container_name"
      return 0
    fi
    echo "ERROR: refusing to stop Docker container '${container_name}' because its owner label does not match." >&2
    return 3
  fi
  container_id="$_OWNED_CONTAINER_MATCHED_ID"
  if owned_container_docker_exec stop \
    -t "$grace_seconds" \
    "$container_id" >/dev/null; then
    return 0
  else
    action_rc=$?
  fi
  if owned_container_match_status "$container_id" "$owner_token" "$container_name"; then
    :
  else
    match_rc=$?
    if [[ "$match_rc" -eq 3 ]]; then
      report_owned_container_already_gone "$container_name"
      return 0
    fi
    if [[ "$match_rc" -eq 2 ]]; then
      report_owned_container_verification_failure "$container_name"
    fi
  fi
  echo "ERROR: failed to stop owned Docker container '${container_name}' (docker stop rc=${action_rc})." >&2
  return 1
}

_owned_container_cli_usage() {
  echo "Usage: $0 run-owned <name> <owner-token> -- <docker-run-args...>" >&2
  echo "       $0 stop-owned <name> <owner-token>" >&2
  echo "       $0 stop-owned-with-grace <name> <owner-token> <seconds>" >&2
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
    stop-owned-with-grace)
      if [[ "$#" -ne 4 ]]; then
        _owned_container_cli_usage
        exit 2
      fi
      stop_owned_container_with_grace "$2" "$3" "$4"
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
