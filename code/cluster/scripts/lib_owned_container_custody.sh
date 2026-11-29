#!/usr/bin/env bash

owned_container_matches_token() {
  local container_name="${1:-}"
  local owner_token="${2:-}"
  local observed_token
  if [[ -z "$container_name" || -z "$owner_token" ]]; then
    return 1
  fi
  observed_token="$(
    docker_exec inspect \
      --format '{{ index .Config.Labels "ai.performance.wrapper-owner" }}' \
      "$container_name" 2>/dev/null
  )" || return 1
  [[ "$observed_token" == "$owner_token" ]]
}

stop_owned_container_and_wait() {
  local container_name="${1:-}"
  local owner_token="${2:-}"
  if ! owned_container_matches_token "$container_name" "$owner_token"; then
    return 0
  fi

  docker_exec kill --signal TERM "$container_name" >/dev/null 2>&1 || true
  docker_exec wait "$container_name" >/dev/null 2>&1 || true
  docker_exec rm "$container_name" >/dev/null 2>&1 || true
}
