#!/usr/bin/env bash
# Source this file to prepare ROS and define the sb/gui commands.

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  printf 'Run this in your current shell: source %q\n' "$0" >&2
  exit 2
fi

_CONSTRUCT_ROBOT_ENV_WORKSPACE="$(
  builtin cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P
)" || return 1
_CONSTRUCT_ROBOT_ENV_MODELS="${HOME}/.local/share/construct_robot_ros2/hongik_v5_models"

_construct_robot_load_environment() {
  local setup_file
  local -a setup_files=(
    /opt/ros/humble/setup.bash
    "${_CONSTRUCT_ROBOT_ENV_WORKSPACE}/install/local_setup.bash"
    "${_CONSTRUCT_ROBOT_ENV_MODELS}/local_setup.bash"
  )
  # Check the entire stack before altering the caller's environment.
  for setup_file in "${setup_files[@]}"; do
    if [[ ! -r "$setup_file" ]]; then
      printf 'Missing ROS environment file: %s\n' "$setup_file" >&2
      return 1
    fi
  done
  for setup_file in "${setup_files[@]}"; do
    source "$setup_file" || return $?
  done
}

_construct_robot_load_environment || return $?

# Replace aliases from older shell setup, including the backgrounded sb alias.
unalias sb gui 2>/dev/null || true

sb() {
  _construct_robot_load_environment
}

gui() {
  _construct_robot_load_environment || return $?
  command ros2 launch construct_robot weld_action_gui.launch.py "$@"
}
