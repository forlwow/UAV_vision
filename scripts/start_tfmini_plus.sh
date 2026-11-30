#!/usr/bin/env bash
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=./_common.sh
source "$SCRIPT_DIR/_common.sh"

if ! uav_parse_args "$@"; then
    echo "用法: $0 --tfmini-config <JSON> [--dir <项目路径>]"
    exit 0
fi
if [ -z "${TFMINI_CONFIG:-}" ]; then
    echo "[uav] --tfmini-config 需要配置文件路径" >&2
    exit 2
fi

PROJ_DIR="$(uav_expand_path "${PROJ_DIR:-$SCRIPT_DIR/..}")"
TFMINI_CONFIG="$(uav_expand_path "$TFMINI_CONFIG")"
if [ ! -r "$TFMINI_CONFIG" ] || [ ! -f "$PROJ_DIR/tfmini_plus_node.py" ]; then
    echo "[uav] 找不到 TFmini Plus 配置文件或节点入口，请检查路径" >&2
    exit 2
fi
CONFIG_DIR="$(cd -- "$(dirname -- "$TFMINI_CONFIG")" && pwd)" || exit 2
TFMINI_CONFIG="$CONFIG_DIR/$(basename -- "$TFMINI_CONFIG")"
python3 "$PROJ_DIR/tfmini_plus_node.py" --config "$TFMINI_CONFIG" --check-config >/dev/null || exit $?

ROS_ENV="$(uav_ros_env_snippet)"
CMD="${ROS_ENV}; cd $(printf '%q' "$PROJ_DIR") && python3 tfmini_plus_node.py --config $(printf '%q' "$TFMINI_CONFIG")"
uav_launch_window "tfmini_plus" "$PROJ_DIR" "$CMD"
