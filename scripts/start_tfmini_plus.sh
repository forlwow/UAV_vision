#!/usr/bin/env bash
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=./_common.sh
source "$SCRIPT_DIR/_common.sh"

if ! uav_parse_args "$@"; then
    echo "用法: $0 [--tfmini-config <JSON>] [--ground-clearance-config <YAML>] [--dir <项目路径>]"
    echo "  默认测距配置: <项目路径>/${DEFAULT_TFMINI_CONFIG_REL}"
    echo "  默认离地配置: <项目路径>/${DEFAULT_GROUND_CLEARANCE_REL}"
    exit 0
fi

PROJ_DIR="$(uav_expand_path "${PROJ_DIR:-$SCRIPT_DIR/..}")"
TFMINI_CONFIG="$(uav_expand_path "${TFMINI_CONFIG:-$PROJ_DIR/$DEFAULT_TFMINI_CONFIG_REL}")"
if [ ! -r "$TFMINI_CONFIG" ] || [ ! -f "$PROJ_DIR/tfmini_plus_node.py" ]; then
    echo "[uav] 找不到 TFmini Plus 配置文件或节点入口，请检查路径: ${TFMINI_CONFIG}" >&2
    exit 2
fi
CONFIG_DIR="$(cd -- "$(dirname -- "$TFMINI_CONFIG")" && pwd)" || exit 2
TFMINI_CONFIG="$CONFIG_DIR/$(basename -- "$TFMINI_CONFIG")"
python3 "$PROJ_DIR/tfmini_plus_node.py" --config "$TFMINI_CONFIG" --check-config >/dev/null || exit $?

GC_CONFIG=""
if [ -n "${GROUND_CLEARANCE_CONFIG:-}" ]; then
    GC_CONFIG="$(uav_expand_path "$GROUND_CLEARANCE_CONFIG")"
    if [ ! -r "$GC_CONFIG" ]; then
        echo "[uav] 找不到离地观测配置文件，请检查路径: ${GC_CONFIG}" >&2
        exit 2
    fi
elif [ -r "$PROJ_DIR/$DEFAULT_GROUND_CLEARANCE_REL" ]; then
    GC_CONFIG="$PROJ_DIR/$DEFAULT_GROUND_CLEARANCE_REL"
fi

if [ -n "$GC_CONFIG" ]; then
    GC_DIR="$(cd -- "$(dirname -- "$GC_CONFIG")" && pwd)" || exit 2
    GC_CONFIG="$GC_DIR/$(basename -- "$GC_CONFIG")"
    uav_source_ros
    if command -v rosparam >/dev/null 2>&1; then
        if rosparam load "$GC_CONFIG" /flight_ctrl/ground_clearance 2>/dev/null; then
            echo "[uav] 已加载离地观测配置到 /flight_ctrl/ground_clearance: ${GC_CONFIG}"
        else
            echo "[uav] 警告: 暂未加载 /flight_ctrl/ground_clearance（ROS master 未就绪？将在窗口内重试）" >&2
        fi
    fi
fi

if uav_window_exists "tfmini_plus"; then
    echo "[uav] 窗口 'tfmini_plus' 已存在（session: ${UAV_SESSION}），不做任何操作。"
    exit 0
fi

PROJ_ABS="$(cd -- "$PROJ_DIR" && pwd)" || PROJ_ABS="$PROJ_DIR"
TFMINI_DISP="$(uav_display_path "$PROJ_ABS" "$TFMINI_CONFIG")"
RUN_CMD="python3 tfmini_plus_node.py --config $(printf '%q' "$TFMINI_DISP")"
if [ -n "$GC_CONFIG" ]; then
    GC_DISP="$(uav_display_path "$PROJ_ABS" "$GC_CONFIG")"
    LOAD_CMD="rosparam load $(printf '%q' "$GC_DISP") /flight_ctrl/ground_clearance"
    uav_launch_window "tfmini_plus" "$PROJ_DIR" "$LOAD_CMD" "$RUN_CMD" || true
else
    uav_launch_window "tfmini_plus" "$PROJ_DIR" "$RUN_CMD" || true
fi
