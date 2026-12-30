#!/usr/bin/env bash
# scripts/start_vins.sh —— 在 tmux session "uav" 的 "vins" 窗口启动 VINS_Fusion (stereo120.launch)
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=./_common.sh
source "$SCRIPT_DIR/_common.sh"

usage() {
    echo "用法: $0 [-y]"
}

if ! uav_parse_args "$@"; then
    usage
    exit 0
fi
if (( ${#UAV_EXTRA_ARGS[@]} )); then usage >&2; exit 2; fi

uav_source_ros || exit 1
uav_lock_localization || exit 1
python3 -Bu "$SCRIPT_DIR/micovio.py" --vins-guard || exit $?
nodes="$(timeout 5 rosnode list)" || exit 1
if grep -Fxq /vins_estimator <<<"$nodes"; then
    echo "[uav] 已有 VINS 节点，保留现有实例。"
    exit 0
fi
if uav_window_exists vins; then
    echo "[uav] 已有 vins 窗口但没有节点，请核对旧窗口及双目输入。" >&2
    exit 1
fi

CMD="roslaunch vins stereo120.launch"

uav_launch_window "vins" "$HOME" "$CMD" 9>&-
