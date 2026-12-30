#!/usr/bin/env bash
# scripts/start_mavros.sh —— 在 tmux session "uav" 的 "mavros" 窗口启动 MAVROS
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=./_common.sh
source "$SCRIPT_DIR/_common.sh"

usage() {
    echo "用法: $0 [--gcs <上位机IP>] [--fcu <串口>] [-y]"
    echo "  默认上位机 IP: ${DEFAULT_GCS_IP}，串口: ${DEFAULT_FCU_URL}"
}

if ! uav_parse_args "$@"; then
    usage
    exit 0
fi
if (( ${#UAV_EXTRA_ARGS[@]} )); then usage >&2; exit 2; fi

uav_prompt_var GCS_IP "上位机 IP (QGC / 地面站)" "$DEFAULT_GCS_IP"
FCU_URL="${FCU_URL:-$DEFAULT_FCU_URL}"

uav_source_ros || exit 1
if nodes="$(timeout 5 rosnode list 2>/dev/null)" && grep -Fxq /mavros <<<"$nodes"; then
    actual="$(timeout 5 rosparam get /mavros/fcu_url)" || exit 1
    if [[ $actual != "$FCU_URL" ]]; then
        echo "[uav] MAVROS 已使用 $actual，和指定的 $FCU_URL 不符，停止。" >&2
        exit 1
    fi
    echo "[uav] 复用 MAVROS $actual，不覆盖原有 gcs_url=$(timeout 5 rosparam get /mavros/gcs_url)"
    exit 0
fi
if uav_window_exists mavros || pgrep -x mavros_node >/dev/null ||
        [[ $(systemctl is-active visquad.service 2>/dev/null) == activating ]]; then
    echo "[uav] 已有 MAVROS 窗口或进程但节点未就绪，请先检查，避免重复打开串口。" >&2
    exit 1
fi

printf -v CMD 'roslaunch mavros px4_visquad.launch fcu_url:=%q gcs_url:=udp://@%q:14550' "$FCU_URL" "$GCS_IP"

uav_launch_window "mavros" "$HOME" "$CMD"
