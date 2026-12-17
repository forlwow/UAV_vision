#!/usr/bin/env bash
# scripts/start_main.sh —— 在 tmux session "uav" 的 "main" 主窗口清理「抢设定点」的规划/控制栈并保留交互终端
#   清理: ego_planner / traj_server / waypoint_generator / odom_visualization /
#         geometric_controller / gimbal_controller（及其 roslaunch）
#   保留: VINS / stereo_cam / mavros / 图传桥 / TFmini（这些不能停）
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=./_common.sh
source "$SCRIPT_DIR/_common.sh"

usage() {
    echo "用法: $0 [--dir <项目路径>] [-y]"
    echo "  默认项目路径: ${DEFAULT_PROJ_DIR}"
}

if ! uav_parse_args "$@"; then
    usage
    exit 0
fi

set +u          # ROS setup.bash 里有未定义变量，set -u 下会炸
uav_source_ros
set -u

# 清理"抢设定点"的规划/控制栈（保留 VINS ✓）。
# 这些进程会发 /mavros/setpoint_raw/local 抢设定点，并占用 CPU（ego_planner ~10%）；
# 起飞前必须停。飞完若要给别的演示用，再 roslaunch 回来：
#   roslaunch ego_planner visquad.launch &
#   roslaunch geometric_controller captain.launch &
#   roslaunch gimbal_controller gimbal_controller.launch &
# 放在窗口存在检查之前：窗口已存在时也要执行清理（幂等）。
# 这些进程开机时可能是 root 起的（visbot 直接 pkill 会 "Operation not permitted"）→ 先 pgrep 取 PID 再 sudo -n kill。
# 不用 pkill -f：sudo 的父进程命令行带着 pattern 会自匹配、误报"已清理"。
for pat in "roslaunch ego_planner" "roslaunch geometric_controller" "roslaunch gimbal_controller" \
           "ego_planner_node" "traj_server" "waypoint_generator" "odom_visualization" \
           "geometric_controller_node" "gimbal_controller_node"; do
    pids=$(pgrep -f "$pat" | tr '\n' ' ')
    if [ -n "${pids// /}" ]; then
        if sudo -n kill -TERM $pids 2>/dev/null || kill -TERM $pids 2>/dev/null; then
            echo "[main] 已清理: $pat (PID $pids)"
        fi
    fi
done

if uav_window_exists "main"; then
    echo "[uav] 窗口 'main' 已存在（session: ${UAV_SESSION}），不做任何操作。"
    exit 0
fi

uav_prompt_var PROJ_DIR "项目路径" "$DEFAULT_PROJ_DIR"
PROJ_DIR="$(uav_expand_path "$PROJ_DIR")"
uav_launch_window "main" "$PROJ_DIR" || true