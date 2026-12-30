#!/usr/bin/env bash
# scripts/start_all.sh —— 一键拉起 uav tmux 会话的全部机载常驻服务窗口
# 窗口: main (清理 /geometric_controller + 主指令台) / mavros / vins / bridge / web / tfmini_plus
# 仅在落地时准备互斥定位源。前台普通 SSH 中的 fly.sh 才能启动任务。
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=./_common.sh
source "$SCRIPT_DIR/_common.sh"
DEFAULT_PROJ_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

usage() {
    cat <<EOF
用法: $0 [选项]
  --gcs <IP>                    上位机 IP（默认: ${DEFAULT_GCS_IP}）
  --dir <路径>                  项目路径（默认: ${DEFAULT_PROJ_DIR}）
  --mode <模式>                 视觉模式 gate_gcs / gate / aruco（默认: ${DEFAULT_VISION_MODE}）
  --target <目标>               目标类型 reddot / ring / window（默认: ${DEFAULT_TARGET_KIND}）
  --localization <源>           micovio（默认，UART2 921600、视觉主高）或 vins
  --micovio                     等同于 --localization micovio
  --dry-run                     仅预览，不访问 ROS、飞控、tmux 或启动记录
  --fcu <串口>                  飞控串口（默认: ${DEFAULT_FCU_URL}）
  --tfmini-config <路径>        TFmini Plus JSON 配置（默认: <项目路径>/${DEFAULT_TFMINI_CONFIG_REL}）
  --ground-clearance-config <路径>  离地观测 YAML 配置（默认: <项目路径>/${DEFAULT_GROUND_CLEARANCE_REL}）
  --no-tfmini                   跳过 TFmini Plus 节点启动与离地观测参数加载
  -y, --yes                     跳过交互询问，未指定项全部使用默认值
  -h, --help                    显示此帮助
EOF
}

if ! uav_parse_args "$@"; then
    usage
    exit 0
fi

source_name=
dry_run=0
set -- "${UAV_EXTRA_ARGS[@]}"
while (( $# )); do
    case "$1" in
        --micovio|--localization)
            if [[ -n $source_name ]]; then echo "不能重复选择定位" >&2; exit 2; fi
            if [[ $1 == --micovio ]]; then source_name=micovio
            else
                source_name="${2:-}"
                case "$source_name" in vins|micovio) shift ;; *) usage >&2; exit 2 ;; esac
            fi ;;
        --dry-run) dry_run=1; UAV_NONINTERACTIVE=1 ;;
        *) echo "未知选项 $1，启动入口不支持修改飞控参数" >&2; exit 2 ;;
    esac
    shift
done
source_name="${source_name:-micovio}"

echo "================================================================"
echo "  VB09 机载服务一键启动 (tmux session: ${UAV_SESSION})"
echo "  直接回车采用括号内默认值"
echo "================================================================"
uav_prompt_var GCS_IP      "上位机 IP"                        "$DEFAULT_GCS_IP"
uav_prompt_var PROJ_DIR    "项目路径"                         "$DEFAULT_PROJ_DIR"
uav_prompt_var VISION_MODE "视觉模式 (gate_gcs / gate / aruco)" "$DEFAULT_VISION_MODE"
uav_prompt_var TARGET_KIND "目标类型 (reddot / ring / window)"         "$DEFAULT_TARGET_KIND"
PROJ_DIR="$(uav_expand_path "$PROJ_DIR")"
FCU_URL="${FCU_URL:-$DEFAULT_FCU_URL}"
if [ "${DISABLE_TFMINI:-0}" != "1" ]; then
    TFMINI_CONFIG="$(uav_expand_path "${TFMINI_CONFIG:-$PROJ_DIR/$DEFAULT_TFMINI_CONFIG_REL}")"
    if [ -n "${GROUND_CLEARANCE_CONFIG:-}" ]; then
        GROUND_CLEARANCE_CONFIG="$(uav_expand_path "$GROUND_CLEARANCE_CONFIG")"
    elif [ -r "$PROJ_DIR/$DEFAULT_GROUND_CLEARANCE_REL" ]; then
        GROUND_CLEARANCE_CONFIG="$PROJ_DIR/$DEFAULT_GROUND_CLEARANCE_REL"
    fi
fi

case "$TARGET_KIND" in reddot|ring|window) ;; *) usage >&2; exit 2 ;; esac
case "$VISION_MODE" in gate_gcs|gate|aruco) ;; *) usage >&2; exit 2 ;; esac
if [[ $TARGET_KIND == window && $VISION_MODE != gate_gcs ]]; then
    echo "窗户仅允许 gate_gcs" >&2; exit 2
fi
if [[ ! -f "$PROJ_DIR/stage14_mission.py" || ! "$PROJ_DIR/scripts/start_all.sh" -ef "$SCRIPT_DIR/start_all.sh" ]]; then
    echo "请从所选项目目录运行同版 scripts/start_all.sh" >&2; exit 2
fi
export GCS_IP PROJ_DIR VISION_MODE TARGET_KIND FCU_URL
export UAV_NONINTERACTIVE=1

echo "----------------------------------------------------------------"
echo "  上位机 IP: ${GCS_IP}"
echo "  项目路径:  ${PROJ_DIR}"
echo "  定位来源:  $source_name（不修改飞控参数）"
echo "  视觉链路:  ${VISION_MODE}  (target=${TARGET_KIND})"
if [ "${DISABLE_TFMINI:-0}" != "1" ]; then
    echo "  测距节点:  ${TFMINI_CONFIG}"
    if [ -n "${GROUND_CLEARANCE_CONFIG:-}" ]; then
        echo "  离地配置:  ${GROUND_CLEARANCE_CONFIG}"
    fi
else
    echo "  测距节点:  已禁用 (--no-tfmini)"
fi
echo "----------------------------------------------------------------"

if (( dry_run )); then
    if [[ $source_name == micovio ]]; then
        "$SCRIPT_DIR/start_micovio.sh" --dry-run || exit $?
    else
        echo "[预览] 单源核验后复用 VINS 或启动 stereo120.launch"
    fi
    "$SCRIPT_DIR/start_bridge.sh" --dry-run || exit $?
    echo "[预览] 启动后台网页，飞行仍由普通 SSH 执行 ~/fly.sh"
    exit 0
fi
uav_require_tmux
mkdir -p "$HOME/.cache" || exit 1
exec 8>"$HOME/.cache/uav-start-all.lock" || exit 1
flock -n 8 || { echo "另一个启动入口正在执行" >&2; exit 1; }
# 后台 tmux 不应继承启动锁。
"$SCRIPT_DIR/start_mavros.sh" 8>&- || exit $?

# 2. 等待 ROS master 在线后再起 vins / main / bridge / web / tfmini_plus
uav_wait_ros_master 15 || exit 1

# 3. 不接受未知旧图传/同名旧版后台，避免从另一份仓库启动飞行。
for win in web bridge; do
    if uav_window_exists "$win"; then
        cwd="$(tmux display-message -p -t "$UAV_SESSION:$win" '#{pane_current_path}')"
        if [[ ! "$cwd" -ef "$PROJ_DIR" ]]; then
            echo "已有 $win 窗口使用其他工作区，请落地上锁后关闭旧后台" >&2
            exit 1
        fi
    fi
done
"$SCRIPT_DIR/start_bridge.sh" --check-existing || exit $?
# 记录仅证明成功选择的来源。真实定位须在任务中再预检。
record_source() {
    local tmp
    tmp="$(mktemp "$HOME/.uav_localization.XXXXXX")" || return 1
    printf '%s\n' "$1" >"$tmp" && mv -fT "$tmp" "$HOME/.uav_localization"
}
nodes="$(timeout 5 rosnode list)" || exit 1
if grep -Fxq /flight_ctrl <<<"$nodes"; then
    echo "飞行任务尚未退出，保留当前定位源" >&2
    exit 1
fi
record_source pending || exit 1
if [[ $source_name == micovio ]]; then
    "$SCRIPT_DIR/start_micovio.sh" 8>&- || exit $?
    if ! uav_window_exists main; then uav_launch_window main "$PROJ_DIR" 8>&- || exit 1; fi
else
    "$SCRIPT_DIR/start_vins.sh" 8>&- || exit $?
    "$SCRIPT_DIR/start_main.sh" 8>&- || exit $?
    nodes="$(timeout 5 rosnode list)" || exit 1
    if grep -Fxq /geometric_controller <<<"$nodes"; then
        echo "原厂控制器仍在运行，停止准备，请先在地面核对发布者" >&2
        exit 1
    fi
fi
record_source "$source_name" || exit 1
exec 8>&-

# 5. 启动图传桥与网页监控
"$SCRIPT_DIR/start_bridge.sh" || exit $?
if [ "${DISABLE_TFMINI:-0}" = "1" ]; then
    "$SCRIPT_DIR/start_web.sh" --no-tfmini || exit $?
else
    TFMINI_ARGS=(--dir "$PROJ_DIR" --tfmini-config "$TFMINI_CONFIG")
    if [ -n "${GROUND_CLEARANCE_CONFIG:-}" ]; then
        TFMINI_ARGS+=(--ground-clearance-config "$GROUND_CLEARANCE_CONFIG")
    fi
    "$SCRIPT_DIR/start_web.sh" "${TFMINI_ARGS[@]}" || exit $?

    # 6. 启动 TFmini Plus 测距节点并加载离地观测配置
    bash "$SCRIPT_DIR/start_tfmini_plus.sh" "${TFMINI_ARGS[@]}" || exit $?
fi

# 默认聚焦到 main 窗口
if uav_window_exists "main"; then
    tmux select-window -t "${UAV_SESSION}:main" 2>/dev/null || true
fi

echo "================================================================"
echo "  全部窗口检查/启动完成。当前窗口列表:"
tmux list-windows -t "$UAV_SESSION" -F '    #I: #W' 2>/dev/null || true
echo ""
echo "  进入会话:   tmux attach -t ${UAV_SESSION}   (Ctrl+b w 切换窗口)"
echo "  重启定位:   请使用 scripts 入口，禁止直接重跑旧 roslaunch"
echo "  控制终端:   ssh -o ExitOnForwardFailure=yes -L 8080:127.0.0.1:8080 -L 5568:127.0.0.1:5568 visbot@192.168.2.20"
if [ "$TARGET_KIND" = window ]; then
    echo "  地面检测:   python gcs_gate.py --target window --mode 2 --window-stage /path/to/inspection.py"
elif [ "$VISION_MODE" = "gate_gcs" ]; then
    echo "  地面预览:   python gcs_gate.py --drone 192.168.2.20 --target ${TARGET_KIND} --mode 1"
    echo "  实机检测:   核对目标后改用 --mode 2，允许飞行任务使用结果"
fi
echo "  ★ 网页生成后在原普通 SSH 终端执行 ~/fly.sh。不要在 tmux 里实飞！"
echo "================================================================"
