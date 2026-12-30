#!/usr/bin/env bash
# scripts/start_bridge.sh —— 在 tmux session "uav" 的 "bridge" 窗口启动视觉图传桥 (run_vision.py)
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=./_common.sh
source "$SCRIPT_DIR/_common.sh"

usage() {
    echo "用法: $0 [--gcs <上位机IP>] [--dir <项目路径>] [--mode <gate_gcs|gate|aruco>] [--target <reddot|ring|window>] [-y] [透传参数...]"
    echo "  默认上位机 IP: ${DEFAULT_GCS_IP}"
    echo "  默认项目路径:  ${DEFAULT_PROJ_DIR}"
    echo "  默认模式/目标: ${DEFAULT_VISION_MODE} / ${DEFAULT_TARGET_KIND}"
}

if ! uav_parse_args "$@"; then
    usage
    exit 0
fi

uav_prompt_var GCS_IP "上位机 IP" "$DEFAULT_GCS_IP"
uav_prompt_var PROJ_DIR "项目路径" "$DEFAULT_PROJ_DIR"
uav_prompt_var VISION_MODE "视觉模式 (gate_gcs / gate / aruco)" "$DEFAULT_VISION_MODE"
uav_prompt_var TARGET_KIND "目标类型 (reddot / ring / window)" "$DEFAULT_TARGET_KIND"
PROJ_DIR="$(uav_expand_path "$PROJ_DIR")"

dry_run=0
check_existing=0
extra=()
for arg in "${UAV_EXTRA_ARGS[@]}"; do
    case "$arg" in
        --dry-run) dry_run=1 ;;
        --check-existing) check_existing=1 ;;
        *) extra+=("$arg") ;;
    esac
done
if [[ $TARGET_KIND == window ]]; then
    if [[ $VISION_MODE != gate_gcs || ! -f "$PROJ_DIR/window_live.py" || ${#extra[@]} != 0 ]]; then
        echo "窗户仅支持本版 gate_gcs 专用入口，不透传旧图传参数" >&2
        exit 2
    fi
    RUN_CMD="python3 window_live.py air --live"
else
    [[ -f "$PROJ_DIR/run_vision.py" ]] || exit 1
    printf -v RUN_CMD 'python3 run_vision.py %q --gcs %q' "$VISION_MODE" "$GCS_IP"
    if [[ $VISION_MODE == gate_gcs || $VISION_MODE == gate ]]; then
        RUN_CMD+=" --target $(printf '%q' "$TARGET_KIND")"
    fi
    if (( ${#extra[@]} )); then RUN_CMD+="$(printf ' %q' "${extra[@]}")"; fi
fi
if (( dry_run )); then echo "[预览] $RUN_CMD"; exit 0; fi
if uav_window_exists bridge; then
    previous="$(tmux show-options -wqv -t "$UAV_SESSION:bridge" @uav_bridge_cmd)"
    if [[ $previous != "$RUN_CMD" ]]; then
        echo "已有图传配置不同，先确认落地上锁并关闭旧 bridge 窗口，再重新启动" >&2
        exit 1
    fi
    echo "[uav] 复用 bridge 窗口，请检查图传实际刷新"
    exit 0
fi
if (( check_existing )); then exit 0; fi
uav_launch_window bridge "$PROJ_DIR" "$RUN_CMD" || exit 1
tmux set-option -w -t "$UAV_SESSION:bridge" @uav_bridge_cmd "$RUN_CMD"
