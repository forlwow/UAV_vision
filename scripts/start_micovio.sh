#!/usr/bin/env bash
# 模组直接接飞控 UART2，复用已连接的 MAVROS，禁止另开同一串口。
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_common.sh"
for arg in "$@"; do
    case "$arg" in
        -h|--help|--dry-run) exec python3 -B "$SCRIPT_DIR/micovio.py" "$@" ;;
    esac
done
uav_source_ros || exit 1
uav_lock_localization || exit 1
exec python3 -Bu "$SCRIPT_DIR/micovio.py" "$@"
