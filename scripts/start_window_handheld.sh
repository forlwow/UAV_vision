#!/usr/bin/env bash
# 只读机载相机和 MAVROS 位姿，交互和试算仅在笔记本。
set -eu
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
if [[ $# -lt 2 || ( $1 != air && $1 != ground ) || ( $2 != --live && $2 != --dry-run ) ]]; then
    echo "用法: $0 air|ground --dry-run|--live [--full [--window-width 1.5]]" >&2
    exit 2
fi
if [[ $1 == air ]]; then
    if [[ $2 == --live ]]; then
        source "$root/scripts/_common.sh"
        uav_source_ros
    fi
    exec python3 window_handheld.py "$@"
fi

# 复用现场部署包。独立检出源码时也可以指定本机已有的插件和虚拟环境。
kit="${WINDOW_KIT:-$HOME/UAV_window}"
if [[ -f "$kit/bin/env.sh" && -x "$kit/.venv/bin/python" ]]; then
    source "$kit/bin/env.sh"
    cd "$root"
    export PYTHONPATH="$root"
    if [[ -f "$kit/plugin.sha256" ]]; then
        (cd "$kit" && sha256sum --quiet -c plugin.sha256)
    fi
fi
plugin="${WINDOW_PLUGIN:-$kit/plugin/warm_inspection.py}"
if [[ ! -f "$plugin" ]]; then
    echo "缺少巡检插件 $plugin，请指定 WINDOW_PLUGIN 和 GLASS_WEIGHT。" >&2
    exit 1
fi
if [[ $2 == --live && -z ${DISPLAY:-} && -z ${WAYLAND_DISPLAY:-} ]]; then
    echo "请在有桌面显示的笔记本终端运行。" >&2
    exit 1
fi
exec python3 window_handheld.py "$@" --plugin "$plugin"
