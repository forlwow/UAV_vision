# scripts/_tmux_bashrc.sh —— tmux 服务窗口初始化文件（由 bash --rcfile 加载）
# 先加载用户交互配置，再按 overlay 顺序加载 ROS 环境，不污染窗口命令历史。
if [ -f "$HOME/.bashrc" ]; then
    # shellcheck disable=SC1091
    source "$HOME/.bashrc"
fi

for _uav_ros_setup in \
    "/opt/ros/noetic/setup.bash" \
    "/opt/appNormalfs/ros_ws/devel/setup.bash" \
    "$HOME/ros_ws/devel/setup.bash" \
    "$HOME/program/UAV/devel/setup.bash"
do
    if [ -f "$_uav_ros_setup" ]; then
        # shellcheck disable=SC1090
        source "$_uav_ros_setup"
    fi
done
unset _uav_ros_setup
