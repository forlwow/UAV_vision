# 单窗 4 m 实验入口与现场检查

本轮基于 PR #47 的 `1c632ea` 将定位、预检和双终端入口整合。只做单扇大窗、手动选窗和授权、自动抵近、悬停、回键盘。没有自动航线、冲刺、近距盲飞或独立的玻璃避障。本次只完成离线验收，未连接飞机。网页生成的实机启动脚本与离线回放 JSON 分开。回放始终使用 mode 1 和 `--dry-run`。

## 1. 两端准备同一版本

在已有仓库根目录操作。若当前分支就是 `feat/window-localization`，工作区干净，执行以下命令。

```bash
git status -sb
git pull --ff-only origin feat/window-localization
git rev-parse HEAD
```

如果飞机或地面站正在使用其他分支，保留原目录、未提交的标定和现场配置。在各自仓库根目录新开一个独立目录。下文假设统一放在 `~/UAV_window`。

```bash
git fetch origin refs/heads/feat/window-localization:refs/remotes/origin/feat/window-localization
git worktree add --detach ~/UAV_window origin/feat/window-localization
cd ~/UAV_window
git rev-parse HEAD
```

飞机没外网时，可以在已更新的地面 Linux / WSL 仓库运行下面两条命令。远端目录必须不存在，先确认目录名再传输。归档只包含已提交的文件。地面插件和权重留在笔记本。

```bash
set -o pipefail
git archive HEAD | ssh visbot@192.168.2.20 'mkdir ~/UAV_window && tar xf - -C ~/UAV_window'
```

核对实机 STYT 双目与仓库的 `stereo_calib.yaml` 和 `run_vision.py` 中 `CAM` 的左目外参。更换镜头或调整支架后先重新核对标定，双端同步。仅核对文件一致无法证明装机方向正确。机载端要求原有 ROS Noetic、MAVROS、NumPy、OpenCV、PyYAML、pyzmq 和 msgpack 环境。两端在项目根目录做静态检查。

```bash
python3 window_live.py air --dry-run
python3 stage14_mission.py --sites-dir config --site window_4m --window-live check --micovio --dry-run
```

## 2. 定位源与边界

- 巡逻、红点、环和窗户共用 [定位源接口](../../vb09/flight/localization.py)。起飞前选择一次，飞行中不自动换源。默认 VINS 订阅原有里程计。MicoVIO 直连飞控 UART2，不依赖原生 VINS 节点或其旧双目。**用于选窗、测距的前向 STYT 双目仍需连接。**
- 控制始终使用 PX4 局部位姿、速度与估计状态。独立视觉用于断供、跳变和高度增量复核。MicoVIO 原点和水平航向独立，不能用原始 XY 替换飞控坐标。保留原来的高度源和激光保护。原生和外接分别记入 `vins_raw.csv`、`micovio_raw.csv`。
- **不用改 MAV_ODOM_LP。** 按[本机 PX4 1.12.3 的回传实现](https://github.com/PX4/PX4-Autopilot/blob/2e8918da66af37922ededee1cc2d2efffec4cfb2/src/modules/mavlink/streams/ODOMETRY.hpp#L69-L106)，当该值为 0，回传是融合结果，后台通过 MAVROS 的 PX4 控制台只读采样 `vehicle_visual_odometry`。已有值为 1 时检查 VISION 回传。两路都用 LOCAL_POSITION_NED 的开机时间核对曝光年龄。勿同时运行 QGC MAVLink 控制台、姿态诊断或其他占用该通道的程序。
- 本机适配 FMUv4 固件 `2e8918da`。MicoVIO 要求 UART2 当前实际为 921600、系统 1 组件 197 报文持续前进、单一视觉源、位置与航向融合有效。上次台架曾实测运行 921600、保存 57600，断电后有可能恢复到 57600。**若当前条件不满足，停止联调。** 这条启动流程不写串口、融合、安装偏移等飞控参数，也不重启飞控。未改原厂自启，冷启动须重新核实。VINS 模式检查 57600 且无模组对端。
- MicoVIO 在任务预检中实测至少 4 秒、有效采样至少 4 Hz，检查有效样本年龄不超过 250 ms。重复曝光不续期。室内示例断供时限 0.5 秒，其他场景默认超过 0.6 秒会自动收紧并提示，显式放宽超过 0.6 秒会被拒绝。启动失败不回退到另一源，飞行中严格定位失效请求降落。网页的定位记录只代表后台选择，不能替代任务预检。

## 3. 网页与两个笔记本终端

以下步骤会接触真实设备。先拆桨或隔离动力，静止落地、未解锁、MANUAL，确认没有飞行任务或旧图传占用相机。SSH 和地面检测在同一网络环境启动，例如同一 WSL 发行版。按实际热点修改 IP。建议先用 `bash scripts/start_all.sh --target window --localization micovio --dry-run` 核对命令。

**终端 A 用普通 SSH，兼作端口转发和键盘控制。** 第一行在笔记本运行，其余在飞机上。按实际目录调整。任务始终留在这个普通 SSH 前台，不要在 tmux、screen、VS Code 集成终端、后台或重定向下实飞。

```bash
ssh -o ExitOnForwardFailure=yes -L 8080:127.0.0.1:8080 -L 5568:127.0.0.1:5568 visbot@192.168.2.20
cd ~/UAV_window
source scripts/_common.sh && uav_source_ros
bash scripts/start_all.sh --target window --localization micovio -y
```

后台用 tmux 管理 MAVROS、图传、网页和测距。MicoVIO 启动会核对并停止原生 VINS 和竞争的原厂规划控制节点。检查失败时核对报错和实际运行节点。若有旧版本或其他目标的 bridge、web，先落地上锁，核实并关闭对应旧窗口后重启服务。不要直接重跑历史 roslaunch。更换目标时同步修改后台、网页和 GCS。红点巡逻仍用 `--target reddot`，环用 `--target ring`，原生定位用 `--localization vins`。

**终端 B 跑地面 GCS。** 本机 WSL 的巡检组 e51caf38 插件示例如下。换电脑须替换路径并安装桌面 OpenCV、巡检组插件和权重。等首帧预热后确认画面持续刷新。红点和环仍按原流程使用 `python gcs_gate.py --drone 192.168.2.20 --target reddot --mode 2` 或将目标改成 ring。

```bash
cd ~/UAV_window
kit="$HOME/project/UAV_sim3d/runs/20261229-window-e-hint/plugin"
export PYTHONPATH="$PWD:$HOME/project/UAV_sim3d/runs/20261225-plan-c/.deps"
export GLASS_ENGINE=torch GLASS_OVERLAP=1 GLASS_WEIGHT="$kit/yolo26_dsE1280.pt"
~/download/glass_stereo_eval/env/bin/python gcs_gate.py --target window --mode 2 --window-stage "$kit/inspection.py"
```

**网页配置后回 A 执行。** 打开 [起飞配置](http://127.0.0.1:8080)，选「窗户」、与后台相同的定位源和「check 拆桨联调」。核对 4 m 停靠、起飞高度和限制，预览并生成启动脚本。选择只用于本次生成，重新载入档案须再次核对。若生成失败，勿执行残留的旧脚本。核对脚本摘要、目标、定位、check 或 drive 模式。

```bash
~/fly.sh
```

窗户 `check` 做实时预检和模拟交接，不创建飞行设定点发布者，不请求换模式或解锁。红点、巡逻和环没有窗户 check 保护，运行对应实机脚本会进入正常飞行流程。网页不能点选或授权。机载采 3840×1080，按帧时间插值位姿，校正至每目 960×540。地面收左图，返回四角、框和点击，机载双目复核。SSH 转发机上回环地址，ROS 网络仍须可信隔离。重连产生新的会话，原授权失效，须安全结束原任务并重新预检。

## 4. 分次验收

1. **拆桨联调。** A 按 T，待 B 显示 SELECT 后单击一扇大窗的玻璃内部，避开分格线和上方小窗。切回 A，见 READY 并核对原格、卷尺垂距、方向，按一次 K 后 1.5 s 内回车。等新图复核，检查 APPROACH 的建议。原始向量依次为东、上、北，正偏航指令表示右转。用已知方向的小幅位移和旋转核对纠偏方向。按 M 撤销、再按 T 重来，J 退出联调。检查选错、取消及断流都不重用旧授权。仅在隔离动力时测试断开检测、视觉停更，恢复后重启相关进程并重新预检。
2. **第一架次只验接管。** 仅在上述检查、独立遥控接管、失联保护、飞行日志、安全绳范围和现场净空都确认后进行。使用低位、无遮挡、近正视大窗或仿窗，窗心和悬停高度接近，起点距窗约 7 m。退出 check 后保持 A、B 连接，网页显式选择 drive 并重新生成，在 A 再执行 `~/fly.sh`。输入大写 FLY 后会执行预检，通过后自动切 OFFBOARD、解锁、起飞。等到手动段，T 后先用 M 取消，不授权靠近。验证键盘手动和飞手接管后落地。
3. **第二架次短抵近。** 重复选窗与 K 回车，确认朝向和距离正确。第一次移动很短一段就按 M，核对制动余量、目标和姿态。任何异常由飞手接管，别等视觉自动恢复。
4. **再测停靠。** 只有前两架次通过才放行 4 m 停靠。DOCKED 连续有效保持 60 s 后回手动。人工用独立距离参考核验，不能用算法自己的显示值给算法验收。J1/J2/J4 斜视和连排窗放在后续。

**接管优先。** 在 A 的找窗、交接、抵近和悬停阶段，M、空格、WASD、RF、QE 都撤销自动授权，回到 OFFBOARD 键盘手动。首个移动键用于中断，再按才移动。手动段 J 正常降落，L 请求 PX4 紧急降落。X 会停桨，不能用于刹车。点选后把焦点切回 A。检测窗也能发取消，但依赖网络和推理。起降、终端失焦、卡顿或 SSH 断连时不能依赖键盘，飞手应随时能从遥控器独立接管。

示例采用室内档较紧的漂移与断流门限。起飞 1.5 m，自动抵近相对高度 0.8–2.2 m，水平半径 8 m，指令上限 0.30 m/s 和 8°/s。速度上限只约束自动设定点，3 m 保护依赖视觉估计，均不保证实际制动距离。图像年龄超过 0.45 s 停止积分，等待超过 1.2 s 回手动，活动会话断帧超过 0.5 s 则作废。任务总超时 180 s，手动闲置默认 120 s 后降落。飞行中不要主动断网测试。

落地上锁后再停 A、B。机上保留 `~/uav_logs/flight_*`、`~/uav_logs/window/` 中对应目录和关闭时生成的 zip，另存 PX4 ULog、插件版本和独立测距记录。断开后重新核对后台、A 和 B。

## 5. 本轮离线证据

- 窗户入口、定位源、MicoVIO 监测、双终端和网页启动脚本均用替身或离线预览验证。覆盖静态参数隔离、错误授权顺序、接管优先、旧图失效、联调不发设定点、定位停更和跳变。原红点严格闭环 12/12 通过。
- 用 J6 存档的前 45 帧双目、估计位姿和既有点击，真实插件通过本机套接字交换 JPEG、检测与画面回执。序号 5 就绪，7 进入抵近，8 首次产生非零建议。试验使用模拟时钟和点击，未测机上计算预算、真实网络、实机停靠或保持 60 s。
- 可选历史快照 `tools/baseline/run_all.py` 在改前和改后同样有五个脚本失败，涉及 det_replay、onboard_replay、judge_replay、sim_check、runtime_dump。包含浮点末位、预览帧数、旧仿真输出和配置快照差异，未重写基线。
- 用本机 12 月 29 日三份台架记录核对了解析。805 条视觉样本可读，但旧采样中，下一次采样到达前上一条的年龄有 249/802 次超过 0.5 秒，115/802 次超过 0.6 秒。旧诊断同时执行额外查询。新只读线程的吞吐、CPU 负载、控制台时延与飞控日志写入需在拆桨条件下重新验收，不能据此判定具备起飞条件。
- 复测入口为 `python3 -m unittest discover -s tools/window_seed -p 'test_*.py'` 和 `python3 tools/reddot_mission_test.py --strict`。仅用本地替身和模拟时钟，没有连接飞机。
