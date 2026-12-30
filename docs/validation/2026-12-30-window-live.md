# 单窗 4 m 实验入口与现场检查

本次从 PR #47 的 `c64dd92` 接入。只做单扇大窗、手动选窗和授权、自动抵近、悬停、回键盘。没有自动航线、冲刺、近距盲飞或独立的玻璃避障。本次只完成离线验收，未连接飞机。旧的 `gcs_gate.py` 窗户入口和网页导出的离线档案仍不能驱动。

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

## 2. 先核对 MicoVIO

拆桨或隔离动力，落地静止、未解锁、MANUAL。复用已经连接飞控的 MAVROS。停止其他设定点发布者、原厂控制器、VINS 和占用 STYT 的旧图传。勿让其他程序同时占用 PX4 shell。机上执行以下只读检查。

```bash
cd ~/UAV_window
bash scripts/start_micovio.sh --check-only
```

- 适配 OWL2 的 PX4 FMUv4 1.12.3 `2e8918da`，UART2 对应 /dev/ttyS1，实测速率须为 921600，系统 1、组件 197 计数前进。临时波特率断电后可能恢复至 57600。模块需在纹理、光照足够的地面完成初始化。台架检查通过后仍须跑下节任务预检。
- 窗户预检两次读取对端和 uORB 视觉、估计器融合及局部位置标志。检查视觉位置和航向融合。飞行位置与高度仍取 PX4 局部估计，未改高度源。飞行中检查 ROS 输入冲突、视觉样本时钟、连续性和局部定位。无有效视觉更新超过示例的 0.5 s 或定位异常会请求降落。
- **先在台架核对 MAV_ODOM_LP**。[本机固件的 ODOMETRY 实现](https://github.com/PX4/PX4-Autopilot/blob/2e8918da66af37922ededee1cc2d2efffec4cfb2/src/modules/mavlink/streams/ODOMETRY.hpp#L69-L106) 在 0 时回传融合结果，在 1 时回传外部视觉。记录原值并检查所有消费 ODOMETRY 的节点，包括地面站。如果依赖融合回传，先解决冲突，停止本次试飞。在确认兼容后由现场人员用 QGC 设为 1，核对实际回传，再做拆桨断流试验。测试结束按原配置恢复并复核。脚本不会替你改此参数。回传无法逐帧证明原始组件身份或保证提供模组质量、重置计数，须保持单一输入。
- 在 /mavlink/from 需要同时收到来自飞控 1/1 的 LOCAL_POSITION_NED 和 VISION 类型 ODOMETRY。仅收到融合结果、无回传或实际时钟不匹配都会拒绝。不要去掉 `--micovio` 绕过，省略它是选择原生 VINS。检查失败时先保留日志，禁止带桨尝试切换定位源。

## 3. 三个终端

以下命令会访问真实设备，先做拆桨联调。电脑端 SSH 隧道和检测进程放在相同网络环境，例如同一个 WSL 发行版。按实际热点修改 IP。

**A，机载相机和转发。** 在笔记本执行第一行，登录后执行其余命令。等机载端提示等待连接。

```bash
ssh -o ExitOnForwardFailure=yes -L 5568:127.0.0.1:5568 visbot@192.168.2.20
cd ~/UAV_window
source scripts/_common.sh && uav_source_ros
python3 window_live.py air --live
```

**B，笔记本检测窗。** 下面使用本机 WSL 的巡检组 e51caf38 插件和已有 Python 环境，其他电脑须替换路径。需桌面 OpenCV、插件依赖及同版 inspection.py、quad_extract.py、onnx_detect.py 和权重。等首帧预热完成，确认图像持续刷新。未按 T 时只看预览。

```bash
cd ~/UAV_window
kit="$HOME/project/UAV_sim3d/runs/20261229-window-e-hint/plugin"
export PYTHONPATH="$PWD:$HOME/project/UAV_sim3d/runs/20261225-plan-c/.deps"
export GLASS_ENGINE=torch GLASS_OVERLAP=1 GLASS_WEIGHT="$kit/yolo26_dsE1280.pt"
~/download/glass_stereo_eval/env/bin/python window_live.py ground --plugin "$kit/inspection.py" --live
```

**C，键盘控制。** 用独立普通终端直连 SSH，保持前台。禁用 tmux、screen、VS Code 集成终端、重定向和后台执行。

```bash
ssh visbot@192.168.2.20
cd ~/UAV_window
source scripts/_common.sh && uav_source_ros
python3 stage14_mission.py --sites-dir config --site window_4m --window-live check --micovio
```

`check` 做实时预检和模拟交接，不创建飞行设定点发布者，不请求换模式或解锁。A 采 3840×1080，按帧时间插值机身位姿，校正为每目 960×540。B 收左图做检测并返回四角、框和点击。A 用双目复核并算引导。C 检查版本、会话、帧龄和显式授权。地面只通过 SSH 转发访问机上回环地址。ROS 网络须可信并隔离，版本摘要和随机会话号不能替代网络认证。

## 4. 分次验收

1. **拆桨联调。** C 按 T，待 B 显示 SELECT 后单击一扇大窗的玻璃内部，避开分格线和上方小窗。切回 C，见 READY 并核对原格、卷尺垂距、方向，按一次 K 后 1.5 s 内回车。等新图复核，检查 APPROACH 的建议。原始向量依次为东、上、北，正偏航指令表示右转。用已知方向的小幅位移和旋转核对纠偏方向。按 M 撤销、再按 T 重来，J 退出联调。检查选错、取消及断流都不重用旧授权。仅在隔离动力时测试断开检测、视觉停更，恢复后重启相关进程并重新预检。
2. **第一架次只验接管。** 仅在上述检查、独立遥控接管、失联保护、飞行日志、安全绳范围和现场净空都确认后进行。使用低位、无遮挡、近正视大窗或仿窗，窗心和悬停高度接近，起点距窗约 7 m。A、B 保持运行，退出 check 后在 C 运行下列独立命令。输入大写 FLY 后会执行预检，通过后自动切 OFFBOARD、解锁、起飞。等到手动段，T 后先用 M 取消，不授权靠近。验证键盘手动和飞手接管后落地。
3. **第二架次短抵近。** 重复选窗与 K 回车，确认朝向和距离正确。第一次移动很短一段就按 M，核对制动余量、目标和姿态。任何异常由飞手接管，别等视觉自动恢复。
4. **再测停靠。** 只有前两架次通过才放行 4 m 停靠。DOCKED 连续有效保持 60 s 后回手动。人工用独立距离参考核验，不能用算法自己的显示值给算法验收。J1/J2/J4 斜视和连排窗放在后续。

```bash
python3 stage14_mission.py --sites-dir config --site window_4m --window-live drive --micovio
```

**接管优先。** 在 C 的找窗、交接、抵近和悬停阶段，M、空格、WASD、RF、QE 都撤销自动授权，回到 OFFBOARD 键盘手动。首个移动键用于中断，再按才移动。手动段 J 正常降落，L 请求 PX4 紧急降落。X 会停桨，不能用于刹车。点选后把焦点切回 C。检测窗也能发取消，但依赖网络和推理。起降、终端失焦、卡顿或 SSH 断连时不能依赖键盘，飞手应随时能从遥控器独立接管。

示例采用室内档较紧的漂移与断流门限。起飞 1.5 m，自动抵近相对高度 0.8–2.2 m，水平半径 8 m，指令上限 0.30 m/s 和 8°/s。速度上限只约束自动设定点，3 m 保护依赖视觉估计，均不保证实际制动距离。图像年龄超过 0.45 s 停止积分，等待超过 1.2 s 回手动，活动会话断帧超过 0.5 s 则作废。任务总超时 180 s，手动闲置默认 120 s 后降落。飞行中不要主动断网测试。

落地上锁后再停 A、B。机上保留 `~/uav_logs/flight_*`、`~/uav_logs/window/` 中对应目录和关闭时生成的 zip，另存 PX4 ULog、插件版本和独立测距记录。断开后重新启动 A、B、C。

## 5. 本轮离线证据

- 新入口 12 项测试和 MicoVIO 台架脚本 12 项测试通过。覆盖静态参数隔离、错误授权顺序、接管优先、旧图失效、联调不发设定点、定位停更和跳变。原红点严格闭环 12/12 通过。
- 用 J6 存档的前 45 帧双目、估计位姿和既有点击，真实插件通过本机套接字交换 JPEG、检测与画面回执。序号 5 就绪，7 进入抵近，8 首次产生非零建议。试验使用模拟时钟和点击，未测机上计算预算、真实网络、实机停靠或保持 60 s。
- 可选历史快照 `tools/baseline/run_all.py` 在改前和改后同样有五个脚本失败，涉及 det_replay、onboard_replay、judge_replay、sim_check、runtime_dump。包含浮点末位、预览帧数、旧仿真输出和配置快照差异，未重写基线。
