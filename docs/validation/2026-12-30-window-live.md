# 单窗 4 m 实验入口与现场检查

PR #47 在 `70a0b08` 的基础上采用方案 B。MicoVIO 仅在地面预检时读取 PX4 控制台。只做单扇大窗、手动选窗和授权、自动抵近、悬停、回键盘。没有自动航线、冲刺、近距盲飞或独立的玻璃避障。单窗流程只完成离线验收。定位源已单独做过[实机台架检查](2026-12-30-micovio-z.md)，尚未实飞。现场这架飞机的 `~/fly.sh` 当前指向红点巡逻，联调前须在网页选窗户、MicoVIO 和 `check`，重新生成脚本。网页生成的实机启动脚本与离线回放 JSON 分开。回放始终使用 mode 1 和 `--dry-run`。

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

### 笔记本端准备

本机 WSL 已有可用环境，见第 3 节终端 B。换笔记本时需要 OpenSSH 客户端、浏览器和支持图形显示的 Python 环境。推荐 Python 3.11。只在本机运行 GCS 时无需 ROS、MAVROS、PX4、VINS、Unity 或 MicoVIO 串口驱动。WSL 需要可用的 WSLg 或其他图形显示服务。中文字体缺失时可安装 Noto Sans CJK。

1. 在独立 Python 环境按 [PyTorch 安装页](https://pytorch.org/get-started/locally/) 选择匹配系统和驱动的 torch 与 torchvision。现有 WSL 记录为 torch 2.11.0+cu128、torchvision 0.26.0+cu128。尚未验收 CPU 推理时延。
2. 在项目根目录执行 `python -m pip install -r requirements-window-gcs.txt`。使用桌面版 OpenCV，避免与 headless 包共用环境。该清单包含原红点和环需要的 pyzmq 与 msgpack。此处使用 [Ultralytics](https://docs.ultralytics.com/quickstart/) 加载本地 .pt，无需 ONNX Runtime。
3. 把可信的巡检组 `e51caf38` 版本的 `inspection.py`、`quad_extract.py`、`onnx_detect.py` 和 `yolo26_dsE1280.pt` 放入同一目录。复制实际权重文件，避免复制指向旧机器的软链接。插件和权重独立于本项目 Git 仓库，只放笔记本。可用以下命令离线自检。

```bash
kit="$HOME/window_plugin"
export GLASS_ENGINE=torch GLASS_OVERLAP=1 GLASS_WEIGHT="$kit/yolo26_dsE1280.pt"
python window_live.py ground --plugin "$kit/inspection.py" --dry-run --check-plugin
```

`--check-plugin` 会执行指定插件并用 960×540 空白帧验证预热与推理，不启动相机、地面连接或 ROS。只用 `--dry-run` 不执行插件。实际使用时在同一环境运行 `python gcs_gate.py --target window --mode 2 --window-stage "$kit/inspection.py"`。

## 2. 定位源与边界

- 巡逻、红点、环和窗户共用 [定位源接口](../../vb09/flight/localization.py)。起飞前选择一次，飞行中不自动换源。后台默认选 MicoVIO，显式选择 VINS 时订阅原有里程计。MicoVIO 直连飞控 UART2，不依赖原生 VINS 节点或其旧双目。**用于选窗、测距的前向 STYT 双目仍需连接。**
- 控制始终取 PX4 局部位姿、速度与估计状态。两种定位源不自动互换。MicoVIO 的原点和水平航向独立，不能直接拿原始 XY 替换飞控坐标。VINS 仍按原流程监测并写 `vins_raw.csv`。
- **不用改 MAV_ODOM_LP。** 依据[本机 PX4 1.12.3 的回传实现](https://github.com/PX4/PX4-Autopilot/blob/2e8918da66af37922ededee1cc2d2efffec4cfb2/src/modules/mavlink/streams/ODOMETRY.hpp#L69-L106)，任务仅在 MANUAL、落地、未解锁时通过 MAVROS 访问控制台。检查通过前先发释放包、注销控制台收发，再允许后续流程。释放没有飞控端 ACK，已知连接丢失或清理异常均拒绝放行。勿同时运行 QGC 控制台或姿态诊断。任务持有本地定位互斥锁直到退出。
- **飞行中不轮询 PX4 控制台。** 两种 LP 值都检查 ROS 单源冲突和 MAVROS 位姿、速度、EKF 状态。切 OFFBOARD 和解锁前再核对有效性与坐标重置。失效锁存，飞行阶段请求降落，不自动切源或恢复。降落请求仍需飞控响应，请保留飞手接管。
- **LP=0** 时 #331 为融合里程计。原始视觉只参与地面 uORB 检查，之后停止订阅。飞行中没有独立的原始视觉断供计时，若 PX4 继续惯推，无法立即辨认断流、停融或缓慢漂移。`micovio_raw.csv` 无空中样本。缺少独立视觉 Z 时不得用融合 Z 代替，依赖该项复核的激光漂移恢复不能放行。
- **LP=1** 时额外被动接收已有的 VISION #331，以 #32 飞控开机时间校验曝光，可用于视觉断流和独立高度复核。回传丢失不会自动降级为 LP=0。
- FMUv4 固件 `2e8918da` 要求 UART2 的保存值与运行值都为 921600，组件 197 持续更新，视觉位置、主高度和航向已融合，局部高度与垂直速度有效。见[切换记录](2026-12-30-micovio-z.md)。日常启动不改参数、不重启。
- **地面允许读回较慢。** 在输入 FLY 前订阅飞控状态，首次等待着陆状态最多 3 秒。已明确解锁、模式不符或未落地时拒绝继续。LP=0 不再卡控制台 4 Hz。在 15 秒采样窗口内取得至少 17 条不同的新鲜样本（不含预热两帧和末次复查），覆盖至少 4 秒。单次读回最长间隔按 0.75 秒判断，超过就重新累计，首尾核对 UART2 计数、视觉融合与采样推进。采样年龄上限仍为 250 ms，重复曝光不续期。整个来源检查等待上限 25 秒，失败后的控制台清理另计。
- LP=1 直接监听被动视觉回传，地面仍要求至少 4 秒、4 Hz。室内档视觉时限 0.5 秒，其他场景默认最多 0.6 秒，显式放宽会被拒绝。网页分别显示启动选择、来源预检和当前定位状态。上述控制台读回频率不代表模组输出频率。
- MicoVIO 融合监测用单调时钟检查断流。默认位姿接收上限 0.15 秒，位姿和速度消息年龄上限 0.35 秒，EKF 状态 2 秒，ROS 图核查 1.5 秒。位姿、四元数和线速度同时精确不变达 1 秒，或发生时间倒退、非法数据、坐标变化或越限跳变均应复查。不能用这些检查证明真实视觉仍在更新。

## 3. 网页与两个笔记本终端

以下步骤会接触真实设备。先拆桨或隔离动力，静止落地、未解锁、MANUAL，确认没有飞行任务或旧图传占用相机。SSH 和地面检测在同一网络环境启动，例如同一 WSL 发行版。按实际热点修改 IP。建议先用 `bash scripts/start_all.sh --target window --localization micovio --dry-run` 核对命令。

**终端 A 用普通 SSH，兼作端口转发和键盘控制。** 第一行在笔记本运行，其余在飞机上。按实际目录调整。任务始终留在这个普通 SSH 前台，不要在 tmux、screen、VS Code 集成终端、后台或重定向下实飞。

```bash
ssh -o ExitOnForwardFailure=yes -L 8080:127.0.0.1:8080 -L 5568:127.0.0.1:5568 visbot@192.168.2.20
cd ~/UAV_window
bash scripts/start_all.sh --target window --localization micovio -y
```

新生成的 `~/fly.sh` 会自行加载机载 ROS 环境。更新后请重新生成。后台用 tmux 管理 MAVROS、图传、网页和测距。MicoVIO 启动会核对并停止原生 VINS 和竞争的原厂规划控制节点。检查失败时核对报错和实际运行节点。若有旧版本或其他目标的 bridge、web，先落地上锁，核实并关闭对应旧窗口后重启服务。不要直接重跑历史 roslaunch。更换目标时同步修改后台、网页和 GCS。红点巡逻仍用 `--target reddot`，环用 `--target ring`，原生定位用 `--localization vins`。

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

示例采用室内档较紧的漂移与断流门限。起飞 1.5 m，自动抵近相对高度 0.8–2.2 m，水平半径 8 m，指令上限 0.30 m/s 和 8°/s。速度上限只约束自动设定点，3 m 保护依赖视觉估计，均不保证实际制动距离。图像年龄超过 0.45 s 停止积分，等待超过 1.2 s 回手动，活动会话断帧超过 0.5 s 则作废。窗户任务总时限为 300 s，手动闲置默认 120 s 后降落。飞行中不要主动断网测试。

### 远距键盘接口

仅用于窗户模式。巡检组保留本地 O，远端通过原 SSH 终端收 ASCII 字符。地面和机载需同步本次窗户代码并核对指纹。旧控制台连发 W 仍是普通手动前进，不会启用本接口。先用 check 验证前、左速度建议，此模式不发飞行设定点。示例档案的 8 m 半径没有改变，不能覆盖 50 m 起点。

| 输入 | 行为 |
| --- | --- |
| `p` | 新一轮 O 时发一次。收到有效窗户链路回执才接受。单发不移动，可与首个方向同发，如 `p/`。 |
| `,` / `/` / `.` | 左前 / 正前 / 右前，单次只发一个半角字符，无回车。每拍只用最后一个方向。合速度上限沿用 TELEOP_XY_SPEED，斜向两分量各为上限除以 √2。起步和换向限制速度变化，名义起步时间 0.25 s。 |
| 空格、M、手动移动键 | 先停止远距，清除水平前馈并以当前位置保持。首次移动键用于打断。L、X、J 沿用现有处理。 |
| `t` | 先停方向流并发空格，确认停稳后单发 T。活动中直接按 T 只中断，同批混键不交接。等宿主回报进入窗户流程，SELECT 重选单格，READY 后 K 回车授权。 |

机载从首次接受 P 起用单调时钟计 300 秒，含停车等待、二次选窗、抵近和到位保持。停发后重新 P 或按 T 都不重置时限。直接 T 从该次 T 开始。任务超时撤销输出并回手动。手动闲置、急停、视觉新鲜度和近端授权保护各自生效。check 只预览。近端速度上限和 7–10 m 交接区间不变。

建议控制台约 20 Hz 发送方向。0.3 秒未收到方向、窗户回执失效或人工接管会停止远段，迟到的方向键不能恢复，需人工重新 O。这个时间只约束命令，不代表实际刹停耗时。按键没有跟踪帧号，地面须独立核对原始帧时效和目标，首个新观测前、卡帧、失锁或退出手动时禁止续发，不能自动补 P 或回退到 W。控制台原有 30/60 秒独立计时需配套调整。

离线检查用 `python3 tools/window_live_test.py`。覆盖按键隔离、合速度及换向、航向变换、手动优先、断流、迟到键、跨 T 共用时限、直接 T 和 check 无设定点。未连接飞机，未实测无线延迟、制动距离或外部控制台。

落地上锁后再停 A、B。机上保留 `~/uav_logs/flight_*`、`~/uav_logs/window/` 中对应目录和关闭时生成的 zip，另存 PX4 ULog、插件版本和独立测距记录。断开后重新核对后台、A 和 B。

## 5. 本轮离线证据

- 方案 B 的 ROS 替身覆盖释放命令、控制台注销、空中无查询、单源冲突、定位失效和接管。两种 LP 下均复测单帧侧倾后位置跳变并回正、持续侧倾和冻结。新鲜的倾角样本独立计时，拒绝位置跳变不会让旧角度持续累计到停桨。位置故障仍锁存并请求降落。
- 模拟 LP=0 读回 3.39 Hz，4.72 秒收齐 17 帧。用本机 `rec_view/micovio-*/stream.jsonl` 的三份 12 月 29 日手持记录做独立回放。截取开头 14 秒，按记录时序用 #32 和控制台 ev 文本跑地面样本累计。正常绕行、补偿后绕行和同圈对比三段分别取得 17 帧，最大读回间隔 0.566、0.677、0.643 秒。0.5 秒间隔对照在该片段内均未收齐。记录中有其他台架查询和手持运动，UART 与融合复查用替身，仅验证读回时序。不能据此报告实机预检成功率。
- 窗户入口、定位源、MicoVIO 监测、双终端和网页启动脚本均用替身或离线预览验证。覆盖静态参数隔离、错误授权顺序、接管优先、旧图失效、联调不发设定点、定位停更和跳变。原红点严格闭环 12/12 通过。
- 用 J6 存档的前 45 帧双目、估计位姿和既有点击，真实插件通过本机套接字交换 JPEG、检测与画面回执。序号 5 就绪，7 进入抵近，8 首次产生非零建议。试验使用模拟时钟和点击，未测机上计算预算、真实网络、实机停靠或保持 60 s。
- 可选历史快照 `tools/baseline/run_all.py` 在改前和改后同样有五个脚本失败，涉及 det_replay、onboard_replay、judge_replay、sim_check、runtime_dump。包含浮点末位、预览帧数、旧仿真输出和配置快照差异，未重写基线。
- 用本机 12 月 29 日三份台架记录核对了解析。805 条视觉样本可读，但旧采样中，下一次采样到达前上一条的年龄有 249/802 次超过 0.5 秒，115/802 次超过 0.6 秒。旧诊断同时执行额外查询。旧诊断不保证通过整套预检。地面采样吞吐、控制台退出后不再查询、融合消息间隔、失效接管与 ULog 写入均需拆桨复测，不能据此判定具备起飞条件。
- 复测入口为 `python3 -m unittest discover -s tools/window_seed -p 'test_*.py'` 和 `python3 tools/reddot_mission_test.py --strict`。仅用本地替身和模拟时钟，没有连接飞机。
