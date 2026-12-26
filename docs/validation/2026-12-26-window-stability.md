# 单窗方案 C 的恢复、曝光配对与独立复核

2026-12-26 · [PR #47](https://github.com/forlwow/UAV_vision/pull/47) · 基于 [d4aa58d](https://github.com/forlwow/UAV_vision/commit/d4aa58dfe31c8e6dbcc362b95c089eb27e8e06be) 的开发工作树。以下均为离线检查，无实机输入或飞控输出。核心测试使用 Python 3.11、NumPy 2.2.6 和 OpenCV 4.12，另做 Python 3.8 语法检查。

**使用入口**　[独立观察台和录制格式](../../tools/window_seed/README.md) · [算法、默认值与验收条件](../../tools/window_seed/APPROACH.md) · [巡检组四角约定](https://github.com/forlwow/UAV_vision/issues/46#issuecomment-8055052643)

## 当前能交付的内容

- 纯定位始终返回 `approach_allowed=false`。首次固定得到世界系窗心、法向、四角与尺寸。每次复核另给当帧独立实测和曝光时刻投影的面内差、垂距差和法向夹角。不用固定值替代新测量。
- 选中有稳定编号的外框后，检测角疑似落在窗台时，允许在当帧重新测量四边。不存在四个检测角时不做补角。右图只在已有两角得到双向支持时，尝试补测缺证据的角。原有几何冲突、身份歧义、3 px 重投影上限和 1 px 视差残差上限都保留。
- 仅右目不足时内部最多保留 2 帧且不超过 0.30 秒，期间不返回窗位。缺角或超时后，自动找回需要原编号、外观、投影、视差和重新积累的多视角证据。3 秒期限从最后一次通过复核起算。原窗位再次通过保留原编号，重新建窗则更换编号。冲突或超时需重选。
- 已录制的机体位姿可按曝光时间配对。位姿跳变、时间冻结、世界系或重置编号改变、双目失步、外参错误和独立里程计位移分歧会阻止复用原定位。修正试算只作对照，不改变固定值。没有第二路定位、定高状态或处理时钟时，不输出试算量。
- 依照[巡检组发布说明](https://github.com/forlwow/UAV_vision/issues/46#issuecomment-8083628457)，以[原版插件](https://github.com/Van1145141919810/MiniCPM-V-Van/tree/be9e01f61003a95f4d133955e5a29a2b1c6f4c2f/glass_window)和 [v1.0 权重](https://github.com/Van1145141919810/MiniCPM-V-Van/releases/tag/v1.0)离线核对了子进程启动、选中编号、复核、缺测和恢复。联调包不分发第三方源码或权重，仓库测试使用可重复的合成输入。尚无巡检组真实同钟飞行实录。

## 室外几何对照

复用 [ETH3D Electro 的标注、参考和评估口径](2026-12-25-window-recheck.md)。每次给定窗格与手标四角，使用数据集位姿，按窗框条附近的参考视差评分。失败后允许重新积累，不经过巡检组模型或观察台重建流程。两份输出与上轮同配置的 CSV 逐字节一致。

| 组别 | 候选 | 其中定窗 | 候选窗心误差中位数 | 垂距误差中位数 | 法向误差中位数 | 视差误差 P95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 两格窗连续观测 | 44/47 | 29/47 | 3.17 cm | 2.41 cm | 0.32° | 0.341 px |
| 约 42°–47° 斜视 | 27/32 | 4/32 | 4.55 cm | 4.95 cm | 0.34° | 0.336 px |

两行各列的分母不同。候选的中位数不能表示失锁率或已定窗时的最大误差。大斜角 32 帧只有第 218–221 帧定窗，不能据此外推持续定位能力。实景验收还需同时录制原始双目、四角和编号、曝光时间、位姿和复位信息，独立测量同一圈外框的中心与法向。窗框和玻璃面的实测进深需单列。

## 交叉审查和回归

| 曾经触发的情况 | 当前检查 |
| --- | --- |
| 插件还在处理新图，桌面读到上一次的坐标 | 等待期间隐藏几何和编号。取消、暂停、结束或中断后，迟来的结果不得恢复原任务 |
| 同一帧等待期间有无网页轮询导致不同恢复结果 | 收到答复后再次检查单调时钟期限，两种顺序都从新观测重新积累 |
| 插件返回旧框，但图像已黑或反相 | 暂存和重建都检查当前图块。弱纹理须重建，冲突直接撤销 |
| 12 px 短边重测时，两角重合导致 OpenCV 采样失败 | 对光流和局部特征引导的候选先检查边长、凸性和画面边距 |
| 下游修改返回帧，误改了会话标定或固定坐标 | 纯定位输出与会话状态隔离，测试直接修改外部基线、四角和窗心 |
| 位姿流在两次曝光之间短暂重置或定高丢失 | 检查间隔内的全部样本。位姿重置终止会话，定高无效停用修正试算 |
| 系统日期回拨导致等待角点的宿主线程卡住 | 部分 Python 环境中 `Condition.wait(0.003)` 曾阻塞约 4.8 秒。改为释放互斥锁、相对休眠、重新上锁，再按单调时钟检查原有期限。未提高正式超时 |

## 本地检查结果

窗口套件 111 项、独立跟踪 5 项通过。将联调包在仓库外解压，重新运行同一套 111 项测试及带参数、输出 JSONL 的纯定位演示，均通过。`fast`、观察台内联脚本语法和 `simulation` 的 12 个闭环场景通过。另在相同输入上检查暂停、取消、录制结束、中断、恢复、系统日期回拨、单调时钟逆跳和插件超时。最终审查未发现阻塞离线联调的问题。上述检查不包含真实飞行环境或机载吞吐验收。

## 复现

从项目根目录运行。先完成自包含检查。离线数据集的目录和格式见[上轮记录](2026-12-25-window-recheck.md)。

```bash
python -m unittest discover -s tools/window_seed -p 'test_*.py'
python tools/window_tracker_test.py
python tools/window_seed/check.py --dry-run
python tools/window_seed/run_session.py --dry-run --localize-only --auto-demo --window-params tools/window_seed/window_params.json
python tools/window_seed/pack.py

python tools/window_position_eval.py --dry-run --continuous --compare
python tools/window_position_eval.py --dry-run --steep --compare
```

独立包放在 `rec_view/window_observation_kit.zip`。解压后在 `window_observation` 目录执行 `python -m unittest discover -s . -p 'test_*.py'`，无需访问本仓库或接入飞机。窗户测试与跟踪测试分开统计。整仓另跑 `fast` 和使用 ROS 替身的 `simulation`，比赛链路的回归不构成窗户实飞验证。
