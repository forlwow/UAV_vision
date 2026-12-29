# 单窗抵近恢复 E 版与实验代码索引

**当前用早期 E 版。** 在 `feat/window-localization` 工作树恢复了窗户源码、设置、检测窗口、打包清单和测试。保留独立窗点选跟边、双目交点和光流优先、同格复核、按距离停车及到位后的切向保持。抵近时没有新观测就给零速。本次没有加入精锁后续行，也没有改动红点、穿环或实飞入口。

[离线档案](2026-12-29-window-e.json) · [118 个文件的校验清单](2026-12-29-window-e.sha256) · [逐组耗时与成功率](2026-12-29-window-continuity.csv) · [速度曲线](2026-12-29-window-continuity.png)

## 哪份代码对应哪次实验

[PR #47](https://github.com/forlwow/UAV_vision/pull/47) 采用 [E 版源码和测试](https://github.com/forlwow/UAV_vision/commit/9024d0818b1c80ae4349be35f184c3f459836e24)。分阶段和短时续行的源码只保留在本机归档分支 `test/window-experiments-20261229`。文件数只计 `tools/window_seed` 和 `vb09/perception/window` 中的 Python 文件。运行参数以各批 `closed/general.json` 为准，D5 用 `closed/left.json`。同一提交可以对应多组参数。

| 实验 | 源码快照 | 实际运动 | 4 m 合格 60 s | 按 K 至到位中位数 | 通过场景 |
| --- | --- | ---: | ---: | ---: | --- |
| **[早期 E](2026-12-29-window-rollback.md)** | `9024d081` · 118 | 8/9 | **6/9** | **10.8 s** | D5、D7、D8、J1、J5、J6 |
| [分阶段 4 s](2026-12-29-window-transition.md#默认-4-秒档) | `0fabdef0` · 125 | 9/9 | 5/9 | 26.0 s | D5、D7、D8、J1、J6 |
| [分阶段 6 s](2026-12-29-window-transition.md#交接等待改到-6-秒的对照) | `0fabdef0` · 125 | 9/9 | 6/9 | 27.2 s | 与 E 相同 |
| [分阶段 6 s 加粗窗位和续行](2026-12-29-window-continuity.md) | `10f58972` · 131 | 9/9 | 3/9 | 14.6 s | D5、D8、J6 |
| [分阶段 6 s 仅开精锁后续行](2026-12-29-window-continuity.md#关闭精锁前粗窗位的对照) | `10f58972` · 131 | 9/9 | 5/9 | 23.6 s | D5、D7、D8、J5、J6 |

耗时仅统计本行通过组。E 与分阶段 6 s 的六组可直接配对，详见[速度与悬停误差](2026-12-29-window-flight-compare.csv)。4 s 的成绩来自封存闭环轨迹的逐拍复核。各组只有一个正式扰动种子，不能推算实飞成功率。

- **认准 E 版。** [早期 A～E 对照](2026-12-29-window-rollback.csv)中，B 是 `3c726b82` 整版配新插件，只过 3/9。E 保留后来的边界复核和点选跟边，仅调整分段补测与色差重找的优先级。切回基础提交会丢掉这些改动。
- **代码入口。** [选窗与图像处理](../../tools/window_seed/fpv.py)调用[同格关联](../../vb09/perception/window/association.py)、[双目测量](../../vb09/perception/window/guidance_image.py)和[拟合证据检查](../../vb09/perception/window/fit_evidence.py)。[任务状态机](../../vb09/perception/window/mission.py)负责授权、复核和接管，[引导](../../vb09/perception/window/guidance.py)生成速度，[世界窗位](../../vb09/perception/window/landmark.py)保存同格参考。第一个精锁和到位确认是两个事件。
- **后续版本。** `0fabdef0` 增加 `staged_guidance.py`、`transitions.py`、`pane_continuity.py`。`10f58972` 再增加 `corner_grade.py`、`coarse_anchor.py`、`approach_gap.py`。两批续行共用源码，分别把 `coarse_anchor_s` 设为 0.60 和 0，`approach_prediction_s` 均为 0.60。短时重算依赖分阶段控制器。最后一行没有在 E 版上测试。
- **参数兼容性。** E 档与[当前默认值](../../vb09/perception/window/settings.py)一致，7～10 m 交接，D5 单独把下限设成 6.8 m。E 不识别 `transition_s`、`transition_wait_s`、`coarse_anchor_s`、`approach_prediction_s`。旧的 [window-baseline.json](2026-12-29-window-baseline.json) 仅供 `10f58972` 关闭两项新控制，不能传给 E。可用本页的 E 档或在网页重新导出。

## 选择 E 的依据

同样通过的六组里，分阶段 6 s 版的平移指令归零次数从 73 增到 171。等图后恢复平移时的首拍平均指令速度从 0.582 降到 0.148 m/s。两版悬停垂距绝对误差 P95 都约 10.8 cm。E 的指令跳变较大，仍需关注刹停和平滑性。

三项全开后损失的三组发生在不同位置。D7 在 5.151 m 已精锁，但 13 个精靠候选中 9 个横向或高度指令反向，交接超时。J1 在 4.107 m 的真值已进入位置范围，关联歧义和双目边线冲突使到位复核超时。J5 在 6.613 m 前后切换跟边和插件四角，下边沿跳动后复核超时。新轨迹会改变后续输入，不能把三次失败都归因于某个参数。

E 仍有三组未过。J2 左斜大窗在 7.779 m 因重复单角反证和视差冲突退出，J4 右斜大窗在 7.964 m 确认过期，J3 上方小窗在 7.529 m 复核超时。三组均无精锁。通过的 J1 有五拍运动锁中断，零速等待后恢复原格。若要求一分钟内每拍均有锁，E 为 5/9。

## 复核与证据

本机目录以 `UAV_sim3d/runs/` 为起点。实验数据、巡检插件与权重保留在本机。`frozen/` 存主机源码，`log/host-sha256.txt` 存校验清单。表中列出相对目录和清单 SHA-256 前缀。

| 批次目录 | 代码清单前缀 | 验收入口 |
| --- | --- | --- |
| `20261229-window-rollback/selected` | `c0fce1d4b7e96137` | `verified/acceptance.csv` |
| `20261229-window-transition/selection` | `f1ff72de1a126fd8` | `verified/acceptance.csv` |
| `20261229-window-transition/wait6` | 同 `selection`，共用源码 | `complete/acceptance.csv` |
| `20261229-window-continuity/reviewed` | `1be5c7861816c5ef` | `verified/acceptance.csv` |
| `20261229-window-continuity/locked_only` | 同 `reviewed` | `verified/acceptance.csv` |
| `20261229-window-restore-e` | 同 E，读取恢复后的工作树 | `log/reproduction.json`，只做回放核验 |

历史闭环统一使用巡检组 `glass_window` 的 `77f363e1` 和 `yolo26_dsE1280.pt`。每眼 960×540，5 Hz，速度上限 0.8 m/s。包含机体摆动、VIO 和气压漂移，网络平均约 300 ms，偶发 800 ms。控制不读取评分真值。首次到位起连续 301 拍检查原格身份、左相机到玻璃中面垂距 3.90～4.15 m、横向和高度误差各不超过 10 cm、偏航误差不超过 1.5°。E 的 635 条非零自动指令没有发现错窗。

**恢复核验。** 对比 E 清单，替换了 23 个文件，另将 6 个后续模块和 7 个对应测试留在归档。恢复后的 118 项路径和内容均与 E 一致。使用封存的左右图、插件回包、姿态、时延和按键，重新运行当前工作树的识别后处理与控制。九组 2,381 拍和独立接管 F9 的 26 拍全部复现，逐拍核对四角、锁定状态、复核原因及指令。未重新运行插件推理或渲染新轨迹。两套环境各通过 621 项窗户测试。重新打包后，解压出的观测包通过 162 项测试。项目快速检查及红点轻量闭环 12/12 通过，后者只验证比赛链路。

额外运行历史基线 `tools/baseline/run_all.py --quick` 时，`judge_replay.py` 的 `sig_hva[2]` 出现浮点末位差异。在同一 Python 3.11 环境分别复跑 `3c726b82` 和 E，两份差异日志逐字节一致。未更新历史基准值。

[模块与测试目录拆分](2026-12-29-window-refactor.md)后，118 项清单保留原路径。在仓库根目录导出 `9024d081` 到临时目录核查，可避免覆盖当前工作树。后两条命令比较两轮增量，需要本机归档分支。

```bash
root="$PWD"
snapshot="$(mktemp -d)"
git archive 9024d081 -- tools/window_seed vb09/perception/window | tar -x -C "$snapshot"
(cd "$snapshot" && sha256sum --check --quiet "$root/docs/validation/2026-12-29-window-e.sha256")

git diff --stat 9024d081 0fabdef0 -- 'tools/window_seed/*.py' 'vb09/perception/window/*.py'
git diff --stat 0fabdef0 10f58972 -- 'tools/window_seed/*.py' 'vb09/perception/window/*.py'
```

**未实施的候选。** [E 版等图逐组统计](2026-12-29-window-e-gaps.csv)中，六个通过场景共 105 拍等图，61 拍有精锁。筛掉有回包或反证、正在复核、上一拍未平移、窗位不可信或超过 0.60 s 的记录，并要求预览有检测框和成功拟合，余 30 拍。其中 29 拍距末次实测曝光 0.40 s，1 拍为 0.60 s。该筛选尚未逐拍检查制动余量，不能直接推算节省的时间。后续可将 E 原版与仅在精锁后允许 0.40 s 或 0.60 s 续行的版本分开对照。
