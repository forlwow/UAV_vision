# E 版单窗模块拆分与九组录像回放

**九组 2,381 拍及 F9 接管 26 拍均与 E 版记录一致。** 其中原先能在 4 m 连续停稳 60 s 的仍是 6 组。J2、J3 复核超时，J4 确认过期。本次验证同一输入下的决策，未重跑插件推理、生成新轨迹或连接实机。

## 版本和审查范围

对比拆分前的 `6bfb4ad` 与任务拆分 `c398b65`、测试迁移 `ba50c7b`。拆分前的单窗代码对应[原始 E 版及 118 项清单](2026-12-29-window-restore-e.md)。[参数](2026-12-29-window-e.json)、检测窗口、指令生成器与实飞入口均未修改。

- [WindowMission](../../vb09/perception/window/mission.py) 仍按原顺序处理交接、预览否决、复核和首次到位停车。[状态与证据](../../vb09/perception/window/mission_state.py)管理原窗身份与安全检查，[复核](../../vb09/perception/window/mission_review.py)处理迟到回包、时限和投票。连排窗弱证据按降级后的来源统计，不能更新运动授权。
- [Association](../../vb09/perception/window/association.py) 仍负责逐帧匹配。[参考管理](../../vb09/perception/window/association_reference.py)负责点选、投影、更新和撤销，[连排窗判断](../../vb09/perception/window/association_rows.py)单独处理整格与碎框竞争。公开导入路径和方法签名不变。
- [测试目录](../../tools/window_seed/tests/README.md)按五组存放 63 个文件。按测试文件、类名和方法名对照，拆分前后均为相同的 621 项，原断言全部保留。独立观测包内 64 个文件的路径保持一致，解压后 162 项通过。另有 5 项跟踪测试通过。项目本地快速检查及红点轻量闭环 12/12 通过。

## 逐拍核对

使用[原九组 E 版闭环](2026-12-29-window-rollback.md)封存的左右图、巡检插件 `77f363e1` 的回包、位姿、延迟、点选和按键。每眼 960×540，5 Hz。使用 Python 3.11.17、OpenCV 5.1.0、NumPy 2.4.6。以 `--dry-run` 运行宿主，真值不进入识别或控制。核对左右四角、窗格关联、来源帧、视差、观测、状态、复核原因、锁和身份快照、指令等字段。发现差异时记录首个不一致帧。

| 场景 | 一致拍数 / 总拍数 | 原记录结果 |
| --- | ---: | --- |
| D5 | 363 / 363 | 停稳 60 s |
| D7 | 355 / 355 | 停稳 60 s |
| D8 | 389 / 389 | 停稳 60 s |
| J1 | 365 / 365 | 停稳 60 s，期间有短时失锁后恢复 |
| J2 | 54 / 54 | `recheck_timeout` |
| J3 | 49 / 49 | `recheck_timeout` |
| J4 | 44 / 44 | `confirmation_expired` |
| J5 | 368 / 368 | 停稳 60 s |
| J6 | 394 / 394 | 停稳 60 s |
| F9 | 26 / 26 | 独立接管检查，不计入九组 |

## 本机复现

从主仓库的 E 版工作树根目录运行。需要本机 `UAV_sim3d` 的归档和上述 Python 环境。下面的命令只读原录像，结果写入新建的临时目录。

```bash
runs="$HOME/project/UAV_sim3d/runs"
base="$runs/20261229-window-rollback/selected"
out="$(mktemp -d)"
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python "$base/scripts/compare_final.py" --dry-run --out "$out/decisions.json" "$base"/closed/lane?/run_*/
```

本次输出保存在 `UAV_sim3d/runs/20261229-window-refactor-e/`。其中 `source.sha256` 记录拆分后的 128 个 Python 文件，`replay.log` 记录逐组核验结果，`reproduction.json` 和拆分前 `20261229-window-restore-e/log/reproduction.json` 内容一致。归档录像与仿真脚本只留在本机。
