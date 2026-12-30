# -*- coding: utf-8 -*-
"""
vb09/monitor/launcher.py —— 配置页: dry-run / 写档案 / 生成启动脚本 ~/fly.sh (模板 fly.sh.tmpl)
===============================================================================
2026-10-30 第 5 步从 flight_monitor.py 原样搬来 (tools/dev/split_monitor.py)。
"""

import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from datetime import datetime

from vb09.flight.ground_clearance_input import ground_clearance_envelope
from vb09.flight.height_config import HeightConfig
from vb09.monitor.common import SCRIPT_NODE, _no_script_msg, fp, script_for
from vb09.monitor.store import STORE
from vb09.profile import patrol


# =============================================================================
# 配置: dry-run / 写档案
# =============================================================================
_preview_lock = threading.Lock()
launcher_write_lock = threading.Lock()
# 档案名: 中文/字母/数字/_ - . 都行 (★2026-10-21 加了 "."; 以前"穿环快速2.5"这种名字在网页里读不出来,
#   表单被静默清空成代码默认值)。不许: 路径分隔符、空白、引号等 shell 特殊字符、以 . 或 - 开头、".."
NAME_RE = re.compile(r"^(?![.\-])(?!.*\.\.)[\w一-鿿\-.]{1,40}$")
SET_RE = re.compile(r"^[A-Z][A-Z0-9_]*=[^\s]+$")


@dataclass(frozen=True)
class LaunchOptions:
    """单次启动选择，不写入可复用的 .conf，尤其不能把 drive 当作下次默认值。"""
    localization: str = "vins"
    window_live: str = ""

    @classmethod
    def parse(cls, body, knobs):
        source = body.get("localization", "vins")
        mode = body.get("window_live", "")
        if source not in ("vins", "micovio"):
            raise ValueError("定位源只能选 vins 或 micovio")
        if knobs.get("target") == "窗户":
            if mode not in ("check", "drive"):
                raise ValueError("窗户必须明确选择 check 联调或 drive 实飞")
        elif mode != "":
            raise ValueError("只有窗户可用 window_live")
        return cls(source, mode)

    def flags(self):
        return ["--localization", self.localization] + (
            ["--window-live", self.window_live] if self.window_live else [])


def config_digest(knobs, sets, options=LaunchOptions()):
    """对归一化后的旋钮、set 覆盖和启动选项生成稳定摘要（不含注释时间戳），用于核对网页表单与启动脚本是否一致。"""
    if fp is None:
        return None
    canonical = fp.format_conf(knobs or {}, header=None, sets=list(sets or ()))
    canonical += "\n" + " ".join(options.flags())
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def normalize_knobs(raw):
    """网页表单 → 旋钮 dict。空值 = 不给 (用代码默认值)。"""
    if not isinstance(raw, dict):
        raise ValueError("knobs 必须是对象")
    out = {}
    for k, v in raw.items():
        if k in patrol.KEYS:
            out[k] = patrol.web_conf_field(k, v)
            continue
        spec = fp.KNOB_INDEX.get(k)
        if spec is None:
            raise ValueError("未知旋钮 %r" % k)
        if v is None or (isinstance(v, str) and v.strip() == ""):
            continue
        if spec["type"] == "float":
            try:
                f = float(v)
            except (TypeError, ValueError):
                raise ValueError("%s 需要数字, 得到 %r" % (k, v))
            if not math.isfinite(f):
                raise ValueError("%s 需要有限数字, 得到 %r" % (k, v))
            out[k] = f
        else:
            s = str(v).strip()
            if "#" in s or "\n" in s or "=" in s:
                raise ValueError("%s 不能包含 # = 或换行" % k)
            out[k] = s
    return out


def normalize_sets(raw):
    if raw is None:
        return []
    if isinstance(raw, str):
        raw = raw.splitlines()
    out = []
    for line in raw:
        line = str(line).strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("--set"):
            line = line[5:].strip()
        if line.startswith("set."):
            line = line[4:].replace(" ", "")
        if not SET_RE.match(line):
            raise ValueError("--set 行格式应为 KEY=VALUE (大写参数名, 值不含空格): %r"
                             % line)
        out.append(line)
    return out


def normalize_config(body):
    """预览、保存与生成启动脚本共用的档案输入。"""
    knobs = normalize_knobs(body.get("knobs") or {})
    if "patrol" in body:
        if any(k in knobs for k in patrol.KEYS):
            raise ValueError("巡逻参数在 patrol 和 knobs 中重复出现")
        knobs.update(patrol.web_fields(body["patrol"]))
    return knobs, normalize_sets(body.get("sets"))


def _compare_clearance_fields(ros, local, ros_env, local_env):
    """Compare explicit presence as well as normalized values for the displayed fields."""
    diffs = []
    for key, label in (
        ("enabled", "enabled"),
        ("control_limits", "control_limits_m"),
        ("ground_slant_limits", "ground_slant_limits_m"),
        ("reliable_slant_min", "reliable_slant_min_m"),
    ):
        if (label in ros) != (label in local):
            missing = "YAML" if label in ros else "ROS"
            diffs.append(f"{label} 在 {missing} 中缺失")
        elif ros_env[key] != local_env[key]:
            diffs.append(f"{label}: ROS={ros_env[key]} ≠ YAML={local_env[key]}")
    return diffs


def _sensor_preview(args, script, res):
    """仅查看监控启动时指定的文件，绝不从网页请求接受任意文件路径。"""
    if getattr(args, "no_tfmini", False):
        res.setdefault("warnings", []).append("本次启动跳过 TFmini 和净空 YAML 加载，文件仅供参考，需另行核对节点和 ROS 实际参数。")
        return
    from tfmini_plus_node import NodeConfig

    explicit = getattr(args, "tfmini_config", None)
    path = Path(explicit).expanduser() if explicit else Path(script).resolve().parent / "config/tfmini_plus.json"
    info = res.setdefault("height_sources", {})
    info.update(tfmini_config=str(path), tfmini_default=not explicit)
    values = {}
    try:
        values = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(values, dict):
            raise ValueError("配置须为 JSON 对象")
        cfg = NodeConfig(**values)
    except (OSError, ValueError, TypeError) as exc:
        minimum = values.get("min_distance_cm") if isinstance(values, dict) else None
        note = f"TFmini 配置 {path} 无效，min_distance_cm={minimum!r}，{exc}"
        if explicit:
            res.setdefault("errors", []).append(note)
            res["ok"] = False
        else:
            res.setdefault("warnings", []).append(note + "。尚未确认实际节点使用此文件。")
        return
    info.update(min_cm=cfg.min_distance_cm, max_cm=cfg.max_distance_cm, range_topic=cfg.range_topic)


def _validate_ground_window(height, env, source, info):
    gs = env["ground_slant_limits"]
    if gs is None:
        raise ValueError(f"{source} 缺少静置实测的 ground_slant_limits_m")
    if gs[0] < env["reliable_slant_min"] and (not height.active or not env["has_bootstrap"]):
        raise ValueError(f"{source} 静置斜距下限 {gs[0]:g} m 进入近端盲区，"
                         f"可靠斜距下限 {env['reliable_slant_min']:g} m，缺少可用的独立近距参考")
    if (not env["has_bootstrap"] and not info.get("tfmini_default", True) and "min_cm" in info
            and info["range_topic"] == env["range_topic"]
            and (gs[1] < info["min_cm"] / 100 or gs[0] > info["max_cm"] / 100)):
        raise ValueError(f"{source} 静置斜距 {gs[0]:g}–{gs[1]:g} m 与指定 TFmini 量程 "
                         f"{info['min_cm']}–{info['max_cm']} cm 无交集")


def _installed_ground_clearance(script, *, offline=False, yaml_path=None):
    """优先核对 ROS 中已加载的装机范围，离线时读取脚本随附的配置，并比对两份配置的关键差异。"""
    try:
        import yaml
    except ImportError as exc:
        raise ValueError("需要 PyYAML 才能核对离地观测装机配置") from exc

    ros_source = f"{SCRIPT_NODE}/ground_clearance"
    yaml_source = (os.path.expanduser(yaml_path) if yaml_path else
                   os.path.join(os.path.dirname(os.path.realpath(script)), "config", "ground_clearance.yaml"))
    ros_contents = None
    if not offline and shutil.which("rosparam"):
        try:
            result = subprocess.run(["rosparam", "get", ros_source], capture_output=True,
                                    encoding="utf-8", timeout=2)
            if result.returncode == 0:
                ros_contents = result.stdout
        except (OSError, subprocess.TimeoutExpired):
            pass

    yaml_contents = None
    try:
        with open(yaml_source, encoding="utf-8") as file:
            yaml_contents = file.read()
    except (OSError, UnicodeError):
        yaml_contents = None

    if ros_contents is not None:
        source, contents = ros_source, ros_contents
    elif yaml_contents is not None:
        source, contents = yaml_source, yaml_contents
    else:
        raise ValueError(f"无法读取离地观测装机配置 {yaml_source}")

    def parse(text, name):
        params = None
        try:
            params = yaml.safe_load(text)
            env = ground_clearance_envelope(params)
        except (yaml.YAMLError, ValueError) as exc:
            value = (f" reliable_slant_min_m={params['reliable_slant_min_m']!r}，"
                     if isinstance(params, dict) and "reliable_slant_min_m" in params else "")
            raise ValueError(f"离地观测装机配置 {name} 无效，{value}{exc}") from exc
        env.update(has_bootstrap=bool(params.get("bootstrap")),
                   range_topic=params.get("range_topic", "/vb09/tfmini_plus/range"))
        return params, env

    params, env = parse(contents, source)
    if not env["enabled"] or env["control_limits"] is None:
        raise ValueError(f"{source} 须启用离地观测并配置装机实测 control_limits_m")

    if ros_contents is None:
        return env, source, [], "not_compared"
    if yaml_contents is None:
        return env, source, [], "unavailable"
    try:
        local, local_env = parse(yaml_contents, yaml_source)
    except ValueError as exc:
        return env, source, [str(exc)], "unavailable"
    diffs = _compare_clearance_fields(params, local, env, local_env)
    return env, source, diffs, "different" if diffs else "equal"


def dry_run(args, knobs, sets, *, for_launcher=False, options=LaunchOptions()):
    """
    把旋钮 + set 写进临时档案, 跑 <飞行脚本> --dry-run --json。
    set 也写进档案 (而不是拼 --set), 预览走的就是保存后真正起飞时的同一条路径。
    """
    tmp = tempfile.mkdtemp(prefix="fm_preview_")
    try:
        with open(os.path.join(tmp, "__preview__.conf"), "w", encoding="utf-8") as f:
            f.write(fp.format_conf(knobs, header="flight_monitor 预览", sets=sets))
        task, script = script_for(args, knobs)
        if not script or not os.path.exists(script):
            return {"ok": False, "errors": [_no_script_msg(args, task)]}
        cmd = [sys.executable, "-X", "utf8", script, "--sites-dir", tmp,
               "--site", "__preview__", "--dry-run", "--json"] + options.flags()
        if for_launcher and patrol.enabled(knobs):
            cmd.append("--patrol-live")
        with _preview_lock:
            p = subprocess.run(cmd, cwd=os.path.dirname(script),
                               capture_output=True, encoding="utf-8", timeout=30)
        try:
            res = json.loads(p.stdout)
        except ValueError:
            return {"ok": False, "errors": ["dry-run 没有输出 JSON (退出码 %d)"
                                            % p.returncode],
                    "stderr": (p.stderr or p.stdout)[-3000:]}
        target = ((res.get("derived") or {}).get("mode") or {}).get("target")
        if res.get("ok") and (p.returncode or target not in ("window", "ring", "reddot")
                              or res.get("localization") != options.localization
                              or res.get("window_live", "") != options.window_live):
            return {"ok": False, "errors": ["飞行脚本未确认所选定位源或窗户模式，请核对双端版本"]}
        if res.get("ok") and patrol.enabled(knobs) and not (res.get("derived") or {}).get("patrol"):
            res["ok"] = False
            res["errors"] = ["当前校验脚本未返回巡逻航线，请检查脚本版本"]
        if res.get("ok") and for_launcher and patrol.enabled(knobs) and not res.get("patrol_live"):
            res["ok"] = False
            res["errors"] = ["当前飞行脚本未确认完成巡逻启动档案校验，请核对脚本版本"]
        if res.get("ok"):
            derived = res.get("derived") or {}
            height = HeightConfig.from_knobs(derived.get("height_protection") or res.get("knobs", knobs))
            if height.requires_range:
                try:
                    _sensor_preview(args, script, res)
                    env, source, diffs, comparison = _installed_ground_clearance(
                        script, offline=getattr(args, "fake", False),
                        yaml_path=getattr(args, "ground_clearance_config", None))
                    res.setdefault("height_sources", {}).update(
                        clearance_config=source, reliable_min_m=env["reliable_slant_min"],
                        control_limits_m=env["control_limits"], ground_slant_limits_m=env["ground_slant_limits"])
                    lo, upper = env["control_limits"]
                    res["clearance_source"] = "ros" if source == f"{SCRIPT_NODE}/ground_clearance" else "yaml"
                    res["clearance_comparison"] = comparison
                    if comparison == "unavailable":
                        res.setdefault("warnings", []).append(
                            ("；".join(diffs) if diffs else "本地 YAML 无法读取，无法与 ROS 参数比对。")
                            + " 当前采用 ROS 实时净空参数。")
                    elif diffs:
                        res["clearance_diff"] = diffs
                        res.setdefault("warnings", []).append(
                            "ROS 实时净空参数与所选装机 YAML 不一致：" + "；".join(diffs)
                        )
                    _validate_ground_window(height, env, source, res["height_sources"])
                    takeoff_h = (res.get("derived") or {}).get("takeoff_height")
                    if not isinstance(takeoff_h, (float, int)) or not math.isfinite(takeoff_h):
                        raise ValueError("校验脚本未返回有效的起飞高度")
                    if height.active and not height.takeoff_fits_clearance(takeoff_h, upper):
                        raise ValueError(f"起飞高度 {takeoff_h:g} m 与制动余量 {height.agl_margin_m:g} m "
                                         f"之和须低于装机净空上限 {upper:g} m（{source}），并预留实测静置净空")
                    gs = env.get("ground_slant_limits")
                    if derived.get("patrol") or (derived.get("switches") or {}).get("GATE_MANUAL_START", True):
                        # 静置斜距受姿态和安装偏移影响。零基准已不够才直接拒绝，
                        # 接近上限提示现场复核，解锁前用实测的垂直净空做最终判定。
                        problem = height.manual_handoff_error(takeoff_h, upper, 0.)
                        if problem:
                            raise ValueError(f"{problem}（{source}，按静置净空为零估算仍超限）")
                        if gs and height.manual_handoff_error(takeoff_h, upper, gs[1]):
                            res.setdefault("warnings", []).append(
                                f"手动激光接管接近装机净空上限 {upper:g} m，按静置斜距上端 {gs[1]:g} m "
                                "估算余量不足。机载预检会按实测净空核对。")
                    if height.primary_for("patrol") and derived.get("patrol"):
                        # 静置斜距与机体净空存在安装偏移。这里只提示，机载用实测基准独立核对。
                        for baseline in gs or (0.,):
                            warning = height.patrol_range_error(derived["patrol"], (lo, upper), baseline)
                            if warning:
                                res.setdefault("warnings", []).append("按装机静置斜距估算，" + warning)
                                break
                    if gs is not None and height.active:
                        gs_lo, gs_hi = gs
                        eff_takeoff_max = height.resolved_takeoff_max_m(takeoff_h)
                        if not height.takeoff_fits_clearance(takeoff_h, upper, baseline_m=gs_lo):
                            raise ValueError(
                                f"计入装机最低静置净空 {gs_lo:g} m 后，起飞高度 {takeoff_h:g} m 与制动余量 "
                                f"{height.agl_margin_m:g} m 之和将触及起飞净空上限（{min(upper, eff_takeoff_max):g} m），"
                                "现场预检必然拒绝"
                            )
                        if not height.takeoff_fits_clearance(takeoff_h, upper, baseline_m=gs_hi):
                            res.setdefault("warnings", []).append(
                                f"起飞高度 {takeoff_h:g} m 叠加制动余量后接近上限，若现场静置净空接近 "
                                f"{gs_hi:g} m 可能被机载预检拒绝，建议适当提高起飞净空上限或留空自动推导"
                            )
                    if height.agl_mode == "启用":
                        _, targets = height.recovery()
                        for side, bound, target in zip(("下限", "上限"), (height.lower, height.upper), targets):
                            if bound is None:
                                continue
                            if not lo + height.agl_margin_m < bound < upper - height.agl_margin_m:
                                raise ValueError(
                                    f"飞行净空{side} {bound:g} m 与制动余量 {height.agl_margin_m:g} m "
                                    f"超出装机可靠测距范围 [{lo:g}, {upper:g}] m（{source}）"
                                )
                            if not lo < target < upper:
                                raise ValueError(
                                    f"飞行净空{side}恢复目标 {target:.3f} m 须位于装机可靠测距范围 "
                                    f"({lo:.3f}, {upper:.3f}) m 内（{source}）"
                                )
                    if height.laser_landing and not lo + 0.15 <= height.agl_land_handoff_m < upper - 0.10:
                        raise ValueError(
                            f"降落交接净空 {height.agl_land_handoff_m:g} m 须高于装机近距下限至少 0.15 m"
                            f"（≥ {lo + 0.15:.2f} m）并低于远端上限至少 0.10 m（{source}）"
                        )
                except ValueError as exc:
                    res["ok"] = False
                    res.setdefault("errors", []).append(str(exc))
        res["stderr"] = (p.stderr or "")[-2000:]
        res["exit_code"] = p.returncode
        res["script"] = os.path.basename(script)
        return res
    except subprocess.TimeoutExpired:
        return {"ok": False, "errors": ["dry-run 超时"]}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def launch_conflict(args, options):
    if getattr(args, "fake", False):
        return None
    snapshot = STORE.snapshot()
    source = snapshot.get("startup_localization")
    if source != options.localization and (source or options.localization == "micovio"):
        return "机载启动定位为 %s，所选为 %s。请在落地上锁后核对启动脚本，网页不会切换定位。" % (
            source or "未知", options.localization)
    if snapshot["script_alive"]:
        actual = (snapshot["telemetry"] or {}).get("localization") or {}
        if actual.get("source") and actual["source"] != options.localization:
            return "当前飞行脚本定位为 %s，与所选定位不一致" % actual["source"]
    return None


def preview_config(args, knobs, sets, options=LaunchOptions()):
    result = dry_run(args, knobs, sets, options=options)
    result["validation_mode"] = "dry-run"
    result["monitor_mode"] = "fake" if getattr(args, "fake", False) else "ros"
    result["config_digest"] = config_digest(knobs, sets, options)
    if result.get("ok") and patrol.enabled(knobs):
        live = dry_run(args, knobs, sets, for_launcher=True, options=options)
        result["launcher_ok"] = bool(live.get("ok"))
        result["launcher_errors"] = live.get("errors", [])
        for key in ("warnings", "clearance_source", "clearance_diff", "clearance_comparison", "height_sources"):
            if key in live:
                result["launcher_" + key] = live[key]
    conflict = launch_conflict(args, options)
    if conflict:
        result["launcher_ok"] = False
        result.setdefault("launcher_errors", []).append(conflict)
    return result


def script_cmd(args, tail="", script=None):
    """飞行脚本的启动命令(带 cd, 复制到任何目录下的 SSH 窗口里都能直接跑)。"""
    script = script or args.script
    if not script:
        return "cd ~/<目录> && python3 stageNN_<任务>.py"
    d = os.path.dirname(script)
    home = os.path.expanduser("~")
    if d == home or d.startswith(home + os.sep):
        d = "~" + d[len(home):]
    return ("cd %s && python3 %s %s" % (d, os.path.basename(script), tail)).rstrip()


def default_config(args):
    """代码默认值的 dry-run 结果, 脚本启动前给页面作参考。"""
    if fp is None or not args.script or not os.path.exists(args.script):
        return None
    cmd = [sys.executable, "-X", "utf8", args.script, "--dry-run", "--json",
           "--sites-dir", args.sites_dir]
    try:
        p = subprocess.run(cmd, cwd=os.path.dirname(args.script),
                           capture_output=True, encoding="utf-8", timeout=30)
        res = json.loads(p.stdout)
    except Exception as e:
        print("[monitor] 取代码默认配置失败: %s" % e)
        return None
    return {"t": time.time(), "src": "代码默认值 (脚本还没启动, 仅供参考)",
            "task": res.get("task"),     # 脚本没跑时网页靠它选布局 (INTERFACE_gate §4)
            "knobs": {}, "lines": res.get("lines", []),
            "warnings": res.get("warnings", []) + res.get("errors", []),
            "derived": res.get("derived"), "params": res.get("params", {}),
            "origin": None, "log_dir": None}


def save_site(args, body):
    name = str(body.get("name", "")).strip()
    if not NAME_RE.match(name) or name.startswith("__"):
        return 400, {"ok": False, "error": "档案名只能用中文/字母/数字/_/-, 1~40 字"}
    s = STORE.snapshot()
    armed = bool(s["mavros"].get("armed")) or bool(
        s["script_alive"] and (s["telemetry"] or {}).get("air"))
    if armed:
        return 409, {"ok": False, "error": "飞机已解锁/在空中 —— 飞行中不写档案"}
    try:
        knobs, sets = normalize_config(body)
        options = LaunchOptions.parse(body, knobs)
    except ValueError as e:
        return 400, {"ok": False, "error": str(e)}
    patrol_live = patrol.enabled(knobs)
    with_launcher = bool(body.get("launcher"))
    res = dry_run(args, knobs, sets, for_launcher=with_launcher, options=options)
    if not res.get("ok"):
        return 422, {"ok": False, "error": "校验不通过, 不保存",
                     "errors": res.get("errors", [])}
    conflict = launch_conflict(args, options) if with_launcher else None
    if conflict:
        return 409, {"ok": False, "error": conflict}
    d = os.path.expanduser(args.sites_dir)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, name + ".conf")
    if os.path.exists(path):
        if not body.get("overwrite"):
            return 409, {"ok": False, "error": "档案 %s 已存在 (勾选覆盖, 或换个名字)"
                                               % name, "exists": True}
        shutil.copy2(path, path + ".bak")
    header = "由 flight_monitor 网页生成 %s" % datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(fp.format_conf(knobs, header=header, sets=sets))
    os.replace(tmp, path)
    script = script_for(args, knobs)[1]
    STORE.add_event("INFO", "已保存现场档案 %s" % name, "monitor")
    tail = "--sites-dir %s --site %s" % (shlex.quote(os.path.abspath(d)), shlex.quote(name))
    cmd = script_cmd(args, tail + " " + " ".join(options.flags()), script)
    out = {"ok": True, "path": path, "dry_run_command": cmd + " --dry-run"}
    if patrol_live:
        out.update(patrol_enabled=True, patrol_check_command=cmd + " --patrol-live --dry-run")
    elif not options.window_live:
        out["command"] = cmd
    if with_launcher:
        out["launcher"] = write_launcher(args, name, conf=path, script=script, patrol_live=patrol_live,
                                         options=options, target=res["derived"]["mode"]["target"])
    return 200, out


# ★2026-10-12: 「只生成启动脚本, 不存档案」—— 临时测试用。
#   配置写到档案目录**外面**的一个固定位置 (每次覆盖), 不会在档案列表里多出一堆副本。
#   fly.sh 的自查照旧: 这份临时配置被别人 (另一台电脑再点一次) 覆盖了 → sha 对不上 → 要 yes。
TEMP_SITE = "临时配置"
TEMP_DIR = os.path.expanduser("~/.flight_monitor/tmp_site")


def _flying():
    s = STORE.snapshot()
    return bool(s["mavros"].get("armed")) or bool(
        s["script_alive"] and (s["telemetry"] or {}).get("air"))


def temp_launcher(args, body):
    if _flying():
        return 409, {"ok": False, "error": "飞机已解锁/在空中 —— 飞行中不生成启动脚本"}
    try:
        knobs, sets = normalize_config(body)
        options = LaunchOptions.parse(body, knobs)
    except ValueError as e:
        return 400, {"ok": False, "error": str(e)}
    res = dry_run(args, knobs, sets, for_launcher=True, options=options)
    if not res.get("ok"):
        return 422, {"ok": False, "error": "校验不通过, 不生成",
                     "errors": res.get("errors", [])}
    conflict = launch_conflict(args, options)
    if conflict:
        return 409, {"ok": False, "error": conflict}
    os.makedirs(TEMP_DIR, exist_ok=True)
    path = os.path.join(TEMP_DIR, TEMP_SITE + ".conf")
    base = str(body.get("base") or "").strip()
    header = ("临时配置 —— 网页「只生成启动脚本」写的, 没有存为档案 (下次生成会覆盖)\n"
              "%s%s" % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        ("  基于档案 %s" % base) if base else "  基于代码默认值"))
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(fp.format_conf(knobs, header=header, sets=sets))
    os.replace(tmp, path)
    return 200, {"ok": True, "path": path,
                 "launcher": write_launcher(args, TEMP_SITE, conf=path, temp=True,
                                            script=script_for(args, knobs)[1],
                                            patrol_live=patrol.enabled(knobs), options=options,
                                            target=res["derived"]["mode"]["target"])}


# =============================================================================
# 启动脚本 (~/fly.sh): 网页生成, 在普通 SSH 终端里直接运行
# =============================================================================
# 运行时先自查三件事, 任何一件不对就打印警告 + 档案内容, 要求输入 yes 才起飞:
#   · 生成超过 --launcher-max-age 秒 (默认 60) —— 防止拿上一场 / 早上那套配置飞
#   · 档案在生成之后被改过 (sha256 对不上) —— 现在生效的不是网页上预览过的那套
#   · 飞行脚本在生成之后被改过 (更新过代码、flight.py 软链接换了目标)
# 档案或飞行脚本不存在 → 直接拒绝。最后用 exec 把终端交给 python:
# SSH 断开时飞行脚本要能收到 stdin EOF 才会自动降落, 中间不能隔一层 bash。
# 时间戳用的是飞机自己的时钟 (生成和运行都在飞机上), 不需要和笔记本对时。
# 2026-10-30: 模板正文搬到同目录 fly.sh.tmpl (原样, 占位符 @@名字@@)
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fly.sh.tmpl"),
          encoding="utf-8", newline="") as _f:
    LAUNCHER_TMPL = _f.read()


def _sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _tilde(p):
    home = os.path.expanduser("~")
    return "~" + p[len(home):] if p == home or p.startswith(home + os.sep) else p


def write_launcher(args, name, conf=None, temp=False, script=None, *, patrol_live=False,
                   options=LaunchOptions(), target=None):
    """按档案 name 生成启动脚本。调用方负责先校验档案 (dry-run 通过)。
    conf/temp: 临时配置 (不在档案目录里, 见 temp_launcher)。
    script: 用哪个飞行脚本 (按档案的任务选, 见 script_for); 不给 = 默认任务的脚本。"""
    script = os.path.abspath(script or args.script)
    conf = os.path.abspath(conf or os.path.join(os.path.expanduser(args.sites_dir), name + ".conf"))
    path = os.path.expanduser(args.launcher)
    now = time.time()
    vals = {
        "GEN_STR": datetime.fromtimestamp(now).strftime("%Y-%m-%d %H:%M:%S"),
        "GEN_TS": str(int(now)),
        "MAX_AGE": str(int(args.launcher_max_age)),
        "SITE": name, "CONF": conf, "SCRIPT_PATH": script,
        "LAUNCHER": _tilde(path),
        "Q_SITE": shlex.quote(name), "Q_CONF": shlex.quote(conf),
        "Q_SITES": shlex.quote(os.path.dirname(conf)),
        "CONF_SHA": _sha256(conf), "SCRIPT_SHA": _sha256(script),
        "Q_DIR": shlex.quote(os.path.dirname(script)),
        "Q_SCRIPT": shlex.quote(os.path.basename(script)),
        "TEMP": "1" if temp else "0",
        "LOCALIZATION": options.localization, "WINDOW_LIVE": options.window_live,
        "TARGET": shlex.quote(target or ""),
        "REQUIRE_SOURCE": "1" if options.localization == "micovio" or STORE.snapshot().get("startup_localization") else "0",
        "PATROL_LIVE": "1" if patrol_live else "0",
    }
    text = LAUNCHER_TMPL
    for k, v in vals.items():
        text = text.replace("@@%s@@" % k, v)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    os.chmod(tmp, 0o755)
    os.replace(tmp, path)
    STORE.add_event("INFO", "已生成启动脚本 %s (%s)" % (
        _tilde(path), "临时配置, 未存档案" if temp else "档案 " + name), "monitor")
    return {"path": path, "command": _tilde(path), "gen_ts": now, "site": name, "temp": temp,
            "patrol_live": patrol_live, "localization": options.localization,
            "target": target, "window_live": options.window_live}


def launcher_status(args):
    """读出现有启动脚本的元数据, 并像它运行时一样判断是否会警告。"""
    path = os.path.expanduser(args.launcher)
    st = {"exists": False, "path": path, "command": _tilde(path),
          "max_age": args.launcher_max_age, "now": time.time()}
    if not os.path.exists(path):
        return st
    meta = {}
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                m = re.match(r"^(GEN_TS|SITE|CONF|CONF_SHA|SCRIPT_DIR|SCRIPT|SCRIPT_SHA|TEMP|PATROL_LIVE|LOCALIZATION|WINDOW_LIVE|TARGET)=(.*)$",
                             line.rstrip("\n"))
                if m:
                    meta[m.group(1)] = m.group(2).strip("'")
    except OSError as e:
        st["error"] = str(e)
        return st
    if "GEN_TS" not in meta:
        st["error"] = "不是网页生成的启动脚本"
        return st
    st.update(exists=True, site=meta.get("SITE"), gen_ts=float(meta["GEN_TS"]),
              localization=meta.get("LOCALIZATION"), window_live=meta.get("WINDOW_LIVE", ""),
              target=meta.get("TARGET"), temp=meta.get("TEMP") == "1", patrol_live=meta.get("PATROL_LIVE") == "1")
    conf = meta.get("CONF", "")
    scr = os.path.join(meta.get("SCRIPT_DIR", ""), meta.get("SCRIPT", ""))
    st["conf_missing"] = not os.path.exists(conf)
    st["conf_changed"] = (not st["conf_missing"]) and _sha256(conf) != meta.get("CONF_SHA")
    st["script_missing"] = not os.path.exists(scr)
    st["script_changed"] = (not st["script_missing"]) and _sha256(scr) != meta.get("SCRIPT_SHA")
    st["script"] = scr
    if not st["conf_missing"] and fp is not None:
        try:
            with open(conf, encoding="utf-8") as cf:
                k_conf, s_conf, e_conf = fp.parse_conf_text(cf.read(), conf)
            if not e_conf:
                st["config_digest"] = config_digest(k_conf, s_conf, LaunchOptions.parse(st, k_conf))
        except (OSError, ValueError):
            pass
    return st


def regen_launcher(args, body):
    """按已保存的档案重新生成启动脚本 (先重新跑一遍 dry-run 校验)。"""
    name = str(body.get("name", "")).strip()
    if not NAME_RE.match(name) or name.startswith("__"):
        return 400, {"ok": False, "error": "档案名不合法"}
    if _flying():
        return 409, {"ok": False, "error": "飞机已解锁/在空中 —— 飞行中不生成启动脚本"}
    temp = bool(body.get("temp"))
    knobs, sets, path, errs = fp.load_site(name, TEMP_DIR if temp else args.sites_dir)
    if errs:
        return 422, {"ok": False, "error": "档案读不懂", "errors": errs}
    try:
        options = LaunchOptions.parse(body, knobs or {})
    except ValueError as e:
        return 400, {"ok": False, "error": str(e)}
    conflict = launch_conflict(args, options)
    if conflict:
        return 409, {"ok": False, "error": conflict}
    res = dry_run(args, knobs or {}, sets or [], for_launcher=True, options=options)
    if not res.get("ok"):
        return 422, {"ok": False, "error": "校验不通过, 不生成", "errors": res.get("errors", [])}
    if "config_digest" in body and body["config_digest"] != config_digest(knobs, sets, options):
        return 409, {"ok": False, "error": "档案或启动选项在预览后已变更，请重新核对"}
    return 200, {"ok": True, "launcher": write_launcher(
        args, name, conf=path, temp=temp, script=script_for(args, knobs or {})[1],
        patrol_live=patrol.enabled(knobs or {}), options=options, target=res["derived"]["mode"]["target"])}
