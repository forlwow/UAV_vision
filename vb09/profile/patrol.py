# -*- coding: utf-8 -*-
"""巡逻档案校验和离线航线预览。坐标以 A 为原点，Z 为相对高度。"""

import json
import math
import re


KEYS = ("patrol_enabled", "patrol_plan")
TERMINAL_ONLY = "巡逻请用 --dry-run 预览，实飞需在独立终端显式指定 --patrol-live"
REVIEW_TIMEOUT_S = 30
MIN_DWELL_S = 0.5
MAX_DWELL_S = 2.0
HARD_MAX_DWELL_S = 30.0
HARD_MAX_SPEED_MPS = 5.0
HARD_MAX_TURN_RATE_DEG_S = 90.0
MODE_LABELS = {"dock": "停靠", "dash": "冲刺", "shadow": "影子"}
SCHEMA = {
    "version": 1,
    "target": "reddot",
    "mode": "dock",
    "modes": ["dock", "dash", "shadow"],
    "review_timeout_s": REVIEW_TIMEOUT_S,
    "dwell_range_s": [MIN_DWELL_S, MAX_DWELL_S],
    "defaults": {
        "speed_mps": 1.0,
        "scan_step_deg": 45,
        "dwell_s": 1.5,
        "select_timeout_s": REVIEW_TIMEOUT_S,
    },
}
_COMMENT_OR_STRING = re.compile(r'"(?:\\.|[^"\\])*"|#.*$')


def plan_text(value):
    """保留单行计划原文，允许 JSON 字符串内的 # 和 JSON 后的档案注释。"""
    return _COMMENT_OR_STRING.sub(lambda m: "" if m[0].startswith("#") else m[0], value).strip()


def enabled(knobs):
    return knobs.get("patrol_enabled", "false").lower() == "true"


def flag_errors(knobs):
    if knobs.get("patrol_enabled", "false").lower() not in ("true", "false"):
        return ["patrol_enabled 只能是 true 或 false"]
    return []


def web_conf_field(key, value):
    """允许网页回传档案中的单行原文，包括未启用的无效计划。"""
    if not isinstance(value, str) or len(value.strip().splitlines()) > 1:
        raise ValueError(f"{key} 需要单行文本")
    return plan_text(value) if key == "patrol_plan" else value.split("#", 1)[0].strip()


def web_fields(value):
    """将网页请求的结构化巡逻项转为同一份 .conf 输入。"""
    if not isinstance(value, dict) or set(value) - {"enabled", "plan"}:
        raise ValueError("patrol 必须是包含 enabled 和可选 plan 的对象")
    if not isinstance(value.get("enabled"), bool):
        raise ValueError("patrol.enabled 需要 true 或 false")
    fields = {"patrol_enabled": str(value["enabled"]).lower()}
    plan = value.get("plan")
    if plan is not None:
        if not isinstance(plan, dict):
            raise ValueError("patrol.plan 必须是对象")
        try:
            fields["patrol_plan"] = json.dumps(plan, allow_nan=False, separators=(",", ":"))
        except (ValueError, RecursionError) as exc:
            raise ValueError("patrol.plan 需要有限数值和有效 JSON") from exc
    return fields


def _object(value, fields, name):
    if not isinstance(value, dict):
        raise ValueError(f"{name} 必须是对象")
    unknown = sorted(value.keys() - fields)
    if unknown:
        raise ValueError(f"{name} 有未知字段 {', '.join(unknown)}")


def _unique_keys(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"patrol_plan 有重复字段 {key!r}")
        obj[key] = value
    return obj


def _number(value, name):
    if type(value) in (int, float):
        try:
            number = float(value)
            if math.isfinite(number):
                return number
        except OverflowError:
            pass
    raise ValueError(f"{name} 需要有限数字")


def _scan_fields(raw, defaults, name, warnings=None):
    step = _number(raw.get("scan_step_deg", defaults["scan_step_deg"]), f"{name}.scan_step_deg")
    dwell = _number(raw.get("dwell_s", defaults["dwell_s"]), f"{name}.dwell_s")
    if step not in (45, 90):
        raise ValueError(f"{name}.scan_step_deg 只能是 45 或 90")
    if not 0.0 <= dwell <= HARD_MAX_DWELL_S:
        raise ValueError(f"{name}.dwell_s 必须在 [0, {HARD_MAX_DWELL_S:g}] s 内")
    if warnings is not None and "dwell_s" in raw:
        if dwell < MIN_DWELL_S:
            warnings.append(f"{name}.dwell_s={dwell:g} s 低于建议值 {MIN_DWELL_S:g} s，可能来不及积累足够识别帧")
        elif dwell > MAX_DWELL_S:
            warnings.append(f"{name}.dwell_s={dwell:g} s 高于建议值 {MAX_DWELL_S:g} s，单点扫视耗时会拉长")
    return {"scan_step_deg": int(step), "dwell_s": dwell}


def profile_preview(text, cfg, *, return_warnings=False):
    """将档案派生值转成路线校验需要的边界。"""
    mode = cfg["MISSION_MODE"]
    if cfg["TARGET_KIND"] != SCHEMA["target"] or mode not in SCHEMA["modes"]:
        raise ValueError("patrol_enabled=true 需要 target = 红点 和生效的 mode = 停靠 / 冲刺 / 影子")
    warnings = []
    # 巡逻推荐航速上限按冲刺前包络 (GATE_PRE_VEL_LIM) 参考，不随 dash 模式冲刺速度放大
    speed_warn_limit = cfg.get("GATE_PRE_VEL_LIM") or cfg["PHASE_ENVELOPE"]["gate"][1]
    route = preview(
        text,
        radius=cfg["GATE_XY_MAX"],
        height_range=(cfg["TELEOP_DZ_MIN"], cfg["TELEOP_DZ_MAX"]),
        target_height_range=(cfg["GATE_Z_MIN_DZ"], cfg["GATE_Z_MAX_DZ"]),
        takeoff_height=cfg["TAKEOFF_HEIGHT"],
        speed_limit=speed_warn_limit,
        rate_limit=math.degrees(cfg["GATE_YAW_RATE"]),
        next_mode=mode,
        warnings=warnings,
    )
    return (route, warnings) if return_warnings else route


def preview(text, *, radius, height_range, takeoff_height, speed_limit, rate_limit,
            next_mode="dock", warnings=None, target_height_range=None):
    """编译场地坐标下的去程、原路回程和时间估计。"""
    if not text:
        raise ValueError("patrol_enabled=true 需要填写 patrol_plan")
    try:
        raw = json.loads(text, object_pairs_hook=_unique_keys)
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("patrol_plan 需要单行 JSON 对象") from exc
    _object(raw, {"version", "heading_reference", "site_yaw_enu_deg", "speed_mps", "scan_step_deg", "dwell_s",
                  "turn_rate_deg_s", "select_timeout_s", "confirm_hover_s", "waypoints"}, "patrol_plan")
    if type(raw.get("version")) is not int or raw["version"] != SCHEMA["version"]:
        raise ValueError("patrol_plan.version 必须为 1")
    heading_reference = raw.get("heading_reference", "site")
    if heading_reference not in ("site", "takeoff_heading"):
        raise ValueError("patrol_plan.heading_reference 需要 site（起飞点指向地面参考点）或 takeoff_heading（起飞点静置时的机头方向）")
    yaw = None
    if heading_reference == "site":
        yaw = _number(raw.get("site_yaw_enu_deg"), "起飞点指向地面参考点的角度（ENU °，patrol_plan.site_yaw_enu_deg）") % 360
    defaults = SCHEMA["defaults"]
    speed = _number(raw.get("speed_mps", defaults["speed_mps"]), "patrol_plan.speed_mps")
    if not 0 < speed <= HARD_MAX_SPEED_MPS:
        raise ValueError(f"patrol_plan.speed_mps 必须大于 0 且 ≤ {HARD_MAX_SPEED_MPS:g} m/s")
    if warnings is not None and speed > speed_limit:
        warnings.append(f"patrol_plan.speed_mps={speed:g} m/s 超过建议巡逻速度上限 {speed_limit:g} m/s，请核对定位与刹车空间")
    rate = _number(raw.get("turn_rate_deg_s", rate_limit), "patrol_plan.turn_rate_deg_s")
    if not 0 < rate <= HARD_MAX_TURN_RATE_DEG_S:
        raise ValueError(f"patrol_plan.turn_rate_deg_s 必须大于 0 且 ≤ {HARD_MAX_TURN_RATE_DEG_S:g} °/s")
    if warnings is not None and rate > rate_limit + 1e-6:
        warnings.append(f"patrol_plan.turn_rate_deg_s={rate:g} °/s 超过档案默认偏航上限 {rate_limit:.1f} °/s，"
                        "快速旋转可能影响 VINS 跟踪稳定性")
    timeout = raw.get("select_timeout_s", defaults["select_timeout_s"])
    if timeout is not None:
        timeout = _number(timeout, "patrol_plan.select_timeout_s")
        if timeout <= 0:
            raise ValueError("patrol_plan.select_timeout_s 必须为正数或 null")
    if "confirm_hover_s" in raw and raw["confirm_hover_s"] is not None:
        _number(raw["confirm_hover_s"], "patrol_plan.confirm_hover_s")
        if warnings is not None:
            warnings.append("patrol_plan.confirm_hover_s 已废弃：确认红点后将直接进入当前档案所选模式")
    scan = _scan_fields(raw, defaults, "patrol_plan", warnings=warnings)
    if not isinstance(raw.get("waypoints"), list) or not raw["waypoints"]:
        raise ValueError("patrol_plan.waypoints 需要至少一个航点")

    z_min, z_max = height_range
    origin = dict(id="A", x_m=0.0, y_m=0.0, z_m=takeoff_height)
    ids = {"A"}
    points = []
    for index, entry in enumerate(raw["waypoints"], 1):
        name = f"patrol_plan.waypoints[{index}]"
        _object(entry, {"id", "x_m", "y_m", "z_m", "look_yaw_deg", "scan_step_deg", "dwell_s"}, name)
        ident = entry.get("id")
        if not isinstance(ident, str) or not ident.strip() or not ident.isprintable():
            raise ValueError(f"{name}.id 需要非空文本")
        ident = ident.strip()
        if ident in ids:
            raise ValueError(f"{name}.id {ident!r} 重复或与起飞点 A 同名")
        ids.add(ident)
        name += f" ({ident})"
        point = {key: _number(entry.get(key), f"{name}.{key}") for key in ("x_m", "y_m", "z_m")}
        if math.hypot(point["x_m"], point["y_m"]) > radius:
            raise ValueError(f"{name} 超出 A 周围 {radius:g} m 的水平范围")
        if not z_min <= point["z_m"] <= z_max:
            raise ValueError(f"{name}.z_m 必须在 [{z_min:g}, {z_max:g}] m 内")
        if (warnings is not None and target_height_range is not None
                and not target_height_range[0] <= point["z_m"] <= target_height_range[1]):
            warnings.append(
                f"{name}.z_m={point['z_m']:g} m 超出目标瞄点高度带 "
                f"[{target_height_range[0]:g}, {target_height_range[1]:g}] m（巡航允许，但交接后的目标识别仍按瞄点高度带过滤）"
            )
        point.update(id=ident, **_scan_fields(entry, scan, name, warnings=warnings))
        if "look_yaw_deg" in entry:
            point["look_yaw_deg"] = _number(entry["look_yaw_deg"], f"{name}.look_yaw_deg") % 360
        points.append(point)

    if not z_min <= origin["z_m"] <= z_max:
        raise ValueError(f"patrol_plan 起飞点 A 的接入高度必须在 [{z_min:g}, {z_max:g}] m 内")
    if (warnings is not None and target_height_range is not None
            and not target_height_range[0] <= origin["z_m"] <= target_height_range[1]):
        warnings.append(
            f"起飞点 A 高度 {origin['z_m']:g} m 超出目标瞄点高度带 "
            f"[{target_height_range[0]:g}, {target_height_range[1]:g}] m（巡航允许，后续目标识别仍按瞄点高度带过滤）"
        )
    # 当前版本正常巡逻结束统一在终点原地降落（返航功能暂缓），航程仅计去程。
    outbound = [origin] + points
    axes = [(p["x_m"], p["y_m"], p["z_m"]) for p in outbound]
    distance = sum(math.dist(a, b) for a, b in zip(axes, axes[1:]))
    transit = distance / speed
    observation = sum(360 / rate + 360 / p["scan_step_deg"] * p["dwell_s"] for p in points)
    if not all(map(math.isfinite, (transit, observation))):
        raise ValueError("patrol_plan 的速度或偏航速率过小，无法计算路线耗时")
    return {
        "version": SCHEMA["version"], "preview_only": True, "terrain_clearance_checked": False,
        "heading_reference": heading_reference, "site_yaw_enu_deg": yaw,
        "speed_mps": speed, "turn_rate_deg_s": rate, "select_timeout_s": timeout,
        "review_timeout_s": REVIEW_TIMEOUT_S, "next_mode": next_mode,
        "landing_policy": "land_in_place", **scan,
        "waypoints": points, "outbound": outbound, "return_route": [],
        "xy_limit_m": radius, "height_range_m": [z_min, z_max], "distance_m": distance,
        "max_radius_m": max(math.hypot(x, y) for x, y, _ in axes),
        "transit_s": transit, "observation_s": observation,
    }


def summary_lines(route):
    outbound = " → ".join(point["id"] for point in route["outbound"])
    heading = ("起飞点静置时的机头方向" if route["heading_reference"] == "takeoff_heading"
               else f"从起飞点指向所选地面参考点（ENU {route['site_yaw_enu_deg']:g}°）")
    mode_label = MODE_LABELS.get(route.get("next_mode", "dock"), route.get("next_mode", "dock"))
    return [
        f"巡逻路线（去程）：{outbound}，终点原地降落（当前版本暂不返航）",
        f"航点使用起飞点局部坐标系。X 轴正方向是{heading}，面向该方向时左侧为 Y 轴正方向。",
        f"总航程 {route['distance_m']:.2f} m，最大半径 {route['max_radius_m']:.2f} m，"
        f"巡航约 {route['transit_s']:.1f} s，观察约 {route['observation_s']:.1f} s",
        f"扫描转速 {route['turn_rate_deg_s']:g} °/s，默认每档停留 {route['dwell_s']:g} s，"
        f"终端确认时限 {route['review_timeout_s']:g} s，确认后直接进入{mode_label}模式",
        "航点高度以起飞点为基准，离地净空待评估",
    ]


def live_errors(route, cfg):
    """实飞档案与离线预演档案共用格式，机载定位能力单独校验。"""
    errors = []
    if route["heading_reference"] != "takeoff_heading":
        errors.append("巡逻实飞当前需要按起飞时的机头方向定义航线，场地参考点方向仍可用于离线预演")
    if not math.isfinite(cfg["GATE_REPO_LEASH"]) or cfg["GATE_REPO_LEASH"] <= 0:
        errors.append("巡逻实飞需要有限且为正的航段设定点领先上限 GATE_REPO_LEASH")
    return errors


def live_route(report):
    """只向飞控暴露已经过实飞校验的计划。"""
    if report and report.get("patrol_live"):
        return report["derived"]["patrol"]
    return None
