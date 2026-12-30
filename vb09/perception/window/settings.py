"""窗户离线任务档案。运行时与监控网页使用相同的默认值、范围和联动检查。"""
import json
import math
from dataclasses import dataclass, field, fields

from .config import WindowConfig


def _param(default, group, label, help_text, unit="", lo=None, hi=None, choices=None):
    return field(default=default, metadata=dict(group=group, label=label, help=help_text,
                                               unit=unit, min=lo, max=hi, choices=choices))


@dataclass(frozen=True)
class WindowSettings:
    mode: str = _param("visual", "常用", "联调阶段", "仅观测时只记录定位结果。视觉抵近还需在终端逐次确认。",
                       choices={"observe": "仅观测", "visual": "视觉抵近"})
    target_m: float = _param(4., "常用", "停靠垂距", "从左目光心到窗面的垂直距离，到位后保持。", "m", 4., 29.)
    handoff_min_m: float = _param(7., "常用", "交接下限", "比此距离更近时禁止开始抵近。", "m", 4., 29.)
    handoff_max_m: float = _param(10., "常用", "交接上限", "比此距离更远时继续观测，等待进入交接区。", "m", 4., 29.)
    max_speed_mps: float = _param(.8, "常用", "速度上限", "限制抵近及悬停修正的合速度指令。越低，接管时需要的刹停距离通常越短。", "m/s", .05, .8)
    conf: float = _param(.01, "常用", "检测置信度", "过滤低分 YOLO 框。调高可减少误报，也可能漏掉远窗。", "", 0., 1.)

    weight: str = _param("", "巡检组插件", "模型权重", "填写地面电脑上的权重路径。留空沿用 GLASS_WEIGHT 或插件默认值。")
    imgsz: int = _param(640, "巡检组插件", "推理尺寸", "使用 32 的整数倍。尺寸越大计算量通常越高。", "px", 32, 4096)
    box_iou: float = _param(.3, "巡检组插件", "框角重叠率", "插件筛选四角外接框与 YOLO 框的最小交并比。单格确认另设 0.45 下限，取两者中更高的值。", "", 0., 1.)

    patrol_hits: int = _param(3, "巡逻暂停", "所需命中数", "同一候选在统计帧内至少出现这么多次才触发暂停。", "帧", 1, 120)
    patrol_frames: int = _param(5, "巡逻暂停", "统计帧数", "只保留最近这些帧的检测记录，避免旧命中累积。", "帧", 1, 120)
    patrol_span_s: float = _param(1.2, "巡逻暂停", "统计时长", "限制命中记录的采集时间跨度，避免低帧率或卡顿造成误停。", "s", .01, 30.)
    min_box_px: float = _param(24., "巡逻暂停", "最小框边长", "忽略边长不足的候选。单位对应校正后左图。", "px", WindowConfig.min_edge_px, 4096.)

    max_yaw_dps: float = _param(20., "引导与保护", "转向速度上限", "限制机头转向速度，过快可能让窗户移出视野。", "°/s", 1., 20.)
    arrival_tol_m: float = _param(.02, "引导与保护", "首次到位误差", "最近五个控制周期至少三次通过复核，当前帧也须通过且垂距误差在此范围内才停车。调小可能延长抵近时间。", "m", .005, .05)
    brake_mps2: float = _param(1.45, "引导与保护", "制动减速度", "用于估算制动距离。设得越大，预留的减速距离越短。", "m/s²", .1, 2.5)
    max_age_s: float = _param(.45, "引导与保护", "观测有效期", "从采集时刻计时，过期结果不能用来推进。", "s", .01, .5)
    confirm_timeout_s: float = _param(4., "引导与保护", "确认等待时限", "按 K 后原地等待新采集的同窗测量，超时需重新确认。不延长单帧有效期，仍需满足按距离设置的同窗复核时限。", "s", .1, 5.)
    safety_min_m: float = _param(WindowConfig.safety_min_m, "引导与保护", "视觉保护距离", "在此距离之外预留制动余量。必须小于停靠垂距。", "m", 3., 29.)
    position_min_m: float = _param(WindowConfig.position_min_m, "引导与保护", "观测下限", "低于此垂距不再拟合窗面。下调此值不改变保护距离。", "m", .01, 29.)
    lost_timeout: float = _param(WindowConfig.lost_timeout, "引导与保护", "基础丢失时限", "控制同窗观测及跟踪历史的基础时限。稳定同格可额外停车等待，不延长单帧授权。", "s", .01, 30.)

    far_review_s: float = _param(3., "刹停与复核", "远距同窗等待", "最近实测垂距 ≥7 m 时等待原窗。受位移、姿态和定位质量约束，超出基础时限只允许停车复核。设为 0 关闭额外等待。", "s", 0., 4.)
    mid_review_s: float = _param(2., "刹停与复核", "中距同窗等待", "最近实测垂距 5 至 7 m 时的总等待时长。不会缩短基础时限，不允许旧图驱动。", "s", 0., 3.)
    near_review_s: float = _param(1.5, "刹停与复核", "近距同窗等待", "最近实测垂距 <5 m 时的总等待时长。刹停、到位后采用各自专用时限。", "s", 0., 2.)
    brake_recovery_s: float = _param(1.8, "刹停与复核", "近目标刹停等待", "接近目标且有可靠历史时，原地等待两次同窗复测。从上次有效观测计时，不延长运动锁。设为 0 关闭额外等待。", "s", 0., 2.)
    resume_accel_mps2: float = _param(.8, "刹停与复核", "复行加速度", "抵近复核通过后，限制速度指令从零增加的速率。调小会延长恢复过程，停车和接管仍立即生效。", "m/s²", .1, 1.5)
    resume_yaw_accel_dps2: float = _param(10., "刹停与复核", "复行偏航角加速度", "恢复抵近时限制转速增长，减少突然转向导致的画面跳动。", "°/s²", 1., 20.)
    recheck_sigma_deg: float = _param(WindowConfig.recheck_sigma_deg, "刹停与复核", "原窗复核法向上限", "仅有有效精锁时，略弱的法向可辅助确认同一格。不能改写窗面或投到位票。设到常规法向门限或以下可关闭放宽。", "°", .01, 1.8)

    hover_depth_m: float = _param(.04, "到位悬停", "垂距死区", "估计垂距持续偏离停靠点超过此值才前后修正。减到一半时停止，不改变首次到位门限。", "m", .01, .10)
    hover_offset_m: float = _param(.04, "到位悬停", "左右和高度死区", "横向和高度分别判断，超出才修正，回到一半时停止。调小更容易跟随噪声。", "m", .01, .10)
    hover_yaw_deg: float = _param(.65, "到位悬停", "偏航死区", "相对窗面法向的偏航误差持续超出此角度才转向，回到一半时停止。", "°", .2, 1.5)
    hover_speed_mps: float = _param(.10, "到位悬停", "悬停修正限速", "限制到位后的合速度指令，同时受常用速度上限约束。短时保持另有更低限速。", "m/s", .01, .20)
    hover_yaw_dps: float = _param(2., "到位悬停", "悬停转速上限", "只限制到位后的偏航修正，同时受转向速度上限约束。", "°/s", .1, 5.)
    hover_prediction_s: float = _param(.85, "到位悬停", "短时保持时限", "仅到位后，按可信窗位和最新位姿修正左右和高度。从最后可信实测的曝光计时，设为 0 禁用。歧义复核期间禁止移动。", "s", 0., 1.)
    hover_prediction_mps: float = _param(.06, "到位悬停", "短时保持限速", "短时缺图只沿窗面移动，仍受悬停修正限速约束，不向玻璃推进或转向。", "m/s", .01, .06)
    hover_recovery_s: float = _param(5., "到位悬停", "同窗复核等待时限", "到位后同窗证据中断时，短时保持结束后以零速等待原窗复核。等待不延长运动授权，明确的安全冲突仍会停车。", "s", .1, 5.)

    min_hits: int = _param(WindowConfig.min_hits, "多帧定窗", "最少视图数", "联合拟合所需的有效视图数，和巡逻命中数独立。", "帧", 2, 64)
    fit_frames: int = _param(WindowConfig.fit_frames, "多帧定窗", "拟合缓存", "最多保留的有效视图数。增大可在慢速横移时积累更多视差。", "帧", 2, 64)
    min_fit_span_s: float = _param(WindowConfig.min_fit_span_s, "多帧定窗", "最小跨度", "首次定窗所需的采集时长，同时影响相邻视图的采样间隔。", "s", .01, 30.)
    min_parallax_deg: float = _param(WindowConfig.min_parallax_deg, "多帧定窗", "最小视差角", "首次定窗所需的多视点夹角。调高需要更多横向位移。", "°", .01, 90.)
    max_center_sigma_m: float = _param(WindowConfig.max_center_sigma_m, "多帧定窗", "窗心不确定度", "允许的窗心位置标准差上限，调低会收紧精定位判定。", "m", .001, 10.)
    max_normal_sigma_deg: float = _param(WindowConfig.max_normal_sigma_deg, "多帧定窗", "法向不确定度", "允许的窗面朝向标准差上限，调低会延长等待时间。", "°", .01, 90.)

    coarse_spread_m: float = _param(WindowConfig.coarse_spread_m, "双目匹配", "远距粗测距极差上限", "限制各角垂距的最大差值。放宽只供交接粗测距和首次精锁前的远距短侧移，设为 0.50 m 可关闭放宽和远距短侧移。精定位仍用原门限。", "m", .5, .75)
    coarse_disp_px: float = _param(WindowConfig.coarse_disp_px, "双目匹配", "粗测距视差预算", "按实测深度平方和双目标定换算交接容差。调小会收紧远距复测，同时受极差上限约束。", "px", .01, .60)
    max_reprojection_px: float = _param(WindowConfig.max_reprojection_px, "双目匹配", "重投影残差", "三维角点投回图像后，允许与实测像素相差的上限。", "px", .01, 100.)
    max_disp_residual_px: float = _param(WindowConfig.max_disp_residual_px, "双目匹配", "视差残差", "限制双目实测视差与拟合预测视差的差值。", "px", .01, 20.)
    max_fb_px: float = _param(WindowConfig.max_fb_px, "双目匹配", "往返误差", "从左图匹配到右图再回到左图时，允许的像素偏移。", "px", .01, 100.)
    max_y_px: float = _param(WindowConfig.max_y_px, "双目匹配", "垂直误差", "双目校正后，左右同名角点允许的行坐标差。", "px", .01, 100.)
    corner_refit: str = _param("selected", "巡检组插件", "线段补角",
                               "默认关闭全图自动改框，仅在选中格缺角时用投影检索实测框，补角须再经双目验证。插件原设置用于对照，可能改变点选边界。关闭时仍保留宿主双目找边。",
                               choices={"selected": "仅选中格", "plugin": "插件原设置", "off": "关闭插件补角"})

    def __post_init__(self):
        for item in fields(self):
            value, meta = getattr(self, item.name), item.metadata
            name = "%s (%s)" % (meta["label"], item.name)
            if item.type is str:
                if type(value) is not str or any(ord(c) < 32 for c in value) or len(value) > 4096:
                    raise ValueError(name + " 需要有效的单行文本")
                if meta["choices"] and value not in meta["choices"]:
                    raise ValueError(name + " 仅支持 " + " / ".join(meta["choices"]))
                continue
            valid_type = type(value) is int or item.type is float and type(value) is float
            if not valid_type or not meta["min"] <= value <= meta["max"] or not math.isfinite(value):
                raise ValueError("%s 需要 %s 到 %s 之间的%s" % (
                    name, meta["min"], meta["max"], "整数" if item.type is int else "数值"))
        if self.imgsz % 32:
            raise ValueError("推理尺寸 imgsz 必须是 32 的整数倍")
        if self.patrol_hits > self.patrol_frames:
            raise ValueError("所需命中数 patrol_hits 不能超过统计帧数 patrol_frames")
        if self.min_hits > self.fit_frames:
            raise ValueError("最少视图数 min_hits 不能超过拟合缓存 fit_frames")
        if self.min_fit_span_s > 3 * self.lost_timeout:
            raise ValueError("最小跨度 min_fit_span_s 不能超过丢失时限 lost_timeout 的三倍")
        if not self.position_min_m <= self.safety_min_m < self.target_m:
            raise ValueError("需满足观测下限 position_min_m ≤ 视觉保护距离 safety_min_m < 停靠垂距 target_m")
        if not self.target_m < self.handoff_min_m <= self.handoff_max_m:
            raise ValueError("需满足停靠垂距 target_m < 交接下限 handoff_min_m ≤ 交接上限 handoff_max_m")

    def geometry(self):
        return WindowConfig(**{f.name: getattr(self, f.name) for f in fields(WindowConfig)
                               if hasattr(self, f.name)})

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ValueError("请提供窗户档案 JSON 对象")
        unknown = data.keys() - {item.name for item in fields(cls)}
        if unknown:
            raise ValueError("不支持的窗户参数 " + ", ".join(sorted(map(str, unknown))))
        return cls(**data)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8-sig") as stream:
            return cls.from_dict(json.load(stream))


def schema():
    return [dict(item.metadata, key=item.name, type=item.type.__name__, default=item.default)
            for item in fields(WindowSettings)]
