"""两端共用的离线观测参数，模型路径和环境不参与配置指纹。"""
import json
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class WindowConfig:
    PARAMS_FILE = "window_params.json"
    lost_timeout: float = 1.0
    max_fb_px: float = 1.5
    max_y_px: float = 1.5
    min_disp_px: float = 1.0
    min_edge_px: float = 12.0
    max_orth_error_deg: float = 10.0
    max_spread_m: float = 0.50
    max_jump_m: float = 0.50
    max_normal_change_deg: float = 10.0
    min_hits: int = 5
    # 多帧定位的初始工程阈值，单位对应实际输入图像和采集时钟。
    position_min_m: float = 2.  # 纯定位的观测下限。安全距离内仍可测量。
    fit_frames: int = 12
    min_fit_span_s: float = .4
    min_parallax_deg: float = .75
    corner_sigma_px: float = .8
    disparity_sigma_px: float = .30
    max_reprojection_px: float = 3.
    max_disp_residual_px: float = 1.
    max_center_sigma_m: float = .08
    max_normal_sigma_deg: float = 1.5
    max_anchor_shift_m: float = .12
    max_anchor_angle_deg: float = 3.
    safety_min_m: float = 3.  # 只报告越界，不据此撤销窗位或授权移动。

    # 仅纯定位。重建期限也包括重新积累独立观测所用的时间。
    unverified_frames: int = 2
    unverified_s: float = .30
    reacquire_s: float = 3.
    reacquire_min_ncc: float = .70
    max_lever_arm_m: float = 1.
    max_sync_s: float = .010
    max_pose_gap_s: float = .060
    max_pose_speed_mps: float = 5.
    max_pose_rate_dps: float = 180.
    max_odom_delta_m: float = .10
    preview_limit_m: float = .05
    preview_rate_mps: float = .05
    preview_max_age_s: float = .20

    # 仅限动态交接时的粗测距，以及已有精锁的身份复核。常规定窗不使用这些上限。
    coarse_spread_m: float = .75
    coarse_disp_px: float = .55
    recheck_sigma_deg: float = 1.8

    def __post_init__(self):
        if type(self.unverified_frames) is not int or self.unverified_frames < 1:
            raise ValueError("unverified_frames 必须为正整数")
        if type(self.min_hits) is not int or self.min_hits < 2:
            raise ValueError("min_hits 至少为 2")
        if type(self.fit_frames) is not int or not 2 <= self.fit_frames <= 64:
            raise ValueError("fit_frames 必须为 2–64 之间的整数")
        for name, value in vars(self).items():
            if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
                raise ValueError("%s 必须为有限正数" % name)
        if not .50 <= self.coarse_spread_m <= .75 or self.coarse_disp_px > .60:
            raise ValueError("交接粗测距上限应为 0.50–0.75 m，视差预算不超过 0.60 px")
        if self.recheck_sigma_deg > 1.8:
            raise ValueError("原窗复核法向不确定度不能超过 1.8°")
        if self.reacquire_min_ncc > 1.:
            raise ValueError("reacquire_min_ncc 不得超过 1")
        if self.position_min_m > self.safety_min_m:
            raise ValueError("观测下限 position_min_m 不能高于安全距离 safety_min_m")

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8-sig") as f:
            data = json.load(f)
        if not isinstance(data, dict) or data.keys() - vars(cls()).keys():
            raise ValueError("请提供单窗参数 JSON 对象并核对字段名")
        return cls(**data)
