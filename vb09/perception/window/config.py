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
    position_min_m: float = 3.
    fit_frames: int = 12
    min_fit_span_s: float = .4
    min_parallax_deg: float = 1.
    corner_sigma_px: float = .8
    disparity_sigma_px: float = .30
    max_reprojection_px: float = 3.
    max_disp_residual_px: float = 1.
    max_center_sigma_m: float = .08
    max_normal_sigma_deg: float = 1.5
    max_anchor_shift_m: float = .12
    max_anchor_angle_deg: float = 3.

    def __post_init__(self):
        if type(self.min_hits) is not int or self.min_hits < 2:
            raise ValueError("min_hits 至少为 2")
        if type(self.fit_frames) is not int or not 2 <= self.fit_frames <= 64:
            raise ValueError("fit_frames 必须为 2–64 之间的整数")
        for name, value in vars(self).items():
            if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
                raise ValueError("%s 必须为有限正数" % name)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls(**json.load(f))
