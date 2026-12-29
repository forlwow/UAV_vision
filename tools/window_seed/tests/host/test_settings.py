"""窗户离线联调档案。只校验参数，不能导入图像插件或作设备检查。"""
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

from vb09.perception.window.config import WindowConfig
from vb09.perception.window.settings import WindowSettings, schema


class WindowSettingsTests(unittest.TestCase):
    def test_schema_matches_runtime_and_has_help(self):
        data = asdict(WindowSettings())
        definitions = schema()
        self.assertEqual(len(definitions), len(data))
        self.assertEqual({f["key"]: f["default"] for f in definitions}, data)
        self.assertTrue(all(f["help"] and f["label"] and f["group"] for f in definitions))
        self.assertEqual(WindowSettings().geometry(), WindowConfig())
        self.assertEqual(data["target_m"], 4.)
        self.assertEqual(data["max_speed_mps"], .8)
        self.assertEqual(data["hover_speed_mps"], .10)
        self.assertEqual(data["confirm_timeout_s"], 4.)
        self.assertEqual(data["hover_recovery_s"], 5.)
        self.assertEqual(data["hover_prediction_s"], .85)
        self.assertEqual(data["hover_prediction_mps"], .06)
        self.assertEqual(WindowSettings.from_dict({"confirm_timeout_s": 1.2}).confirm_timeout_s, 1.2)
        self.assertEqual(data["mode"], "visual")

    def test_browser_round_trip(self):
        raw = {"weight": "C:/巡检组/model.pt", "mode": "observe", "fit_frames": 16,
               "min_parallax_deg": 1.1, "max_y_px": 1., "position_min_m": 1.8, "confirm_timeout_s": 1.05,
               "hover_recovery_s": 2.5, "hover_prediction_s": 0., "hover_prediction_mps": .03,
               "brake_recovery_s": 0., "resume_accel_mps2": .6, "resume_yaw_accel_dps2": 8.,
               "recheck_sigma_deg": 1.7, "coarse_spread_m": .67, "coarse_disp_px": .45}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "window.json"
            path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8-sig")
            applied = WindowSettings.load(path)
        self.assertEqual(applied, WindowSettings(**raw))
        self.assertEqual(applied.geometry().max_y_px, 1.)
        self.assertEqual(applied.confirm_timeout_s, 1.05)
        self.assertEqual(applied.hover_recovery_s, 2.5)
        self.assertEqual(applied.geometry().min_parallax_deg, 1.1)
        self.assertEqual(applied.geometry().position_min_m, 1.8)
        self.assertEqual(applied.geometry().safety_min_m, 3.)
        self.assertEqual(applied.geometry().coarse_spread_m, .67)
        self.assertEqual(applied.geometry().coarse_disp_px, .45)
        self.assertEqual(applied.geometry().recheck_sigma_deg, 1.7)

    def test_refuses_invalid_settings(self):
        invalid = [
            {"brake_recovery_s": -.1}, {"brake_recovery_s": 2.1},
            {"resume_accel_mps2": 0.}, {"resume_yaw_accel_dps2": 21.},
            {"recheck_sigma_deg": 1.81}, {"coarse_spread_m": .76}, {"coarse_disp_px": float("nan")},
            {"confirm_timeout_s": 0}, {"confirm_timeout_s": 5.1},
            {"hover_recovery_s": .09}, {"hover_recovery_s": 5.1},
            {"far_review_s": 4.1}, {"near_review_s": 2.1}, {"mid_review_s": -1.},
            {"hover_prediction_s": -.01}, {"hover_prediction_s": 1.01},
            {"hover_prediction_mps": .061}, {"hover_prediction_mps": 0.},
            None, [], {"dry_run": False}, {"mode": "blind"}, {"mode": []}, {"weight": "bad\nfile"},
            {"conf": float("nan")}, {"box_iou": float("inf")}, {"imgsz": 650}, {"fit_frames": 1},
            {"patrol_hits": 6}, {"patrol_hits": False}, {"patrol_frames": 5.1},
            {"target_m": 3.9}, {"target_m": 7}, {"handoff_min_m": 11}, {"min_fit_span_s": 3.1},
            {"safety_min_m": 4}, {"safety_min_m": 2}, {"position_min_m": 3.5},
            {"max_age_s": .51}, {"max_yaw_dps": 25}, {"max_speed_mps": -1}, {"brake_mps2": 0},
            {"max_speed_mps": .801}, {"max_speed_mps": 1.2}, {"hover_speed_mps": .21},
            {"hover_offset_m": -1}, {"hover_depth_m": 0}, {"hover_yaw_deg": .1}, {"hover_yaw_dps": 6},
            {"min_parallax_deg": ""}, {"weight": 4}, {"fit_frames": 4}, {"fit_frames": None},
            {"min_box_px": 11}, {"arrival_tol_m": .051}, {"arrival_tol_m": 0},
        ]
        for raw in invalid:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                WindowSettings.from_dict(raw)
