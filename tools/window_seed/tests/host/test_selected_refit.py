"""选中格补角须有本帧独立检测。插件提示无权点选、续号或直接定窗。"""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from tools.window_seed.inspection_worker import InspectionWorker
from tools.window_seed.stage import make_stage_reply
from tools.window_seed.track_hint import checked_hint, hint_support
from tools.window_seed.trial_log import TrialLog
from vb09.perception.window.settings import WindowSettings


BOX = [390., 190., 460., 340.]
QUAD = [[390., 190.], [460., 190.], [460., 340.], [390., 340.]]
META = dict(v=1, task_id="selected", attempt_id=1, seq=1, t_cap=.2, size=[960, 540],
            view="left_rect", calib_id="test", four_corners=True,
            projected_box=[392., 190., 462., 340.], tracking_confidence=.8)
HINT = dict(source="hint_box", polygon=QUAD, boundary="frame_outer", track_id="W1")
DETECT = """
import os
calls = 0
def detect_boxes(left):
    global calls
    calls += 1
    return [[390., 190., 460., 340.]], [.9]
def observe(left, meta):
    detect_boxes(left)
    return []
class qx:
    @staticmethod
    def lsd_box_to_quad(gray, box, width, height):
        assert os.environ['GLASS_LSD_REFIT'] == '0' and calls == 1
        assert gray.shape == (540, 960) and (width, height) == (960, 540)
        assert box == [390., 190., 460., 340.]
        return [[390., 190.], [460., 190.], [460., 340.], [390., 340.]]
"""


class SelectedRefitTests(unittest.TestCase):
    def detect(self, code, meta=META, mode="selected"):
        left = np.zeros((*meta["size"][::-1], 3), np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            plugin = Path(tmp) / "inspection.py"
            plugin.write_text(code, encoding="utf-8")
            with InspectionWorker(plugin, WindowSettings(corner_refit=mode)) as worker:
                worker.reset("selected", 1)
                return worker.detect(left, meta)

    def test_child_only_and_current_box_without_track(self):
        with patch.dict(os.environ, GLASS_LSD_REFIT="1"):
            result = self.detect(DETECT)
            self.assertEqual(os.environ["GLASS_LSD_REFIT"], "1")
        self.assertEqual(result["items"], [])
        self.assertEqual(result["boxes"], [BOX])
        self.assertEqual(result["hint_candidates"], [dict(polygon=QUAD, boundary="frame_outer")])

    def test_disable_and_plugin_modes(self):
        for mode, expected in [("off", "0"), ("plugin", "1")]:
            with self.subTest(mode=mode), patch.dict(os.environ, GLASS_LSD_REFIT="1"):
                result = self.detect(DETECT + "\nassert os.environ['GLASS_LSD_REFIT'] == " + repr(expected),
                                     mode=mode)
                self.assertNotIn("hint_candidates", result)
        with self.assertRaises(ValueError):
            WindowSettings(corner_refit="auto")

    def test_native_hint_not_mixed_into_selection_or_given_id(self):
        other = dict(polygon=[[50, 50], [120, 50], [120, 200], [50, 200]],
                     boundary="frame_outer", track_id="W1")
        response = make_stage_reply(META, [HINT, other])
        self.assertEqual(len(response["candidates"]), 1)
        self.assertEqual(response["candidates"][0]["idx"], 0)
        self.assertEqual(response["candidates"][0]["track_id"], "W1")
        self.assertNotIn("track_id", response["hint_candidates"][0])
        no_hint = META.copy()
        no_hint.pop("projected_box")
        self.assertNotIn("hint_candidates", make_stage_reply(no_hint, [HINT]))
        # 新插件直接提供了提示时不能再额外调用辅助函数。
        code = DETECT + "\ndef observe(left, meta): detect_boxes(left); return [%r]" % HINT
        self.assertEqual(len(self.detect(code)["hint_candidates"]), 1)

    def test_requires_raw_detection_and_supported_size(self):
        observed = self.detect("def observe(left, meta): return [%r]" % HINT)
        self.assertEqual(observed["boxes"], [])
        self.assertNotIn("hint_candidates", observed)
        self.assertNotIn("hint_candidates", self.detect(DETECT, dict(META, size=[1920, 1080])))

    def test_in_place_postprocessing_cannot_supply_independent_support(self):
        result = self.detect(DETECT + """
def detect_boxes(left):
    return [], []
def observe(left, meta):
    boxes, scores = detect_boxes(left)
    boxes.append(meta["projected_box"])
    scores.append(.9)
    return []
""")
        self.assertEqual(result["boxes"], [])
        self.assertNotIn("hint_candidates", result)

    def test_anchor_skips_helper_but_plugin_still_sees_the_original_projection(self):
        result = self.detect(DETECT + """
def observe(left, meta):
    assert "_skip_selected_refit" not in meta
    assert meta["projected_box"] == [392., 190., 462., 340.]
    detect_boxes(left)
    return []
""", dict(META, _skip_selected_refit=True))
        self.assertEqual(result["boxes"], [BOX])
        self.assertNotIn("hint_candidates", result)

    def test_rejects_missing_competing_or_already_complete(self):
        for meta in ({}, dict(META, tracking_confidence=0.), dict(META, projected_box=[0]*4)):
            self.assertIsNone(hint_support(meta, [BOX], [.9], []))
        self.assertIsNone(hint_support(META, [], [], []))
        self.assertIsNone(hint_support(META, [BOX, [394., 191., 465., 344.]], [.9, .15], []))
        self.assertIsNone(hint_support(META, [BOX], [.9], [dict(polygon=QUAD)]))

    def test_no_merge_or_mixed_boundary(self):
        detected = dict(boxes=[BOX], scores=[.9], items=[], size=META["size"], box_iou=.3)
        self.assertEqual(checked_hint(META, detected, [HINT]), QUAD)
        joined = [[390., 190.], [594., 190.], [594., 340.], [390., 340.]]
        for suggestions in ([], [HINT, HINT], [dict(HINT, boundary="glass")],
                            [dict(HINT, polygon=joined)], [dict(HINT, polygon=QUAD[::-1])]):
            self.assertIsNone(checked_hint(META, detected, suggestions))

    def test_archives_both_module_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plugin = root / "inspection.py"
            plugin.write_bytes(b"# entry")
            (root / "quad_extract.py").write_bytes(b"# helper")
            log = TrialLog(root / "trial", WindowSettings(), [960, 540], "A", plugin)
            log.close()
            run = json.loads((log.root / "run.json").read_text())
            self.assertEqual(run["plugin_sha256"], hashlib.sha256(b"# entry").hexdigest())
            self.assertEqual(run["quad_extract_sha256"], hashlib.sha256(b"# helper").hexdigest())
