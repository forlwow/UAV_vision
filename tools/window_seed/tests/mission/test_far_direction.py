"""远距弱图否决推进时，只可用送达包自身的双目方向做一次有限侧移。"""
from copy import deepcopy
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np

from tools.window_seed.tests.mission import test_pane_recheck as harness
from tools.window_seed.tests.geometry.test_far_plane import _CAM
from tools.window_seed.tests.kit.test_guidance_link import pose
from vb09.perception.window import guidance_image
from vb09.perception.window.config import WindowConfig
from vb09.perception.window.guidance_link import Approach, FarConsensus
from vb09.perception.window.hover import WindowHover
from vb09.perception.window.settings import WindowSettings


_READY = np.array([0., 0., 8.5])


def _new_exposure(source, i):
    """平移合成序列的整段曝光时间，不能只改包头冒充新图。"""
    obs = dict(source, t=pose(i)["t"])
    record = source["fit_evidence"]
    stamps = [pose(j)["t"] for j in range(i+1-len(record["stamps"]), i+1)]
    obs["fit_evidence"] = dict(record, stamps=stamps)
    return obs


def exposure_pair(sign=1):
    """静止拍摄 15° 斜窗，真实投影和拟合，替代图像匹配。最后一张作为弱预览。"""
    observer = guidance_image.GuidanceObserver(_CAM)
    image = np.zeros((540, 960, 3), np.uint8)
    a = np.radians(15. * sign)
    xyz = np.array([[x * np.cos(a), y, 8.5 + x * np.sin(a)]
                    for x, y in ((-.6, -.75), (.6, -.75), (.6, .75), (-.6, .75))])
    uv = xyz[:, :2] * 800. / xyz[:, 2:] + [480., 270.]
    ds = 48. / xyz[:, 2]
    peer = uv - np.c_[ds, np.zeros(4)]
    with patch.object(guidance_image, "match_window", return_value=ds.tolist()), \
            patch.object(guidance_image, "_slant", return_value=-15.*sign), \
            patch.object(guidance_image, "_stereo_band", return_value=(None, 0)):
        for i in range(1, 9):
            obs, detail = observer.observe(image, image, pose(i), np.r_[uv.min(0), uv.max(0)], uv,
                                           corner_source="stereo_lines", right_quad=peer, far_guide=True)
            frame = dict(detail, seq=i, t=obs["t"], via="yolo", obs=obs,
                         raw_quad=uv.tolist(), right_quad=peer.tolist())
            if i == 7:
                source = frame
    obs.update(far_guide=True, far_strict_t=source["t"], coarse_only=True,
               guard_plane=frame.pop("far_support")[-1][1:])
    return source, frame


class FarDirectionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.right = exposure_pair()
        cls.left = exposure_pair(-1)

    def setUp(self):
        self.src, self.now = deepcopy(self.right)

    def convert(self, *, cfg=WindowConfig(), at=8, confirmed=.9, ref=_READY):
        check = FarConsensus(cfg, .45)
        for frame in (None, {}, self.src, self.now, self.src):
            check.observe(frame)
        return check.lateral(self.src, pose(at), ref, confirmed)

    def test_two_of_three_independent_directions_include_source_and_do_not_use_preview(self):
        self.assertEqual([s[0] for s in self.src["far_support"]], [.2*i for i in (5, 6, 7)])
        other = self.left[0]["obs"]["normal"]
        self.src["far_support"][1][2] = other
        raw = deepcopy(self.src)
        output = self.convert()
        self.assertEqual(self.src, raw)
        self.assertTrue(output["coarse_only"] and output["far_consensus"] and not output["precise"])
        self.assertEqual(output["guard_plane"], self.src["far_support"][-1][1:])
        self.assertEqual(output["far_strict_t"], self.src["t"])
        # 只剩送达包自己的一票，预览即使方向相同也不能补足。
        self.assertIsNone(self.convert(confirmed=1.))
        self.src["far_support"][0][2] = other
        self.assertIsNone(self.convert())
        self.src, self.now = deepcopy(self.right)
        self.src["far_support"][-1][2] = other
        self.assertIsNone(self.convert())

    def test_missing_replayed_late_or_disabled(self):
        self.assertIsNone(self.convert(cfg=replace(WindowConfig(), coarse_spread_m=.50)))
        self.assertIsNone(self.convert(ref=None))
        self.assertIsNone(self.convert(ref=_READY + [.18, 0., 0.]))
        self.assertIsNone(self.convert(confirmed=self.src["t"]))
        self.assertIsNone(self.convert(at=9))
        self.now.update(t=2., seq=10)
        self.now["obs"]["t"] = 2.
        self.assertIsNone(self.convert(at=10))
        for bad in (None, [], [[1.4]], [["bad", None, None]], [self.src["far_support"][-1]] * 2):
            self.src, self.now = deepcopy(self.right)
            self.src["far_support"] = bad
            self.assertIsNone(self.convert())

    def test_any_current_or_source_contradiction_vetoes(self):
        for name in ("src", "now"):
            for changes in (dict(fit_reason="disparity_conflict"), dict(via="flow"), dict(partial_review=True),
                            dict(right_quad=None), dict(disp=[6., None, None, 6.]), dict(disputed_index=0)):
                self.src, self.now = deepcopy(self.right)
                getattr(self, name).update(changes)
                self.assertIsNone(self.convert(), (name, changes))
            for changes in (dict(world_id=2), dict(pose_ok=False), dict(z=7.1), dict(center=[.2, 0., 8.5]),
                            dict(angle=15.), dict(sigma_d=.51), dict(sigma_a=10.1), dict(hits=4)):
                self.src, self.now = deepcopy(self.right)
                getattr(self, name)["obs"].update(changes)
                self.assertIsNone(self.convert(), (name, changes))
        self.src, self.now = self.right[0], self.left[1]
        self.assertIsNone(self.convert())
        self.src, self.now = deepcopy(self.right)
        self.now["obs"]["guard_plane"][0][2] = 6.
        self.assertIsNone(self.convert())

    def test_downgrade_only_lateral_and_two_new_frames_to_resume(self):
        for sign, pair in ((1, self.right), (-1, self.left)):
            self.src, self.now = deepcopy(pair)
            link = Approach(dry_run=True, hover=WindowHover(WindowSettings()))
            link.confirmed_point = _READY.copy()
            cmd, _, frozen = link.step(pose(8), [(7, self.convert())], measured_quad=True)
            self.assertTrue(cmd["far_consensus"])
            self.assertGreater(sign * cmd["v"][0], .29)
            self.assertAlmostEqual(cmd["v"][2], 0., places=6)
            self.assertEqual(cmd["v"][1], 0.)
            self.assertLessEqual(np.linalg.norm(cmd["v"]), .30 + 1.e-9)
            self.assertFalse(frozen or cmd["arrived"] or link.control.arrival_votes)
            self.assertIsNone(link.coarse)
            self.assertIsNone(link.control.identity)
            self.assertIsNone(link.control.lock)
            self.assertTrue(link.suspend())
            self.assertEqual(link.step(pose(9))[0]["v"], [0.]*3)
            for i in (10, 11):
                fresh = _new_exposure(self.src["obs"], i)
                cmd = link.step(pose(i), [(i, fresh)], measured_quad=True)[0]
                self.assertEqual(link.rechecking, i == 10)
                if i == 10:
                    self.assertEqual(cmd["reason"], "recheck_once")
                    self.assertFalse(any(cmd["v"]))
                else:
                    self.assertTrue(any(cmd["v"]))

    def test_no_rearm_reversal_or_renewal_from_another_weak_measurement(self):
        link = Approach(dry_run=True, hover=WindowHover(WindowSettings()))
        link.confirmed_point = _READY.copy()
        downgrade = self.convert()
        distance = 0.
        for i in range(8, 19):
            obs = dict(_new_exposure(downgrade, i-1), far_strict_t=pose(i-1)["t"])
            if i == 9:
                # 同一基线中途出现相反方向，即使两套平面都很远也必须停车。
                obs = dict(_new_exposure(self.left[1]["obs"], i-1), far_strict_t=pose(i-1)["t"])
            cmd, _, _ = link.step(pose(i), [(i-1, obs)], measured_quad=True)
            if i == 9 or i >= 14:
                self.assertFalse(any(cmd["v"]) or cmd["yaw_rate"])
            distance += .2 * np.linalg.norm(cmd["v"])
            self.assertFalse(cmd["arrived"] or link.control.arrival_votes)
            self.assertIsNone(link.control.lock)
            self.assertIsNone(link.coarse)
            self.assertEqual(link.confirmed_review[0], self.src["t"])
            np.testing.assert_array_equal(link.confirmed_review[1], _READY)
        self.assertAlmostEqual(distance, .30)
        self.assertTrue(link.suspend())
        self.assertEqual(link.step(pose(19))[0]["reason"], "recheck_timeout")

    def test_no_preview_or_latest_conflict_cannot_authorize_even_if_old_packet_is_replayed(self):
        check = FarConsensus(WindowConfig(), .45)
        check.observe(self.src)
        self.assertIsNone(check.lateral(self.src, pose(8), _READY, .9))
        check.observe(dict(self.now, fit_reason="current_view_conflict"))
        check.observe(self.src)
        self.assertIsNone(check.lateral(self.src, pose(8), _READY, .9))
        check.observe(self.now)
        self.assertIsNone(check.lateral(self.src, pose(8), _READY, .9))

    def test_mission_weak_preview_downgrades_and_manual_input_stops(self):
        h = harness.PaneRecheckTest()
        h.select()
        h.tick()
        h.tick()
        h.tick(key="k")
        h.host.veto_prediction(self.now)
        cmd = h.host.update(pose(8), self.src, visible_pane=True)
        self.assertEqual(cmd["reason"], "far_baseline")
        self.assertTrue(cmd["far_consensus"])
        self.assertIsNone(h.host.control.coarse)
        self.assertFalse(any(h.host.update(pose(9), None)["v"]))
        self.assertTrue(h.host.operator("m", pose(10), []))
        self.assertFalse(any(h.host.update(pose(10), self.now)["v"]))
        self.assertEqual(h.host.stage, "MANUAL")
        self.assertIsNone(h.host.control)
