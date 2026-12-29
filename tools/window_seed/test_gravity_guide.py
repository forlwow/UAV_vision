"""短窗竖边有亚像素偏差时的粗引导，以及真实倾斜窗扇与运动授权反例。"""
import unittest
from unittest.mock import patch

import numpy as np

from vb09.perception.window.guidance import WindowGuidance
from vb09.perception.window.guidance_fit import GuidanceFit
from vb09.perception.window.guidance_link import Approach
from vb09.perception.window.mission import WindowMission
from vb09.perception.window.pane_rim import RimReview
from vb09.perception.window.settings import WindowSettings


_CAM = (960, 540, 800., 480., 270., .06)
_ROT = np.diag([1., -1., 1.])


def _sequence(*, pitch=0., skew=0., peer_frames=12, slant_bias=0., gray_flat=False):
    """同一个 4 m 外的矩形。skew 模拟左右目在同一条短边错取交点。"""
    fit = GuidanceFit(_CAM)
    x = .3875 * np.array([-1., 1., 1., -1.])
    y = .15 * np.array([-1., -1., 1., 1.])
    z = 4. + np.sin(np.radians(pitch))*y
    disp = 48./z
    for i in range(12):
        p = np.array([.02*i, 0., 0.])
        q = np.c_[x-p[0], y*np.cos(np.radians(pitch))]*800./z[:, None] + [480., 270.]
        q[2, 0] += skew
        peer = q - np.c_[disp, np.zeros(4)] if i >= 12 - peer_frames else None
        out = fit.add(.2*i, p, _ROT, q, np.full(4, 12.) if gray_flat else disp,
                      review_peer=peer, review_slant_deg=np.degrees(np.arctan(p[0]/4.)) + slant_bias)
    return fit, out


class GravityGuideTest(unittest.TestCase):
    def test_free_plane_inside_safety_cannot_be_rotated_away(self):
        model = GuidanceFit(_CAM)
        x = .29 * np.array([-1., 1., 1., -1.])
        y = .10 * np.array([-1., -1., 1., 1.])
        pitch = np.radians(-12.)
        for i in range(12):
            p = np.array([.012*i, 0., i/11])
            z = 4.12 - p[2]
            q = np.c_[x-p[0], -.6+np.cos(pitch)*y]*800./(z+np.sin(pitch)*y)[:, None] + [480., 270.]
            disp = np.full(4, 48./z)
            out = model.add(.2*i, p, _ROT, q, disp, review_peer=q-np.c_[disp, np.zeros(4)],
                            review_slant_deg=np.degrees(np.arctan(p[0]/z)))
        self.assertGreater(z, 3.)
        self.assertLess((p-out["center"]) @ out["normal"], 3.)
        self.assertFalse(out.get("coarse_only"))
        mission = WindowMission(WindowSettings(), dry_run=True)
        self.assertEqual(mission.unsafe(dict(out, seen=True, z=z, p=p)), "safety_distance")

    def test_free_plane_veto_survives_motion_compensation_and_braking(self):
        obs = dict(t=0., dt=.2, p=[0., 0., 0.], yaw=0., v=[0.]*3, R=_ROT.tolist(), pose_ok=True,
                   center=[0., 0., 3.55], normal=[0., 0., -1.], z=3.55, coarse_only=True,
                   sigma_d=.03, sigma_a=3., seen=True, optical=[0., 0., 1.], box_ray=[0., 0., 1.],
                   ray=[0., 0., 1.], guard_plane=[[0., 0., 3.15], [0., 0., -1.]])
        pose = dict(obs, t=.2, p=[0., 0., .2])
        link = Approach(dry_run=True)
        cmd, _, _ = link.step(pose, [(1, obs)], measured_quad=True)
        self.assertEqual(cmd["reason"], "safety_distance")
        self.assertEqual(WindowGuidance().step(pose)["reason"], "safety_distance")
        self.assertEqual(WindowMission(WindowSettings(), dry_run=True).unsafe(pose), "safety_distance")
        moving = dict(obs, v=[0., 0., .5])
        self.assertEqual(WindowGuidance().step(moving)["reason"], "braking_margin")
        self.assertEqual(WindowGuidance().step(dict(obs, guard_plane=[]))["reason"], "invalid_guard_plane")

    def test_coherent_stereo_gradient_only_corrects_coarse_pitch(self):
        fit, out = _sequence(skew=1.25)
        free = _sequence(skew=1.25, peer_frames=0)[1]
        self.assertGreater(abs(free["normal"][1]), .08)
        self.assertLess(abs(out["normal"][1]), .01)
        self.assertEqual(fit.pose_review["mode"], "gravity_guide")
        self.assertTrue(out["coarse_only"])
        self.assertFalse(out["precise"])
        self.assertFalse(out.get("recheck_eligible"))
        self.assertEqual(out["sigma_a"], free["sigma_a"])
        self.assertGreaterEqual(out["sigma_d"], free["sigma_d"])
        self.assertLessEqual(out["parallax"], free["parallax"])
        self.assertGreater(out["sigma_a"], fit.cfg.recheck_sigma_deg)
        # 控制器的精锁和复核都不能消耗这次粗引导。
        ctl = WindowGuidance()
        p = np.zeros(3)
        ray = np.array([0., 0., 1.])
        obs = dict(out, t=2.2, p=p, box_ray=ray, optical=ray, z=4.)
        self.assertFalse(ctl._check_fit(obs, 2.2, p, ray, ray, 4.)[-1])
        self.assertIsNone(ctl.lock)
        self.assertIsNone(ctl.verify_reference(obs, None, allow_identity=True))

    def test_previous_lock_cannot_replace_raw_braking_uncertainty(self):
        model = GuidanceFit(_CAM)
        x = .115 * np.array([-1., 1., 1., -1.])
        y = -.5 + .058 * np.array([-1., -1., 1., 1.])
        z = 3.6
        disp = np.full(4, 48. / z)
        for i in range(12):
            p = np.array([.012*i, 0., 0.])
            q = np.c_[x-p[0], y] * 800. / z + [480., 270.]
            q[2, 0] += .65
            out = model.add(.2*i, p, _ROT, q, disp, review_peer=q-np.c_[disp, np.zeros(4)],
                            review_slant_deg=np.degrees(np.arctan(p[0]/z)))
        self.assertTrue(out["coarse_only"])
        self.assertGreater(out["sigma_a"], 8.)
        link = Approach(dry_run=True)
        center = np.array([0., .5, z])
        ray = (center-p) / np.linalg.norm(center-p)
        link.control.lock = link.control.identity = (2., center, np.array([0., 0., -1.]))
        obs = dict(out, t=2.2, dt=.2, p=p, yaw=0., v=[0., 0., .55], R=_ROT, pose_ok=True,
                   seen=True, z=z, optical=[0., 0., 1.], box_ray=ray, ray=ray)
        cmd, _, _ = link.step(obs, [(12, obs)], measured_quad=True)
        self.assertEqual(cmd["reason"], "braking_margin")
        self.assertEqual(cmd["v"], [0.] * 3)

    def test_real_tilt_survives_even_if_gray_match_misses_the_slope(self):
        for pitch in (-7., 8.):
            for gray_flat in (False, True):
                with self.subTest(pitch=pitch, gray_flat=gray_flat):
                    _, out = _sequence(pitch=pitch, gray_flat=gray_flat)
                    self.assertFalse(out.get("coarse_only"))
                    self.assertFalse(out["precise"])
                    self.assertGreater(abs(out["normal"][1]), .08)

    def test_coarse_guide_cannot_resume_even_before_first_lock(self):
        link = Approach(dry_run=True)
        _, guide = _sequence(skew=1.25)
        self.assertTrue(guide["coarse_only"])

        def send(i, estimate):
            # 新的合成观测必须携带与包头对应的整段视图历史。
            pose = dict(t=.2*(12+i), dt=.2, p=[0., 0., 0.], yaw=0., v=[0.]*3, R=_ROT.tolist(), pose_ok=True)
            if "fit_evidence" in estimate:
                record = estimate["fit_evidence"]
                stamps = [.2*j for j in range(13+i-len(record["stamps"]), 13+i)]
                estimate = dict(estimate, fit_evidence=dict(record, stamps=stamps))
            obs = dict(pose, **estimate, seen=True, z=4., optical=[0., 0., 1.],
                       box_ray=[0., 0., 1.], ray=[0., 0., 1.])
            return link.step(pose, [(i, obs)], measured_quad=True)[0]

        send(0, {})
        self.assertIsNone(link.control.lock)
        self.assertTrue(link.suspend())
        self.assertEqual(send(1, {})["reason"], "recheck_once")
        for i in (2, 3):
            cmd = send(i, guide)
            self.assertEqual(cmd["reason"], "ambiguous_wait")
            self.assertEqual(cmd["v"], [0.] * 3)
            self.assertEqual(cmd["yaw_rate"], 0.)
            self.assertTrue(link.rechecking)
            self.assertIsNone(link.first_match)
        self.assertEqual(send(4, {})["reason"], "recheck_once")
        send(5, {})
        self.assertFalse(link.rechecking)

    def test_missing_history_and_wrong_slant_cannot_use_gravity(self):
        for change in (dict(peer_frames=1), dict(peer_frames=4), dict(peer_frames=11), dict(slant_bias=9.)):
            with self.subTest(change=change):
                model, out = _sequence(skew=1.25, **change)
                if change.get("peer_frames") == 11:
                    self.assertEqual(len(model.views), 12)
                    self.assertEqual(sum(v.peer_dx is not None for v in model.views), 11)
                self.assertFalse(out.get("coarse_only"))
                self.assertGreater(abs(out["normal"][1]), .08)

    def test_rim_cannot_validate_gravity_corrected_inner_normal(self):
        model, out = _sequence(skew=1.25)
        rim = RimReview(_CAM, model.cfg)
        v = model.views[-1]
        alt = dict(out, precise=True, sigma_a=1.)
        name = "vb09.perception.window.pane_rim."
        with patch(name+"_rim", side_effect=[v.uv, v.uv-[12., 0.]]*2), \
                patch(name+"match_window", return_value=[12.]*4), patch.object(rim.fit, "add", return_value=alt):
            for coarse in (False, True):
                inner = dict(out, coarse_only=coarse)
                review = rim.add(None, None, None, None, v.uv, v.uv-[12., 0.], dict(t=v.stamp, angle=3.),
                                 v.origin, _ROT, inner, model.views)
                self.assertEqual(review is None, coarse)
                self.assertEqual(inner["precise"], not coarse)


if __name__ == "__main__":
    unittest.main()
