"""离线复核的身份票不授予新锁、到位票或跨时钟运动。"""
import unittest

import numpy as np

from tools.window_seed.tests.kit.test_guidance_link import fit, pose
from vb09.perception.window.guidance_link import Approach
from vb09.perception.window.hover import WindowHover
from vb09.perception.window.settings import WindowSettings


def sample(i, **kw):
    data = fit(i, center=[0., 0., 4.4], z=4.4, sigma_a=1.7, precise=False,
               identity_only=True, recheck_eligible=True, angle=25.)
    return dict(data, **kw)


class EvidenceTest(unittest.TestCase):
    def locked(self, **settings):
        cfg = WindowSettings(**settings)
        link = Approach(dry_run=True, hover=WindowHover(cfg), geometry=cfg.geometry())
        obs = fit(0, center=[0., 0., 4.4], z=4.4)
        link.step(pose(0), [(0, obs)], measured_quad=True)
        self.assertTrue(link.control.lock_valid(0.))
        self.assertTrue(link.suspend())
        return link

    def send(self, link, i, **kw):
        cmd, _, frozen = link.step(pose(i), [(i, sample(i, **kw))], measured_quad=True)
        self.assertFalse(frozen or cmd["arrived"])
        return cmd

    def stopped(self, cmd):
        self.assertEqual(cmd["v"], [0.] * 3)
        self.assertEqual(cmd["yaw_rate"], 0.)

    def test_identity_pair_is_bounded_and_does_not_update_geometry(self):
        link = self.locked()
        ctrl = link.control
        ref, coarse = ctrl.lock, link.coarse
        first = self.send(link, 1)
        self.stopped(first)
        self.assertEqual(first["reason"], "recheck_once")
        second = self.send(link, 2, center=[.03, 0., 4.4])
        self.assertEqual(second["reason"], "recent_fit")
        self.assertLessEqual(np.linalg.norm(second["v"]), .20)
        self.assertIs(ctrl.lock, ref)
        self.assertIs(ctrl.identity, ref)
        self.assertIs(link.coarse, coarse)
        self.assertFalse(ctrl.arrival_votes or ctrl.headings or ctrl.ranges or link.rechecking)
        self.stopped(self.send(link, 3))
        self.assertFalse(ctrl.lock_valid(2.01))

    def test_identity_pair_cannot_override_safety_or_wrong_geometry(self):
        for bad in (dict(hits=4), dict(sigma_a=1.81), dict(sigma_d=.081),
                    dict(parallax=.74), dict(precise=True), dict(recheck_eligible=False),
                    dict(coarse_only=True), dict(z=4.58), dict(z=2.99),
                    dict(center=[.16, 0., 4.4]), dict(normal=[.07, 0., -.998]),
                    dict(box_ray=[.05, 0., 1.]), dict(world_id=1)):
            with self.subTest(bad=bad):
                link = self.locked()
                self.stopped(self.send(link, 1))
                self.stopped(self.send(link, 2, **bad))
                self.assertTrue(link.rechecking)
                self.assertEqual(link.control.lock[0], 0.)
                self.assertFalse(link.control.arrival_votes)

    def test_repeated_exposure_cannot_complete_pair(self):
        link = self.locked()
        self.stopped(self.send(link, 1))
        self.stopped(link.step(pose(2), [(2, sample(1))], measured_quad=True)[0])
        self.assertTrue(link.rechecking)
        self.assertFalse(link.control.arrival_votes)

    def test_no_initial_lock_no_expired_lock_or_disabled_threshold(self):
        link = Approach(dry_run=True, hover=WindowHover(WindowSettings()))
        for i in (0, 1):
            self.stopped(self.send(link, i))
        self.assertIsNone(link.control.lock)
        link = self.locked()
        self.stopped(self.send(link, 11))
        self.assertIsNone(link.first_match)
        link = self.locked(recheck_sigma_deg=1.5)
        self.stopped(self.send(link, 1))
        self.assertIsNone(link.first_match)
