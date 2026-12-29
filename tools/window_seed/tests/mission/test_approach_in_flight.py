"""抵近时短暂歧义和传输延迟重叠。只用模拟曝光及位姿，不启动设备。"""
import unittest

from tools.window_seed.tests.mission import test_pane_recheck as harness


class ApproachInFlightTest(unittest.TestCase):
    def prepare(self, *, two_failures=False, **settings):
        h = self.h = harness.PaneRecheckTest()
        h.start(**settings)
        self.last = h.host.last_seen
        self.lock = h.host.control.control.lock
        h.stopped(h.tick("ambiguous", visible_conflict=True))
        h.stopped(h.tick("ambiguous" if two_failures else None))
        h.stopped(h.tick(None))
        h.stopped(h.tick(None, visible_conflict=True))
        self.old = h.older()
        self.old.update(via="ambiguous", raw_quad=None, fit_reason="no_quad")
        h.stopped(h.tick(None))
        self.first = self.packet()
        self.requests = ((self.first["seq"], self.first["t"]),)
        self.assertAlmostEqual(self.first["t"], self.last + h.host.cfg.lost_timeout)

    def packet(self):
        f = self.h.older(center=[0., 0., 8.], normal=[0., 0., -1.], ray=[0., 0., 1.],
                         sigma_d=.02, sigma_a=.5, parallax=1., hits=6, precise=True)
        f.update(fit_reason="fit", corner_source="stereo_lines", disp=[6.]*4,
                 right_quad=[[x-6, y] for x, y in f["raw_quad"]])
        return f

    def step(self, packet=None, *, requests=None, speed=.07, **kwargs):
        h = self.h
        h.i += 1
        pose = dict(t=h.i*.2, p=[0., 0., h.z], v=[0., 0., speed], dt=.2, pose_ok=True,
                    yaw=0., R=[[1., 0., 0.], [0., -1., 0.], [0., 0., 1.]])
        self.assertTrue(h.host.valid_pose(pose))
        return h.host.update(pose, packet, requests=self.requests if requests is None else requests,
                             **kwargs)

    def test_old_ambiguity_then_in_flight_fit_needs_second_new_exposure(self):
        self.prepare()
        h = self.h
        h.stopped(self.step(self.old), "ambiguous_wait")
        self.assertEqual(h.host.failures, 2)
        second = self.packet()
        h.stopped(self.step(self.first), "recheck_once")
        self.assertIs(h.host.control.control.lock, self.lock)
        self.assertEqual(h.host.last_seen, self.last)
        self.assertAlmostEqual(h.host.review_until, self.first["t"] + .65)
        latest = self.packet()
        self.assertGreater(self.step(latest, auxiliary=(second,))["v"][2], 0.)
        self.assertFalse(h.host.control.rechecking)
        self.assertIsNone(h.host.review_until)

    def test_second_and_auxiliary_both_need_independent_matching_stereo(self):
        for key in ("latest", "auxiliary"):
            for defect in ("short_range", "center", "normal", "right", "disparity",
                           "vertical", "pose_reset", "wrong_seq", "weak", "bias", "history"):
                with self.subTest(key=key, defect=defect):
                    self.prepare()
                    h = self.h
                    h.stopped(self.step(self.old), "ambiguous_wait")
                    second = self.packet()
                    h.stopped(self.step(self.first), "recheck_once")
                    latest = self.packet()
                    item = latest if key == "latest" else second
                    if defect == "short_range":
                        item["obs"]["z"] = 2.9
                    elif defect == "center":
                        item["obs"]["center"] = [.21, 0., 8.]
                    elif defect == "normal":
                        item["obs"]["normal"] = [.08, 0., -.9968]
                    elif defect == "right":
                        item["right_quad"] = None
                    elif defect == "disparity":
                        item["disp"] = [None]*4
                    elif defect == "vertical":
                        item["right_quad"][0][1] += 12
                    elif defect == "pose_reset":
                        item["obs"]["reset"] = True
                    elif defect == "wrong_seq":
                        item["seq"] = self.first["seq"]
                    elif defect == "bias":
                        item["obs"]["fit_evidence"] = dict(conflict=True)
                    elif defect == "history":
                        item["obs"]["fit_evidence"] = dict(conflict=False, new_view=False, stamps=[item["t"]]*5)
                    elif defect == "weak":
                        item["obs"]["sigma_a"] = 3.
                    h.stopped(self.step(latest, auxiliary=(second,)))
                    self.assertEqual(h.host.stage, "HOLD")
                    self.assertEqual(h.host.last_seen, self.last)

    def test_second_batch_must_agree_internally_not_just_with_first(self):
        for shift in ("center", "normal"):
            with self.subTest(shift=shift):
                self.prepare()
                h = self.h
                h.stopped(self.step(self.old), "ambiguous_wait")
                second = self.packet()
                h.stopped(self.step(self.first), "recheck_once")
                latest = self.packet()
                for sign, item in ((1., second), (-1., latest)):
                    if shift == "center":
                        ray = [.015*sign, 0., 1.]
                        item["obs"].update(center=[.12*sign, 0., 8.], ray=ray, box_ray=ray)
                    else:
                        item["obs"]["normal"] = [.04*sign, 0., -.9992]
                h.stopped(self.step(latest, auxiliary=(second,)))
                self.assertEqual(h.host.stage, "HOLD")
                self.assertEqual(h.host.last_seen, self.last)

    def test_no_speculation_without_fresh_outstanding_request(self):
        for bad in ("missing", "prior", "later", "received", "moving", "hidden", "new_conflict",
                    "coarse", "expired_lock", "third_failure", "other_packet", "hard_conflict"):
            with self.subTest(bad=bad):
                self.prepare(two_failures=bad == "third_failure",
                             min_parallax_deg=2. if bad == "coarse" else .75)
                h = self.h
                opts, packet = {}, self.old
                seq, stamp = self.requests[0]
                if bad == "missing":
                    opts["requests"] = ()
                elif bad == "prior":
                    opts["requests"] = ((seq, h.host.conflict_at),)
                elif bad == "later":
                    opts["requests"] = ((seq, stamp+.1),)
                elif bad == "received":
                    opts["requests"] = ((self.old["seq"], stamp),)
                elif bad == "moving":
                    opts["speed"] = .15
                elif bad == "hidden":
                    opts["visible_pane"] = False
                elif bad == "new_conflict":
                    opts["visible_conflict"] = True
                elif bad == "expired_lock":
                    h.host.control.control.lock = (0., *self.lock[1:])
                elif bad == "other_packet":
                    packet = self.first
                    opts["requests"] = ((seq+1, stamp),)
                elif bad == "hard_conflict":
                    packet["fit_reason"] = "stereo_line_conflict"
                h.stopped(self.step(packet, **opts))
                self.assertEqual(h.host.stage, "HOLD")

    def test_no_renewal_when_request_times_out_or_vote_is_weak(self):
        for bad in ("timeout", "bad_edges", "weak", "wrong_pane", "missed_second",
                    "invisible_second", "taking_over", "unsafe", "moving_second"):
            with self.subTest(bad=bad):
                self.prepare()
                h = self.h
                if bad == "unsafe":
                    h.z = 5.1
                    h.stopped(self.step(), "safety_distance")
                else:
                    h.stopped(self.step(), "ambiguous_wait")
                    if bad == "timeout":
                        h.stopped(self.step(), "ambiguous_wait")
                        h.stopped(self.step(), "recheck_timeout")
                    elif bad == "taking_over":
                        h.stopped(h.tick(key="m"), "operator_takeover")
                        self.assertEqual(h.host.stage, "MANUAL")
                        continue
                    elif bad in ("weak", "bad_edges", "wrong_pane"):
                        if bad == "weak":
                            self.first["obs"]["precise"] = False
                        elif bad == "bad_edges":
                            self.first["right_quad"] = None
                        else:
                            self.first["obs"]["box_ray"] = [.08, 0., 1.]
                        h.stopped(self.step(self.first))
                    else:
                        h.stopped(self.step(self.first), "recheck_once")
                        if bad == "missed_second":
                            h.stopped(self.step())
                            h.stopped(self.step(), "recheck_timeout")
                        else:
                            h.stopped(self.step(self.packet(), visible_pane=bad != "invisible_second",
                                                speed=.15 if bad == "moving_second" else .07))
                self.assertEqual(h.host.stage, "HOLD")
                self.assertEqual(h.host.last_seen, self.last)


if __name__ == "__main__":
    unittest.main()
