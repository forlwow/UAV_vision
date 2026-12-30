"""远距交接使用模拟观测，兼容独立观测包。"""
import unittest

import numpy as np

if __package__:
    from tools.window_seed.check import make_reply
    from tools.window_seed.handoff import Handoff
else:
    from check import make_reply
    from handoff import Handoff


class TestSeed(unittest.TestCase):
    def setUp(self):
        self.meta = dict(v=1, task_id="inspection-1", seq=42, t_cap=100.0,
                         view="left_rect", calib_id="mock", size=[960, 540])
        self.mask = np.zeros((540, 960), bool)
        self.mask[200:300, 310:400] = True
        self.items = [dict(mask=self.mask, boundary="glass", score=.7),
                      dict(polygon=[[470, 210], [560, 210], [560, 290], [470, 290]],
                           boundary="frame_outer", score=.99)]
        self.reply = make_reply(self.meta, self.items)
        self.h = Handoff(self.meta)

    def select(self):
        self.assertTrue(self.h.select(self.reply, 0, 100.3, True, True))
        self.assertEqual(self.h.seed["boundary"], "glass")

    def test_takeover_and_no_remote_dependency(self):
        self.select()
        for t in [100.4, 100.5, 100.6, 100.7]:
            self.h.local(t, t, "W7", True, True)
        self.assertEqual(self.h.stage, "VERIFY")
        self.h.local(100.8, 100.8, "W7", True, True)
        self.assertEqual(self.h.stage, "LOCAL")
        for i in range(1, 51):  # 已进入近距，连续 5 s 只有本机帧
            t = 100.8 + i / 10
            self.h.local(t, t, "W7", True, False)
        self.assertFalse(self.h.select(self.reply, 1, t, False, True))
        self.assertEqual((self.h.stage, self.h.track_id), ("LOCAL", "W7"))
        self.h.tick(t + .3, False)
        self.assertEqual(self.h.reason, "local_timeout")

    def test_wrong_request_or_calibration(self):
        for key, value in dict(task_id="prev", seq=41, t_cap=99.9, view="right_rect",
                               size=[1920, 1080], calib_id="old", v=2).items():
            wrong = dict(self.reply, meta=dict(self.meta, **{key: value}))
            self.assertFalse(self.h.select(wrong, 0, 100.1, True, True))
        self.assertEqual(self.h.stage, "WAIT_SEED")

    def test_no_target_or_wrong_selection(self):
        self.assertFalse(self.h.select(make_reply(self.meta, []), 0, 100.2, True, True))
        self.assertFalse(self.h.select(self.reply, -1, 100.3, True, True))
        self.h.tick(101.1, True)
        self.assertEqual(self.h.reason, "seed_timeout")

    def test_late_reply_and_evicted_frame(self):
        self.assertFalse(self.h.select(self.reply, 0, 101.2, True, True))
        self.assertEqual(self.h.reason, "seed_timeout")
        h = Handoff(self.meta)
        self.assertFalse(h.select(self.reply, 0, 100.3, True, False))
        self.assertEqual(h.reason, "frame_evicted")

    def test_history_and_duplicates_do_not_count(self):
        self.select()
        for t in [100.1, 100.2, 100.4, 100.4, 100.4, 100.4]:
            self.h.local(t, 100.4, "W7", True, True)
        self.assertEqual(self.h.hits, 1)
        self.h.tick(100.5, False)
        self.assertEqual(self.h.reason, "handoff_incomplete")

    def test_neighbour_and_loss(self):
        self.select()
        self.h.local(100.4, 100.4, "W7", True, True)
        self.h.local(100.5, 100.5, "W8", True, True)
        self.assertEqual(self.h.reason, "local_lost")
        self.assertFalse(self.h.select(self.reply, 1, 100.6, True, True))

    def test_local_quality_loss_after_handoff(self):
        self.select()
        for t in [100.4, 100.5, 100.6, 100.7, 100.8]:
            self.h.local(t, t, "W7", True, True)
        self.h.local(100.9, 100.9, "W7", False, False)
        self.assertEqual((self.h.stage, self.h.reason), ("HOLD", "local_lost"))
        self.h.local(101.0, 101.0, "W7", True, True)
        self.assertEqual(self.h.stage, "HOLD")

    def test_clock_reset_and_future_frame(self):
        self.h.tick(99.0, True)
        self.assertEqual(self.h.reason, "clock_reset")
        self.h = Handoff(self.meta)
        self.select()
        self.h.local(100.6, 100.4, "W7", True, True)
        self.assertEqual(self.h.reason, "bad_frame_time")

    def test_invalid_inputs(self):
        other = self.mask.copy()
        other[10:20, 5:20] = True
        for bad in [dict(mask=other), dict(mask=self.mask.T), dict(score=float("nan")),
                    dict(boundary="unknown"), dict(mask=self.mask.astype(float))]:
            with self.assertRaises(ValueError):
                make_reply(self.meta, [dict(self.items[0], **bad)])
        with self.assertRaises(ValueError):
            make_reply(self.meta, [dict(self.items[1], polygon=[[0, 0], [0, 80], [960, 0]])])


if __name__ == "__main__":
    unittest.main()
