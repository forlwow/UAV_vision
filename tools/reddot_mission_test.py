"""20 cm 红点回归。只用 ROS 桩和临时档案，不依赖相机或飞行日志。

python3 tools/reddot_mission_test.py --quick        # 搜索、确认、锁定条件
python3 tools/reddot_mission_test.py                # 另跑七个实时闭环，含 J 激光降落与移动红点
python3 tools/reddot_mission_test.py --quick --photo <原始jpg>
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'sim/stubs'), str(ROOT / 'sim'), str(ROOT)]
import rospy
from dot20 import direction, disk, render
from patrol_live_test import _FakeCtx, _StepClock
from vb09.flight import config as C
from vb09.flight.height_policy import Estimate
from vb09.flight.steps import patrol
from vb09.flight.steps.dock import Hold, _follow_sample
from vb09.flight.steps.base import StepBack, StepFail
from vb09.flight.steps.track import Refine, CommitTrack, _lock_from
from vb09.flight.target_in import GateInput
from vb09.flight.ctx import F
from vb09.perception.reddot.config import DotConfig
from vb09.perception.reddot.detect import DotDetectorCore
from vb09.perception.reddot.locate import DotLocator
from vb09.perception.stereo_rig import StereoRig
from vb09.perception.reddot.wire import frame_from_msg, frame_to_msg
from vision_bridge import make_T_BC

SCENARIOS = ('patrol_dot20_loss', 'patrol_dot20_dock', 'patrol_dot20_dash', 'patrol_dot20_side_dash',
             'patrol_dot20_dock_height', 'patrol_dot20_follow', 'patrol_dot20_follow_loss',
             'patrol_dot20_laser_dock', 'patrol_dot20_laser_dash', 'patrol_dot20_laser_resume',
             'patrol_dot20_laser_timeout', 'patrol_dot20_laser_drift')


class Search(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = {}
        cv2.setNumThreads(1)
        cls.rig = StereoRig.from_file(str(ROOT / 'stereo_calib.yaml'), (1920, 1080), .5)
        cls.cfg = DotConfig()
        cls.det = DotDetectorCore(cls.rig, cls.cfg)

    def observe(self, distance, angle, bearing):
        # 水平观察角和纸面倾角独立。每组从空轨迹开始，测停稳后的 6 帧。
        center = distance * direction(bearing)
        disks = [disk(center, -direction(bearing + angle))]
        loc = DotLocator(self.cfg, self.rig.f, self.rig.R1)
        ids, stamps = set(), set()
        for j in range(6):
            t = 100. + j / 15.
            pose = make_T_BC(0., 0., 0., (0., .001 * (j % 3 - 1), 0.))
            left, right = render(self.rig, pose, disks)
            fr = frame_from_msg(frame_to_msg(self.det.process(left, right, t)))
            loc.update(fr, pose, t)
            st = dict(loc.extra(fr, pose), t=t, pose='ok')
            ctx = SimpleNamespace(gate_in=SimpleNamespace(latest=lambda: (st, 0.)))
            patrol.PatrolObserve._observe(ctx, t + .2, 100., stamps, ids)
            if any(c['id'] in ids and np.linalg.norm(c['aim'] - center) < 1. for c in st['cands']):
                return j + 1
        return None

    def test_search(self):
        for distance in (3, 5, 8, 10):
            for angle in (0, -30, 30, -45, 45, -55, 55, -60, 60, -70, 70):
                for bearing in (-22.5, 0, 22.5):
                    with self.subTest(m=distance, angle=angle, bearing=bearing):
                        frame = self.observe(distance, angle, bearing)
                        if frame is not None:
                            self.assertGreaterEqual(frame, 3)
                        if abs(angle) <= 55:
                            self.assertIsNotNone(frame, '中心或两档交界处漏检')
                        self.results.setdefault(abs(angle), []).append(frame)

    @classmethod
    def tearDownClass(cls):
        for angle, frames in sorted(cls.results.items()):
            print('%d° 触发且位置误差 <1m %d/%d' %
                  (angle, sum(f is not None for f in frames), len(frames)))


class Review(unittest.TestCase):
    def test_confirmation_freshness(self):
        # 回包刚到不等于图像刚拍。先验证巡逻提示，再让同一目标持续发布至输入 yes。
        for delay, expected in ((.2, 7), (.50, 7), (.501, None), (.8, None)):
            with self.subTest(delay=delay):
                clock = _StepClock(dt=.05)
                goal = (1., 0., 1.5)
                step = patrol.PatrolObserve(dict(speed_mps=.5, turn_rate_deg_s=25.), 0, 0.)

                def latest():
                    return dict(t=clock.t - delay, pose='ok', cands=[
                        dict(id=7, hits=10, score=.9, n_st=8, age=0.)]), 0.

                ctx = _FakeCtx((0., 0., 0.), clock, latest)
                ctx.keys, ctx.flags = Mock(), {'review_yes'}
                ids = set()
                step._observe(ctx, clock.t, clock.t - 1.5, set(), ids)
                self.assertEqual(ids, {7})
                with patch.object(rospy.Time, 'now', side_effect=clock.now), \
                        patch.object(patrol, 'navigation_estimate',
                                     return_value=Estimate(goal, (0., 0., 0.), 0., 0., True, 0)), \
                        patch.object(patrol, 'time', SimpleNamespace(monotonic=lambda: clock.t)), \
                        patch.object(patrol, 'telem_put'):
                    chosen = step._review(ctx, goal, 'P1', 1, ids)
                self.assertEqual(chosen, expected)
                self.assertEqual(len(ctx.gate_in.selected), int(expected is not None))

    def test_oblique_detection_is_not_a_lock(self):
        good = dict(sig=(1., 1., 5.), n=(-1., 0., 0.))
        self.assertFalse(Refine._judge(good, True))
        for sample, still in ((None, True), (good, False), (dict(good, sig=(1., 1., 20.)), True),
                              (dict(good, sig=(8., 1., 5.)), True),
                              (dict(good, n=None, n_state='ambig'), True)):
            with self.subTest(sample=sample, still=still):
                self.assertTrue(Refine._judge(sample, still))

    def test_repeat_review_after_short_delay_spike(self):
        for dwell, sector in ((1.5, 0), (.05, 3)):
            with self.subTest(dwell=dwell, sector=sector):
                self._spike(dwell, sector)

    def _spike(self, dwell, sector):
        # 第一次 yes 碰上 800ms 延迟，之后恢复到 200ms。包括最后一档刚好用完驻留时间。
        clock = _StepClock(dt=.05)
        goal = (1., 0., 1.5)
        step = patrol.PatrolObserve(dict(speed_mps=.5, turn_rate_deg_s=45.), 0, 0.)
        ctx = _FakeCtx((0., 0., 0.), clock, None)
        ctx.keys, ctx.flags = Mock(), set()
        review_ticks = []

        def latest():
            if not review_ticks:
                return dict(t=clock.t, pose='ok', cands=[
                    dict(id=7, hits=12, score=.9, n_st=10, age=0.)]), 0.
            delay = .8 if len(review_ticks) == 1 else .2
            return dict(t=clock.t - delay, pose='ok', cands=[
                dict(id=7, hits=12, score=.9, n_st=10, age=0.)]), 0.

        def tick():
            ctx.flags = set()
            if ctx.segs[-1][0] == 'patrol_review':
                if not review_ticks:
                    clock.t += .8
                review_ticks.append(clock.t)
                if len(review_ticks) == 1 or ctx.keys.begin_review.call_count == 2:
                    ctx.flags = {'review_yes'}
            return clock.step()

        ctx.gate_in.latest, ctx.tick = latest, tick
        point = dict(id='P1', scan_step_deg=90, dwell_s=dwell)
        with patch.object(rospy.Time, 'now', side_effect=clock.now), \
                patch.object(patrol, 'navigation_estimate', side_effect=lambda _:
                             Estimate(goal, (0., 0., 0.), ctx.yaw_sp, 0., True, 0)), \
                patch.object(patrol, 'time', SimpleNamespace(monotonic=lambda: clock.t)), \
                patch.object(patrol, 'telem_put'):
            handoff = step._scan(ctx, goal, point, 0., start_sector=sector)
        self.assertIsNotNone(handoff)
        self.assertEqual(ctx.keys.begin_review.call_count, 2)
        self.assertEqual(handoff['trk_id'], 7)
        self.assertEqual(handoff['sector_index'], sector + 1)
        self.assertEqual(len(ctx.gate_in.selected), 1)

    def test_recovery_needs_new_hit_and_new_consent(self):
        for case in ('replay', 'coast', 'no_second_yes', 'pause', 'different'):
            with self.subTest(case=case):
                clock = _StepClock(dt=.05)
                step = patrol.PatrolObserve(dict(speed_mps=.5, turn_rate_deg_s=45.), 0, 0.)
                goal = (1., 0., 1.5)
                ctx = _FakeCtx((0., 0., 0.), clock, None)
                ctx.keys = Mock()
                rejected, budgets = set(), {}
                started = clock.t

                def latest():
                    dt = clock.t - started
                    if dt < .1:
                        return None, float('inf')
                    t = started if case == 'replay' else clock.t
                    age = dt if case == 'coast' else 0.
                    return dict(t=t, pose='ok', cands=[
                        dict(id=8 if case == 'different' else 7, hits=9, score=.9, n_st=4, age=age)]), 0.

                def tick_hold(*_):
                    clock.step()
                    dt = clock.t - started
                    ctx.flags = {'review_yes'} if dt < .15 else set()
                    if case == 'pause' and dt > .4 and not budgets:
                        raise StepBack('M')
                    if case == 'different' and dt > .4:
                        ctx.flags = {'review_no'}
                    return clock.t

                ctx.gate_in.latest = latest
                with patch.object(step, '_tick_hold', side_effect=tick_hold), \
                        patch.object(patrol, 'time', SimpleNamespace(monotonic=lambda: clock.t)), \
                        patch.object(patrol, 'telem_put'):
                    def review():
                        return step._review(ctx, goal, 'P1', 1, {7}, budgets=budgets, rejected=rejected)
                    if case == 'pause':
                        with self.assertRaises(StepBack):
                            review()
                        self.assertTrue(0 < budgets[7] < patrol.REVIEW_TIMEOUT_S)
                    self.assertIsNone(review())
                self.assertFalse(ctx.gate_in.selected)
                self.assertEqual(rejected, {8} if case == 'different' else set())
                if case in ('replay', 'coast'):
                    self.assertEqual(ctx.keys.begin_review.call_count, 1)
                    self.assertLess(clock.t - started, C.PATROL_REVIEW_RECOVERY_S + .2)
                elif case in ('no_second_yes', 'pause'):
                    self.assertEqual(ctx.keys.begin_review.call_count, 3 if case == 'pause' else 2)
                    self.assertAlmostEqual(clock.t - started, patrol.REVIEW_TIMEOUT_S, delta=.1)


class Follow(unittest.TestCase):
    def setUp(self):
        self.clock = _StepClock(dt=.05)
        for patcher in (patch.object(rospy.Time, 'now', side_effect=self.clock.now),
                        patch.object(F, "tele", SimpleNamespace(pose=SimpleNamespace(pose=SimpleNamespace(
                            position=SimpleNamespace(x=0., y=0., z=1.5))))),
                        patch.multiple(C, create=True, TARGET_KIND='reddot', GATE_DOCK_FOLLOW=True, GATE_DOCK_HOLD_S=1.,
                                       GATE_DOCK_D=3., GATE_XY_MAX=10., GATE_Z_MIN_DZ=.8, GATE_Z_MAX_DZ=2.2)):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.ctx = ctx = _FakeCtx((0., 0., 0.), self.clock, None)
        ctx.pos = lambda: (0., 0., 1.5)
        ctx.fail = Mock(side_effect=StepFail("退出跟随"))
        ctx.yaw_step, ctx.again = Mock(), Mock()
        ctx.gate_in = GateInput()
        ctx.gate_in.send_select = Mock(return_value=20)
        ctx.track = dict(sel=dict(trk_id=7, seq=19))
        self.lock = _lock_from(dict(c=(3., 0., 1.5), aim=(3., 0., 1.5), sel=ctx.track['sel']), 'reddot')
        self.lock['locked'] = True
        self.lock.d_in = (1., 0., 0.)

    def send(self, **kw):
        st = dict(t=self.clock.t - .2, target=(3.1, .15, 1.6), pose='ok', src='dot_fused', published=True,
                  sd_cm=[4., 3., 3.], trk_id=7, age_ms=0, stage='follow',
                  sel=dict(mode='follow', state='bound', trk_id=7, seq=20))
        st.update(kw)
        self.ctx.gate_in.on_status(SimpleNamespace(data=json.dumps(st)))

    def test_only_same_fresh_stereo_measurement(self):
        self.send()
        self.assertTrue(_follow_sample(self.ctx, self.lock, 20, self.clock.t)[0])
        for change in (dict(trk_id=8), dict(sel=dict(mode='follow', state='bound', trk_id=7, seq=21)),
                       dict(stage='coast'), dict(age_ms=10), dict(src='dot_size'), dict(published=False),
                       dict(ver_bad=True), dict(sd_cm=[18., 1., 1.]), dict(pose='bad')):
            self.clock.step()
            self.send(**change)
            self.assertIsNone(_follow_sample(self.ctx, self.lock, 20, self.clock.t)[0], change)
        self.clock.t += .9
        self.send(t=self.clock.t - .8)
        self.assertIsNone(_follow_sample(self.ctx, self.lock, 20, self.clock.t)[0])

    def test_three_distinct_frames_and_limited_motion(self):
        def tick():
            self.clock.step()
            if len(self.ctx.holds) % 2:
                self.send()
            return self.clock.dt
        self.ctx.tick = tick
        Hold().run(self.ctx, self.lock)
        points = np.array(self.ctx.holds)
        np.testing.assert_allclose(points[:5], np.tile(self.ctx.pos(), (5, 1)))
        self.assertTrue(np.all(points[-1] > self.ctx.pos()))
        self.assertLessEqual(np.linalg.norm(np.diff(points, axis=0), axis=1).max(), .015001)
        self.ctx.yaw_step.assert_called()
        self.assertEqual(self.ctx.gate_in.send_select.call_args.args[0], {'mode': 'none'})

    def test_replay_jump_fence_and_manual_exit(self):
        for case in ('replay', 'jump', 'fence', 'operator'):
            with self.subTest(case=case):
                self.ctx.holds.clear()
                def tick():
                    self.clock.step()
                    if case == 'operator':
                        raise StepBack('M')
                    if case != 'replay' or len(self.ctx.holds) == 1:
                        self.send(target=(3., .65 if case == 'jump' else .15, 1.5))
                    return self.clock.dt
                self.ctx.tick = tick
                with patch.object(C, 'GATE_XY_MAX', .04 if case == 'fence' else 10.):
                    with self.assertRaises(StepBack if case == 'operator' else StepFail):
                        Hold().run(self.ctx, self.lock)
                self.assertTrue(all(p == self.ctx.pos() for p in self.ctx.holds))
                self.assertEqual(self.ctx.gate_in.send_select.call_args.args[0], {'mode': 'none'})

    def test_locator_rejects_other_selection_ambiguity_and_reset(self):
        rig = StereoRig.from_file(str(ROOT / 'stereo_calib.yaml'), (1920, 1080), .5)
        loc = DotLocator(DotConfig(), rig.f, rig.R1)
        det = DotDetectorCore(rig, loc.cfg)
        pose = make_T_BC(0., 0., 0., (0., 0., 0.))
        def frame(t, ys):
            pair = render(rig, pose, [disk(np.array([3., y, 0.]), -direction(0)) for y in ys])
            return loc.update(det.process(*pair, t), pose, t)
        for i in range(10):
            frame(i * .1, [0.])
        tid = loc.tracks[0].id
        loc.select(dict(mode='track', trk_id=tid, seq=19))
        loc.select(dict(mode='follow', trk_id=tid, seq=20, from_seq=18))
        self.assertEqual(loc.sel['mode'], 'track')
        loc.select(dict(mode='follow', trk_id=tid, seq=20, from_seq=19))
        self.assertFalse(frame(1., [-.14, .14]).target.valid)
        self.assertFalse(frame(1.1, [.8]).target.valid)
        self.assertEqual(frame(1.2, [.03]).stage, 'follow')
        loc.reset()
        self.assertIsNone(loc.sel)
        self.assertNotEqual(frame(1.3, [.03]).stage, 'follow')


class Launch(unittest.TestCase):
    """真 GateInput 与判定器，假时钟、位姿及按键。只运行到 Commit 返回。"""
    def setUp(self):
        self.clock = _StepClock(dt=.05)
        self.origin = (0., 0., 1.5)
        pose = SimpleNamespace(pose=SimpleNamespace(position=SimpleNamespace(x=0., y=0., z=1.5)))
        for p in (patch.object(rospy.Time, 'now', side_effect=self.clock.now),
                  patch.object(F, 'tele', SimpleNamespace(pose=pose)),
                  patch.multiple(C, TARGET_KIND='reddot', GATE_CONFIRM_DASH=True, GATE_CONFIRM_TIMEOUT=1.5)):
            p.start()
            self.addCleanup(p.stop)
        self.step = CommitTrack()
        self.ctx = _FakeCtx(self.origin, self.clock, None)
        self.ctx.gate_in = GateInput()
        self.ctx.keys, self.ctx.back_ok = Mock(), True
        self.ctx.plan = SimpleNamespace(ok=True, dir=(1., 0., 0.), S=self.origin, v=C.DASH_V,
                                        summary=lambda: 'test', need_confirm=False, slow_why='test')
        self.ctx.pos = lambda: self.origin
        self.ctx.vel = lambda: (0., 0., 0.)
        self.ctx.fail = Mock(side_effect=StepFail("起跑取消"))
        self.ctx.t_log = self.clock.t
        self.send()
        self.ctx.locked = _lock_from(self.ctx.gate_in.latest_valid(), 'reddot')
        self.ctx.locked['locked'] = True

    def send(self, **kw):
        st = dict(t=self.clock.t - .2, target=(3., 0., 1.5), pose='ok', src='dot_fused', published=True,
                  sd_cm=[4., 1., 1.], n=(-1., 0., 0.), n_state='ok', n_sd_deg=2., trk_id=7,
                  sel=dict(state='bound', trk_id=7, seq=19), age_ms=0)
        st.update(kw)
        self.ctx.gate_in.on_status(SimpleNamespace(data=json.dumps(st)))

    def test_stale_observation_must_block_go(self):
        self.assertTrue(self.step.on_go(self.ctx))
        self.clock.t += C.GATE_STATUS_MAX_AGE + .1
        self.assertFalse(self.step.on_go(self.ctx))

    def test_latest_only_identity_age_quality_and_geometry(self):
        for changes in (dict(stage='lost', published=False), dict(ver_bad=True), dict(pose='bad'),
                        dict(sel=dict(state='lost', trk_id=7, seq=19)), dict(trk_id=8),
                        dict(trk_id=8, sel=dict(state='bound', trk_id=8, seq=19)),
                        dict(sel=dict(state='bound', trk_id=7, seq=20)),
                        dict(age_ms=350), dict(age_ms=None), dict(age_ms=-1),
                        dict(sd_cm=[4., 4., 1.]), dict(sd_cm=[12., 1., 1.]),
                        dict(n=None, n_state='ambig'), dict(n=(-.8, .6, 0.)),
                        dict(target=(3.4, 0., 1.5)), dict(target=(3., .6, 1.5))):
            with self.subTest(changes=changes):
                self.clock.t += .1
                self.send(**changes)
                self.assertIsNotNone(self.ctx.gate_in.latest_valid())
                self.assertFalse(self.step.on_go(self.ctx))
                self.clock.t += .1
                self.send()
                self.assertTrue(self.step.on_go(self.ctx))

    def test_replay_after_loss_and_malformed_data(self):
        t = self.clock.t - .2
        self.clock.step()
        self.send(stage='lost', published=False)
        for stamp in (t, t + .05, self.clock.t + 1.):
            self.send(t=stamp)
            self.assertFalse(self.step.on_go(self.ctx))
        self.clock.step()
        self.send()
        self.assertTrue(self.step.on_go(self.ctx))
        self.ctx.gate_in.on_status(SimpleNamespace(data='{'))
        self.assertFalse(self.step.on_go(self.ctx))
        self.clock.t += 1.
        self.send(t=self.clock.t - .8, age_ms=400.)
        self.assertFalse(self.step.on_go(self.ctx))

    def _run(self, inputs, lost=(), moving=0, slow=False):
        ticks = []
        self.ctx.plan.need_confirm = slow
        if slow:
            self.ctx.plan.v = C.DASH_V - .2

        def tick():
            ticks.append(self.clock.step())
            i = len(ticks)
            self.ctx.flags = set(inputs.get(i, ''))
            self.send(published=i not in lost)
            return self.clock.dt

        self.ctx.tick = tick
        self.ctx.vel = lambda: (.3 if len(ticks) < moving else 0., 0., 0.)
        self.assertIs(self.step.run(self.ctx, self.ctx.locked), self.ctx.locked)
        return len(ticks)

    def test_loss_while_settling_invalidates_g_even_if_recovered(self):
        self.assertEqual(self._run({1: 'g', 16: 'g'}, lost={5}, moving=12), 16)

    def test_veto_has_fixed_deadline_and_requires_a_new_key(self):
        with self.assertRaises(StepFail):
            self._run({i: 'g' for i in range(1, 40)}, lost={1})
        self.assertLess(self.clock.t, 101.6)

    def test_auto_respects_veto_and_slow_plan_still_requires_y(self):
        with patch.object(C, 'GATE_CONFIRM_DASH', False):
            with patch.object(self.step, 'on_go', return_value=False):
                with self.assertRaises(StepFail):
                    self._run({})
            self.assertEqual(self._run({1: 'g', 3: 'y'}, slow=True), 3)

    def test_auto_does_not_move_on_relock(self):
        self.clock.step()
        self.send(target=(3., .08, 1.5))
        with patch.object(C, 'GATE_CONFIRM_DASH', False), \
                patch('vb09.flight.steps.track.make_plan') as plan:
            with self.assertRaises(StepFail):
                self._run({})
            plan.assert_not_called()

    def test_missing_lock_or_plan_blocks_go(self):
        for key in ('locked', 'plan'):
            with self.subTest(key=key), patch.object(self.ctx, key, None):
                self.assertFalse(self.step.on_go(self.ctx))

    def test_replan_requires_confirmation_of_new_speed(self):
        def replan(ctx, *_):
            ctx.plan = SimpleNamespace(**vars(ctx.plan))
            ctx.plan.need_confirm = True
            ctx.plan.v -= .2
            return ctx.plan

        send = self.send
        with patch('vb09.flight.steps.track.make_plan', side_effect=replan) as plan, \
                patch('vb09.flight.steps.track.turn_to'), \
                patch.object(self, 'send', side_effect=lambda **kw: send(target=(3., .08, 1.5), **kw)):
            self.assertEqual(self._run({1: 'g', 3: 'g', 5: 'y'}), 5)
        plan.assert_called_once()
        self.assertEqual(self.ctx.locked.sel_seq, 19)


def check_photo(path):
    sys.path.insert(0, str(ROOT / 'docs/validation'))
    import reddot_photo_sweep as sweep
    if hashlib.sha256(path.read_bytes()).hexdigest() != sweep.SHA:
        raise ValueError('照片与基准原图不一致，请检查文件')
    photo = cv2.imread(str(path))
    rows = list(sweep.evaluate(photo, .5, False, 90, 16, diameters=(20,)))
    if len(rows) != 24:
        raise AssertionError('照片扫描组数异常')
    for row in rows:
        distance, _, angle, _, _, _, trials, review, extra = row[:9]
        print('照片纸片 %dm %d° 提示 %d/%d 额外提示 %d' % (distance, angle, review, trials, extra))
        if angle <= 55 and review < 15:
            raise AssertionError('原图纸片召回退化: %s' % row)


def run_scenario(scenario):
    print('开始 ' + scenario, flush=True)
    try:
        p = subprocess.run([sys.executable, '-u', str(ROOT / 'sim/run_sim.py'), scenario],
                           env=dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
                                    SIM_WEB_SEL='', PYTHONOPTIMIZE='0'),
                           stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           cwd=ROOT, timeout=160, text=True)
    except subprocess.TimeoutExpired as exc:
        print(scenario, '超时', (exc.stdout or b'').decode('utf8', 'replace')[-2000:])
        return False
    expected = (('持续断流按期结束巡逻，仅交接 PX4 一次',) if scenario == 'patrol_dot20_laser_timeout'
                else ('20cm 确认', '巡逻结果'))
    if (p.returncode or 'Traceback' in p.stdout or '[stub] callback error' in p.stdout or '遥测/日志出错' in p.stdout
            or not all(token in p.stdout for token in expected)):
        print(p.stdout)
        return False
    print(p.stdout.split('======\n')[-1])
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--photo', type=Path)
    parser.add_argument('--strict', action='store_true', help='将已知失败也计入失败退出码')
    args = parser.parse_args()
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if args.photo:
        check_photo(args.photo)
    ok = result.wasSuccessful()
    for case, detail in result.expectedFailures:
        print('已知失败 %s  %s' % (case.id(), detail.strip().splitlines()[-1]))
        if args.strict or 'AssertionError:' not in detail:
            ok = False
    if not args.quick:
        # 各场景按墙钟生成双目帧。限制并发，避免 CI 上的图像处理积压使观测过期。
        workers = min(3, os.cpu_count() or 1)
        print('闭环场景 %d 个，最多 %d 个并行' % (len(SCENARIOS), workers), flush=True)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(run_scenario, SCENARIOS))
        print('闭环场景通过 %d/%d' % (sum(results), len(results)))
        ok = all(results) and ok
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
