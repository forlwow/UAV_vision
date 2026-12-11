# -*- coding: utf-8 -*-
"""机载巡逻执行与定位判定的离线回归测试。"""

import ast
import math
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "sim" / "stubs"), str(ROOT)]

import rospy
from geometry_msgs.msg import PoseStamped, TwistStamped
from mavros_msgs.msg import EstimatorStatus
from nav_msgs.msg import Odometry

from vb09.flight import config as C
from vb09.flight.ctx import F
from vb09.flight.devices import KeyReader, Telemetry
from vb09.flight.height_policy import Estimate
from vb09.flight.steps import patrol as patrol_step
from vb09.flight.steps.base import StepFail


def _valid_telemetry(t_now, vins_t):
    tele = Telemetry()
    pose = PoseStamped()
    pose.header.stamp = rospy.Time(t_now)
    pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = 0.0, 0.0, 1.5
    pose.pose.orientation.w = 1.0
    vel = TwistStamped()
    vel.header.stamp = rospy.Time(t_now)
    est = EstimatorStatus()
    est.attitude_status_flag = True
    est.velocity_horiz_status_flag = True
    est.velocity_vert_status_flag = True
    est.pos_vert_abs_status_flag = True
    est.pos_horiz_rel_status_flag = True
    est.const_pos_mode_status_flag = False
    with patch.object(rospy.Time, "now", return_value=rospy.Time(t_now)):
        tele.set_pose(pose)
        tele.set_velocity(vel)
        tele.set_estimator_status(est)
    if vins_t is not None:
        with patch.object(rospy.Time, "now", return_value=rospy.Time(vins_t)):
            tele.set_vins_odom(Odometry())
    return tele


class _FakeGateIn:
    def __init__(self, frames_fn):
        self._frames_fn = frames_fn

    def latest(self):
        return self._frames_fn()


class _FakeCtx:
    def __init__(self, origin, clock, frames_fn):
        self.origin = origin
        self._clock = clock
        self.yaw_sp = 0.0
        self.t_log = 0.0
        self.outcome = ""
        self.holds = []
        self.segs = []
        self.gate_in = _FakeGateIn(frames_fn)

    def tick(self):
        return self._clock.step()

    def hold(self, p):
        self.holds.append(tuple(p))

    def set_seg(self, name, msg=None):
        self.segs.append((name, msg))


class _StepClock:
    def __init__(self, start=100.0, dt=1.0 / 30.0):
        self.t = start
        self.dt = dt

    def now(self):
        return rospy.Time(self.t)

    def step(self):
        self.t += self.dt
        return self.dt


class PatrolLiveTest(unittest.TestCase):
    def setUp(self):
        F.land_flag.clear()
        F.land_reason[0] = None

    def test_review_words_do_not_generate_movement_and_safety_keys_still_pass(self):
        reader_fd, writer_fd = os.pipe()
        try:
            with patch("sys.stdin", SimpleNamespace(fileno=lambda: reader_fd)):
                keys = KeyReader()
            keys.begin_review()
            os.write(writer_fd, b"y")
            self.assertEqual(keys.poll()[:2], (None, set()))
            os.write(writer_fd, b"es\n")
            self.assertEqual(keys.poll()[:2], (None, {"review_yes"}))
            os.write(writer_fd, b"yess\x7f\nno\nxlm")
            self.assertEqual(keys.poll()[:2], (None, {"review_yes", "review_no", "x", "l", "m"}))
            keys.end_review()
            os.write(writer_fd, b"st")
            self.assertEqual(keys.poll()[:2], ("s", {"t"}))
        finally:
            os.close(writer_fd)
            os.close(reader_fd)

    def test_patrol_exits_scan_early_and_confirms_or_continues(self):
        goal = (1.0, 0.0, 1.5)
        route = {"speed_mps": 0.5, "turn_rate_deg_s": 30.0, "confirm_hover_s": 2.0,
                 "outbound": [
                     {"id": "A", "x_m": 0., "y_m": 0., "z_m": 1.5},
                     {"id": "P1", "x_m": 1., "y_m": 0., "z_m": 1.5, "scan_step_deg": 90, "dwell_s": 2.0},
                     {"id": "P2", "x_m": 2., "y_m": 0., "z_m": 1.5, "scan_step_deg": 90, "dwell_s": 0.5},
                 ]}
        for response in ("yes", "no", "timeout", "expired"):
            with self.subTest(response=response):
                clock = _StepClock(dt=0.05)
                position = [0., 0., 1.5]
                review_start = []
                reviewed_holds = []
                clock_marks = []
                ctx = _FakeCtx((0., 0., 0.), clock, lambda: (None, float("inf")))
                ctx.keys = Mock()
                ctx.flags = set()

                def hold(point):
                    position[:] = point
                    ctx.holds.append(tuple(point))
                    if ctx.segs[-1][0] in ("patrol_review", "patrol_confirmed_hover"):
                        reviewed_holds.append(tuple(point))

                def tick():
                    dt = clock.step()
                    ctx.flags = set()
                    if ctx.segs and ctx.segs[-1][0] == "patrol_review":
                        if not review_start:
                            review_start.append(clock.t)
                        if clock.t - review_start[0] > 0.2 and response != "timeout":
                            ctx.flags = {"review_no" if response == "no" else "review_yes"}
                    return dt

                def latest():
                    if (tuple(position) != goal or ctx.segs[-1][0] not in ("patrol_scan", "patrol_review")
                            or (response == "expired" and review_start)):
                        return None, float("inf")
                    if not clock_marks:
                        clock_marks.append(clock.t)
                    return {"t": clock.t, "pose": "ok", "cands": [
                        {"id": 7, "hits": 4, "score": 0.9, "n_st": 3, "age": 0.0},
                    ]}, 0.0

                ctx.hold, ctx.tick = hold, tick
                ctx.gate_in = _FakeGateIn(latest)
                step = patrol_step.PatrolObserve(route, reset_count=0, heading=0.0)
                with patch.object(rospy.Time, "now", side_effect=clock.now), \
                        patch.object(patrol_step, "navigation_estimate",
                                     side_effect=lambda _: Estimate(tuple(position), (0., 0., 0.), ctx.yaw_sp, 0., True, 0)), \
                        patch.object(patrol_step, "time", SimpleNamespace(monotonic=lambda: clock.t)), \
                        patch.object(patrol_step, "telem_put") as telemetry:
                    step.run(ctx, None)
                self.assertLess(review_start[0] - clock_marks[0], 0.2)
                ctx.keys.begin_review.assert_called_once()
                ctx.keys.end_review.assert_called_once()
                self.assertTrue(reviewed_holds)
                self.assertEqual(set(reviewed_holds), {goal})
                if response == "yes":
                    self.assertIn("patrol_confirmed_hover", [name for name, _ in ctx.segs])
                    self.assertLessEqual(max(p[0] for p in ctx.holds), goal[0])
                else:
                    self.assertNotIn("patrol_confirmed_hover", [name for name, _ in ctx.segs])
                    self.assertAlmostEqual(max(p[0] for p in ctx.holds), 2.0)
                if response == "timeout":
                    states = [call.args[1] for call in telemetry.call_args_list]
                    self.assertIn(0, [v.get("remaining_s") for v in states])
                self.assertEqual(ctx.holds[-1], (0.0, 0.0, 1.5))
                self.assertFalse(F.land_flag.is_set())

    def test_navigation_estimate_tolerates_thread_skew_and_rejects_stale_or_future(self):
        t_now = 200.0
        # 回调线程在 safety_monitor 取 now 之后写入更新的 VINS 时间戳（轻微超前 10 ms）
        tele = _valid_telemetry(t_now, vins_t=t_now + 0.01)
        est = tele.navigation_estimate(rospy.Time(t_now), max_vins_age=0.5)
        self.assertIsNotNone(est)
        self.assertTrue(est.valid)

        # 严重超前（> 50 ms）或过期（> max_vins_age）或缺失均应拒绝
        self.assertIsNone(_valid_telemetry(t_now, vins_t=t_now + 0.20).navigation_estimate(rospy.Time(t_now), 0.5))
        self.assertIsNone(_valid_telemetry(t_now, vins_t=t_now - 0.60).navigation_estimate(rospy.Time(t_now), 0.5))
        self.assertIsNone(_valid_telemetry(t_now, vins_t=None).navigation_estimate(rospy.Time(t_now), 0.5))

    def test_look_handles_30hz_yaw_jitter_and_brief_gust_without_reset(self):
        clock = _StepClock(start=100.0, dt=1.0 / 30.0)
        tick_idx = [0]
        in_gust = [False]

        def nav_est(_now):
            idx = tick_idx[0]
            tick_idx[0] += 1
            # 30 Hz 下 ±0.25° 偏航抖动（原始帧间差分 15°/s，旧逻辑会 100% 重置超时）
            jitter_yaw = math.radians(0.25 if idx % 2 == 0 else -0.25)
            # 观察中段注入 3 帧（0.10 s <= UNSETTLE_GRACE_S）短时阵风
            in_gust[0] = 35 <= idx < 38
            vx = 0.22 if in_gust[0] else 0.02
            return Estimate((1.0, 0.0, 1.5), (vx, 0.0, 0.0), jitter_yaw, 2.0, True, 0)

        def latest_status():
            # 阵风期间给出不同的轨迹号 9，验证不会被错误录进观测结果
            tid = 9 if in_gust[0] else 1
            st = {
                "t": clock.t, "pose": "ok", "sim": False,
                "cands": [{"id": tid, "hits": 10, "score": 0.9, "n_st": 5, "age": 0.05}],
            }
            return st, 0.02

        route = {"speed_mps": 0.5, "turn_rate_deg_s": 20.0, "outbound": []}
        step = patrol_step.PatrolObserve(route, reset_count=0, heading=0.0)
        ctx = _FakeCtx((0.0, 0.0, 0.0), clock, latest_status)
        with patch.object(rospy.Time, "now", side_effect=clock.now), \
                patch.object(patrol_step, "navigation_estimate", side_effect=nav_est):
            frames, tracks = step._look(ctx, (1.0, 0.0, 1.5), 0.0, 1.0)
        self.assertGreaterEqual(frames, 25)
        self.assertEqual(tracks, [1])
        self.assertFalse(F.land_flag.is_set())

    def test_look_resets_on_sustained_disturbance_and_aborts_on_drift(self):
        clock = _StepClock(start=100.0, dt=1.0 / 30.0)
        tick_idx = [0]

        def nav_est(_now):
            idx = tick_idx[0]
            tick_idx[0] += 1
            # 12 帧（0.40 s > UNSETTLE_GRACE_S）持续扰动，必须清空扰动前的观测
            vx = 0.30 if 30 <= idx < 42 else 0.0
            return Estimate((1.0, 0.0, 1.5), (vx, 0.0, 0.0), 0.0, 1.0, True, 0)

        def latest_status():
            tid = 7 if tick_idx[0] < 30 else 2
            st = {
                "t": clock.t, "pose": "ok", "sim": False,
                "cands": [{"id": tid, "hits": 10, "score": 0.9, "n_st": 5, "age": 0.05}],
            }
            return st, 0.02

        route = {"speed_mps": 0.5, "turn_rate_deg_s": 20.0, "outbound": []}
        step = patrol_step.PatrolObserve(route, reset_count=0, heading=0.0)
        ctx = _FakeCtx((0.0, 0.0, 0.0), clock, latest_status)
        with patch.object(rospy.Time, "now", side_effect=clock.now), \
                patch.object(patrol_step, "navigation_estimate", side_effect=nav_est):
            frames, tracks = step._look(ctx, (1.0, 0.0, 1.5), 0.0, 0.5)
        self.assertGreater(frames, 0)
        self.assertEqual(tracks, [2])

        # 悬停漂移超 0.5 m 立即请求降落
        clock2 = _StepClock(start=200.0, dt=1.0 / 30.0)
        ctx2 = _FakeCtx((0.0, 0.0, 0.0), clock2, lambda: (None, float("inf")))
        drifted = Estimate((1.6, 0.0, 1.5), (0.0, 0.0, 0.0), 0.0, 1.0, True, 0)
        with patch.object(rospy.Time, "now", side_effect=clock2.now), \
                patch.object(patrol_step, "navigation_estimate", return_value=drifted):
            with self.assertRaises(StepFail) as cm:
                step._look(ctx2, (1.0, 0.0, 1.5), 0.0, 0.5)
        self.assertFalse(cm.exception.retry)
        self.assertIn("悬停漂移", str(cm.exception))
        self.assertTrue(F.land_flag.is_set())

    def test_run_aligns_altitude_to_laser_takeoff_z_and_guards_ceiling(self):
        route = {
            "speed_mps": 0.5, "turn_rate_deg_s": 30.0,
            "outbound": [
                {"id": "A", "x_m": 0.0, "y_m": 0.0, "z_m": 1.5},
                {"id": "P1", "x_m": 1.0, "y_m": 0.0, "z_m": 1.7, "scan_step_deg": 90, "dwell_s": 1.0},
            ],
        }
        # 激光起飞后局部 Z 因气压计漂移停在 1.75 m（比 INITIAL_Z + 1.5 高 0.25 m）
        clock = _StepClock(start=300.0, dt=0.05)
        pos = [0.0, 0.0, 1.75]
        ctx = _FakeCtx((0.0, 0.0, 0.0), clock, lambda: (None, float("inf")))
        orig_hold = ctx.hold

        def follow_hold(p):
            orig_hold(p)
            pos[:] = p

        ctx.hold = follow_hold
        step = patrol_step.PatrolObserve(route, reset_count=0, heading=0.0, takeoff_z=1.75)

        def nav_est(_now):
            return Estimate(tuple(pos), (0.0, 0.0, 0.0), ctx.yaw_sp, 1.0, True, 0)

        with patch.object(rospy.Time, "now", side_effect=clock.now), \
                patch.object(patrol_step, "navigation_estimate", side_effect=nav_est), \
                patch.object(patrol_step, "telem_put"):
            step.run(ctx, None)
        self.assertEqual(ctx.outcome, "patrol_complete")
        # P1 应相对 A 抬升 +0.20 m 至 1.95 m
        self.assertAlmostEqual(max(p[2] for p in ctx.holds), 1.95, places=3)

        # 若漂移导致航点达到预检高度带上界或 MAX_HEIGHT，起飞点拒绝出发且不下发设定点
        route_bounded = dict(route, height_range_m=[0.5, 2.2])
        high_step = patrol_step.PatrolObserve(route_bounded, reset_count=0, heading=0.0, takeoff_z=2.1)
        ctx_hi = _FakeCtx((0.0, 0.0, 0.0), _StepClock(start=400.0, dt=0.05), lambda: (None, float("inf")))
        with self.assertRaises(StepFail) as cm:
            high_step.run(ctx_hi, None)
        self.assertFalse(cm.exception.retry)
        self.assertIn("预检高度带", str(cm.exception))
        self.assertEqual(ctx_hi.holds, [])

        # P1 复现场景：档案起飞 1.50 m、航点 0.50 m，实际激光起飞局部 Z=1.30 m → 重锚后 0.30 m 低于下界 0.50 m
        low_route = {
            "speed_mps": 0.5, "turn_rate_deg_s": 30.0,
            "height_range_m": [0.5, 2.2],
            "outbound": [
                {"id": "A", "x_m": 0.0, "y_m": 0.0, "z_m": 1.5},
                {"id": "P1", "x_m": 1.0, "y_m": 0.0, "z_m": 0.5, "scan_step_deg": 90, "dwell_s": 1.0},
            ],
        }
        low_step = patrol_step.PatrolObserve(low_route, reset_count=0, heading=0.0, takeoff_z=1.30)
        ctx_lo = _FakeCtx((0.0, 0.0, 0.0), _StepClock(start=450.0, dt=0.05), lambda: (None, float("inf")))
        with self.assertRaises(StepFail) as cm:
            low_step.run(ctx_lo, None)
        self.assertFalse(cm.exception.retry)
        self.assertIn("P1", str(cm.exception))
        self.assertIn("预检高度带", str(cm.exception))
        self.assertEqual(ctx_lo.holds, [])

    def test_look_excludes_delayed_gust_frame_and_resets_when_recovery_exceeds_grace(self):
        # P2-a：阵风期间拍到的识别帧延迟到恢复稳定后送达，按拍摄时间排除，不得录入轨迹 9
        clock = _StepClock(start=500.0, dt=1.0 / 30.0)
        tick_idx = [0]
        gust_capture_t = [None]

        def nav_est(_now):
            idx = tick_idx[0]
            tick_idx[0] += 1
            in_gust = 35 <= idx < 38
            if idx == 36:
                gust_capture_t[0] = clock.t
            vx = 0.25 if in_gust else 0.0
            return Estimate((1.0, 0.0, 1.5), (vx, 0.0, 0.0), 0.0, 1.0, True, 0)

        def latest_status():
            idx = tick_idx[0]
            if idx == 41 and gust_capture_t[0] is not None:
                # 阵风期拍摄的帧延迟 ~0.16s 到恢复稳态后才送达
                st = {
                    "t": gust_capture_t[0], "pose": "ok", "sim": False,
                    "cands": [{"id": 9, "hits": 10, "score": 0.9, "n_st": 5, "age": 0.05}],
                }
                return st, 0.02
            if idx == 42 and gust_capture_t[0] is not None:
                # 恢复稳定后拍摄的新帧，携带在阵风期最后更新的缓存轨迹 10（age 指向阵风期）
                cached_age = round(clock.t - gust_capture_t[0], 4)
                st = {
                    "t": clock.t, "pose": "ok", "sim": False,
                    "cands": [
                        {"id": 1, "hits": 10, "score": 0.9, "n_st": 5, "age": 0.0},
                        {"id": 10, "hits": 10, "score": 0.9, "n_st": 5, "age": cached_age},
                    ],
                }
                return st, 0.02
            st = {
                "t": clock.t, "pose": "ok", "sim": False,
                "cands": [{"id": 1, "hits": 10, "score": 0.9, "n_st": 5, "age": 0.05}],
            }
            return st, 0.02

        route = {"speed_mps": 0.5, "turn_rate_deg_s": 20.0, "outbound": []}
        step = patrol_step.PatrolObserve(route, reset_count=0, heading=0.0)
        ctx = _FakeCtx((0.0, 0.0, 0.0), clock, latest_status)
        with patch.object(rospy.Time, "now", side_effect=clock.now), \
                patch.object(patrol_step, "navigation_estimate", side_effect=nav_est):
            frames, tracks = step._look(ctx, (1.0, 0.0, 1.5), 0.0, 1.0)
        self.assertGreaterEqual(frames, 20)
        self.assertEqual(tracks, [1])

        # P2-b：0.219 s 扰动（7 帧 * 0.03125s = 0.21875s）在恢复首帧才跨过 0.20s，必须清空旧观测
        clock2 = _StepClock(start=600.0, dt=0.03125)
        idx2 = [0]

        def nav_est2(_now):
            i = idx2[0]
            idx2[0] += 1
            # 25~31 共 7 帧不稳，第 32 帧恢复时 now - unsteady_since == 7 * 0.03125 == 0.21875s > 0.20s
            vx = 0.25 if 25 <= i < 32 else 0.0
            return Estimate((1.0, 0.0, 1.5), (vx, 0.0, 0.0), 0.0, 1.0, True, 0)

        def latest_status2():
            tid = 7 if idx2[0] <= 25 else 2
            st = {
                "t": clock2.t, "pose": "ok", "sim": False,
                "cands": [{"id": tid, "hits": 10, "score": 0.9, "n_st": 5, "age": 0.05}],
            }
            return st, 0.02

        ctx2 = _FakeCtx((0.0, 0.0, 0.0), clock2, latest_status2)
        with patch.object(rospy.Time, "now", side_effect=clock2.now), \
                patch.object(patrol_step, "navigation_estimate", side_effect=nav_est2):
            frames2, tracks2 = step._look(ctx2, (1.0, 0.0, 1.5), 0.0, 0.5)
        self.assertGreater(frames2, 0)
        self.assertEqual(tracks2, [2])

    def test_look_rejects_4hz_yaw_oscillation(self):
        # P2-c：±4°、4 Hz 往复摆动（周期 0.25 s，首尾角差抵消）不得判为静止
        clock = _StepClock(start=700.0, dt=1.0 / 30.0)
        route = {"speed_mps": 0.5, "turn_rate_deg_s": 20.0, "outbound": []}
        step = patrol_step.PatrolObserve(route, reset_count=0, heading=0.0)

        def nav_est(_now):
            t_rel = clock.t - 700.0
            osc_yaw = math.radians(4.0 * math.sin(2.0 * math.pi * 4.0 * t_rel))
            return Estimate((1.0, 0.0, 1.5), (0.0, 0.0, 0.0), osc_yaw, 1.0, True, 0)

        ctx = _FakeCtx((0.0, 0.0, 0.0), clock, lambda: (
            {"t": clock.t, "pose": "ok", "sim": False,
             "cands": [{"id": 1, "hits": 10, "score": 0.9, "n_st": 5, "age": 0.05}]}, 0.02
        ))
        with patch.object(rospy.Time, "now", side_effect=clock.now), \
                patch.object(patrol_step, "navigation_estimate", side_effect=nav_est):
            with self.assertRaises(StepFail) as cm:
                step._look(ctx, (1.0, 0.0, 1.5), 0.0, 1.0)
        self.assertFalse(cm.exception.retry)
        self.assertIn("超时", str(cm.exception))
        self.assertTrue(F.land_flag.is_set())

    def test_platform_modules_do_not_import_patrol_step(self):
        for rel in ("vb09/flight/preflight.py", "vb09/flight/runner.py", "vb09/flight/safety.py"):
            tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    self.assertFalse(
                        node.module.startswith("vb09.flight.steps"),
                        f"{rel} 不应反向依赖步骤插件 {node.module}",
                    )


if __name__ == "__main__":
    unittest.main()
