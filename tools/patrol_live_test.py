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
        self.selected = []

    def latest(self):
        return self._frames_fn()

    def send_select(self, cmd, why=""):
        self.selected.append((dict(cmd), why))
        return len(self.selected)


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

    def test_move_keys_back_except_review_and_committed_flight(self):
        from vb09.flight.mission import GateBack, MissionCtx

        master, slave = os.openpty()
        self.addCleanup(os.close, master)
        with os.fdopen(slave) as tty, patch.object(sys, "stdin", tty), KeyReader() as keys:
            ctx = SimpleNamespace(keys=keys, seg="patrol_scan", back_ok=True)
            for char in "wasdrfqe m":
                os.write(master, char.encode())
                with self.subTest(key=char), self.assertRaises(GateBack):
                    MissionCtx._poll_operator(ctx, dash=False)
            ctx.seg = "patrol_review"
            keys.begin_review()
            os.write(master, b"wasdrfqe ")
            MissionCtx._poll_operator(ctx, dash=False)
            self.assertIsNone(ctx.move)
            os.write(master, b"m")
            with self.assertRaises(GateBack):
                MissionCtx._poll_operator(ctx, dash=False)
            keys.end_review()
            ctx.seg = "dash"
            os.write(master, b"mw")
            MissionCtx._poll_operator(ctx, dash=True)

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
            os.write(writer_fd, b"yes 7\n")
            self.assertEqual(keys.poll()[:2], (None, {"review_yes:7"}))
            os.write(writer_fd, b"yess\x7f\nno\nxlm")
            self.assertEqual(keys.poll()[:2], (None, {"review_yes", "review_no", "review_conflict", "x", "l", "m"}))
            keys.end_review()
            os.write(writer_fd, b"st")
            self.assertEqual(keys.poll()[:2], ("s", {"t"}))
            os.write(writer_fd, b"VvPpIBOU")
            self.assertEqual(keys.poll()[:2], (None, {"v"}))
            keys.begin_review()
            os.write(writer_fd, b"v\n")
            self.assertEqual(keys.poll()[:2], (None, {"review_invalid:v"}))
        finally:
            os.close(writer_fd)
            os.close(reader_fd)

    def test_review_shortcuts_are_line_based_and_scoped_to_review(self):
        reader_fd, writer_fd = os.pipe()
        try:
            with patch("sys.stdin", SimpleNamespace(fileno=lambda: reader_fd)):
                keys = KeyReader()

            def reply(data):
                os.write(writer_fd, data)
                move, flags, _, _ = keys.poll()
                self.assertIsNone(move)
                self.assertFalse(flags & {"y", "n"})
                return patrol_step.PatrolObserve._parse_review(flags)[:2]

            os.write(writer_fd, b"y\nn\n")
            keys.begin_review()
            self.assertEqual(reply(b"Y"), (None, None))
            self.assertEqual(reply(b"\r\n"), ("yes", None))
            self.assertEqual(reply(b"n"), (None, None))
            self.assertEqual(reply(b"\n"), ("no", None))
            self.assertEqual(reply(b"y 7\n"), ("yes", 7))
            self.assertEqual(reply(b"N\n"), ("no", None))
            self.assertEqual(reply(b"no\n"), ("no", None))
            for bad in (b"yy\n", b"yn\n", b"y7\n", b"n 7\n", b"y -1\n"):
                self.assertEqual(reply(bad), ("invalid", None))
            self.assertEqual(reply(b"y" + b" " * 15 + b"n\n"), ("invalid", None))
            for batch in (b"y\nn\n", b"y\nyes\n", b"n\nno\n", b"y 7\ny 8\n", b"yn\ny\n"):
                self.assertEqual(reply(batch), ("conflict", None))
            self.assertEqual(reply(b"y"), (None, None))
            keys.begin_review()
            self.assertEqual(reply(b"\n"), (None, None))
            keys.end_review()
            os.write(writer_fd, b"YN")
            self.assertEqual(keys.poll()[:2], (None, {"y", "n"}))
        finally:
            os.close(writer_fd)
            os.close(reader_fd)

    def test_patrol_exits_scan_early_and_hands_off_or_continues(self):
        goal = (1.0, 0.0, 1.5)
        route = {"speed_mps": 0.5, "turn_rate_deg_s": 30.0,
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
                    if ctx.segs[-1][0] == "patrol_review":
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
                    handoff = step.run(ctx, None)
                self.assertLess(review_start[0] - clock_marks[0], 0.2)
                ctx.keys.begin_review.assert_called_once()
                ctx.keys.end_review.assert_called_once()
                self.assertTrue(reviewed_holds)
                self.assertEqual(set(reviewed_holds), {goal})
                if response == "yes":
                    self.assertEqual(handoff["goal"], goal)
                    self.assertEqual(handoff["waypoint_id"], "P1")
                    self.assertEqual(handoff["sector_index"], 1)
                    self.assertEqual(handoff["trk_id"], 7)
                    self.assertEqual(handoff["z_ground"], 0.0)
                    self.assertEqual(handoff["summary"]["end_reason"], "handoff")
                    self.assertEqual(ctx.gate_in.selected, [({"mode": "track", "trk_id": 7}, "巡逻终端确认")])
                    self.assertEqual(ctx.holds[-1], goal)
                    states = [call.args[1] for call in telemetry.call_args_list]
                    self.assertTrue(any(s.get("state") == "patrol_handoff" and s.get("track_id") == 7 for s in states))
                else:
                    self.assertIsNone(handoff)
                    self.assertEqual(ctx.gate_in.selected, [])
                    self.assertAlmostEqual(max(p[0] for p in ctx.holds), 2.0)
                    # 当前版本正常结束统一在终点 P2 原地降落，不再回飞 A 点
                    self.assertEqual(ctx.holds[-1], (2.0, 0.0, 1.5))
                    states = [call.args[1] for call in telemetry.call_args_list]
                    complete = [s for s in states if s.get("state") == "complete"]
                    self.assertTrue(complete)
                    self.assertEqual(complete[-1]["waypoint_id"], "P2")
                    self.assertEqual(complete[-1]["landing_policy"], "land_in_place")
                    self.assertEqual(complete[-1]["summary"]["planned_sectors"], 8)
                    self.assertEqual(complete[-1]["summary"]["completed_sectors"], 8)
                if response == "timeout":
                    states = [call.args[1] for call in telemetry.call_args_list]
                    self.assertIn(0, [v.get("remaining_s") for v in states])
                self.assertFalse(F.land_flag.is_set())

    def test_no_rejection_finishes_remaining_sector_dwell_and_catches_second_track(self):
        goal = (1.0, 0.0, 1.5)
        route = {"speed_mps": 0.5, "turn_rate_deg_s": 30.0,
                 "outbound": [
                     {"id": "A", "x_m": 0., "y_m": 0., "z_m": 1.5},
                     {"id": "P1", "x_m": 1., "y_m": 0., "z_m": 1.5, "scan_step_deg": 90, "dwell_s": 2.0},
                 ]}
        clock = _StepClock(dt=0.05)
        position = [0., 0., 1.5]
        reviews = []
        ctx = _FakeCtx((0., 0., 0.), clock, lambda: (None, float("inf")))
        ctx.keys = Mock()
        ctx.flags = set()

        def hold(point):
            position[:] = point
            ctx.holds.append(tuple(point))

        def tick():
            dt = clock.step()
            ctx.flags = set()
            if ctx.segs and ctx.segs[-1][0] == "patrol_review":
                if not reviews or reviews[-1][1] is not None:
                    reviews.append([clock.t, None])
                if clock.t - reviews[-1][0] > 0.15:
                    # 第一次拒绝假红点 7，第二次在同一档剩余停留时间里确认真红点 8
                    decision = "review_no" if len(reviews) == 1 else "review_yes"
                    reviews[-1][1] = decision
                    ctx.flags = {decision}
            return dt

        def latest():
            if tuple(position) != goal or ctx.segs[-1][0] not in ("patrol_scan", "patrol_review"):
                return None, float("inf")
            # 确认仍在第 1 档朝向 (yaw=0)
            if abs(ctx.yaw_sp) > 1e-3:
                return None, float("inf")
            tid = 7 if len(reviews) == 0 or (len(reviews) == 1 and reviews[0][1] is None) else 8
            return {"t": clock.t, "pose": "ok", "cands": [
                {"id": tid, "hits": 4, "score": 0.85, "n_st": 3, "age": 0.0},
            ]}, 0.0

        ctx.hold, ctx.tick = hold, tick
        ctx.gate_in = _FakeGateIn(latest)
        step = patrol_step.PatrolObserve(route, reset_count=0, heading=0.0)
        with patch.object(rospy.Time, "now", side_effect=clock.now), \
                patch.object(patrol_step, "navigation_estimate",
                             side_effect=lambda _: Estimate(tuple(position), (0., 0., 0.), ctx.yaw_sp, 0., True, 0)), \
                patch.object(patrol_step, "time", SimpleNamespace(monotonic=lambda: clock.t)), \
                patch.object(patrol_step, "telem_put"):
            handoff = step.run(ctx, None)
        self.assertEqual(len(reviews), 2)
        self.assertEqual(handoff["sector_index"], 1)
        self.assertEqual(handoff["trk_id"], 8)
        self.assertEqual(ctx.gate_in.selected, [({"mode": "track", "trk_id": 8}, "巡逻终端确认")])

    def test_review_picks_highest_score_by_default_and_honors_explicit_id(self):
        goal = (1.0, 0.0, 1.5)
        route = {"speed_mps": 0.5, "turn_rate_deg_s": 30.0, "outbound": []}
        for flag_seq, expected in (
            ([{"review_yes"}], 9),
            ([{"review_yes:99"}, {"review_yes:3"}], 3),
        ):
            with self.subTest(expected=expected):
                clock = _StepClock(dt=0.05)
                ctx = _FakeCtx((0., 0., 0.), clock, lambda: (
                    {"t": clock.t, "pose": "ok", "cands": [
                        {"id": 3, "hits": 5, "score": 0.70, "n_st": 3, "age": 0.0},
                        {"id": 9, "hits": 5, "score": 0.95, "n_st": 3, "age": 0.0},
                    ]}, 0.0
                ))
                ctx.keys = Mock()
                seq = list(flag_seq)

                def tick():
                    dt = clock.step()
                    ctx.flags = seq.pop(0) if seq else set()
                    return dt

                ctx.tick = tick
                step = patrol_step.PatrolObserve(route, reset_count=0, heading=0.0)
                with patch.object(rospy.Time, "now", side_effect=clock.now), \
                        patch.object(patrol_step, "navigation_estimate",
                                     return_value=Estimate(goal, (0., 0., 0.), 0., 0., True, 0)), \
                        patch.object(patrol_step, "time", SimpleNamespace(monotonic=lambda: clock.t)), \
                        patch.object(patrol_step, "telem_put"):
                    chosen = step._review(ctx, goal, "P1", 1, {3, 9}, scores={3: 0.70, 9: 0.95})
                self.assertEqual(chosen, expected)
                self.assertEqual(ctx.gate_in.selected, [({"mode": "track", "trk_id": expected}, "巡逻终端确认")])

    def test_run_mission_hands_off_to_mode_steps_reanchors_hover_and_retries_in_mode(self):
        from vb09.flight import mission
        from vb09.flight.steps.base import Step

        goal = (12.0, -3.0, 1.8)
        patrol_runs = []
        mode_runs = []

        class _FakePatrolStep(Step):
            name = "patrol"

            def run(self, ctx, lock):
                patrol_runs.append(ctx.p_hover)
                return {"goal": goal, "waypoint_id": "P1", "sector_index": 2, "trk_id": 5, "z_ground": 0.3}

        class _FakeDockStep(Step):
            name = "hold"
            vel_lim = "pre"

            def run(self, ctx, lock):
                mode_runs.append((ctx.p_hover, ctx.z_hold, ctx.rear_origin, ctx.origin, ctx.patrol))
                if len(mode_runs) == 1:
                    ctx.again("停靠做完了")
                return lock

        clock = _StepClock(start=500.0, dt=0.05)
        pose = PoseStamped()
        pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = goal
        pose.pose.orientation.w = 1.0
        tele = Telemetry()
        tele.set_pose(pose)
        tele.set_velocity(TwistStamped())
        manual_calls = []

        def fake_manual(self, why=""):
            manual_calls.append((self.patrol, why))

        fake_setpoint = Mock()
        fake_gate_in = Mock(tracked=True)
        fake_gate_in.latest_valid.return_value = None
        fake_gate_in.counters.return_value = (0, 0, {})
        fake_gate_in.latest.return_value = (None, float("inf"))
        site_report = {"patrol_live": True}

        with patch.multiple(F, tele=tele, setpoint=fake_setpoint, gate_in=fake_gate_in,
                            site_report=site_report, INITIAL_X=0.0, INITIAL_Y=0.0, INITIAL_Z=0.0,
                            INITIAL_YAW=0.0, takeover=[None], height=None, writer_gate=None,
                            dash_tilt_on=[False], sub_mode_ref=["gate"],
                            abort_flag=Mock(is_set=lambda: False),
                            land_flag=Mock(is_set=lambda: False)), \
                patch.object(C, "GATE_HOLD_S", 0.0), \
                patch.object(C, "GATE_ABORT_TO_MANUAL", True), \
                patch.object(mission, "set_phase"), \
                patch.object(mission, "stop_requested", return_value=True), \
                patch.object(mission.MissionCtx, "manual", fake_manual), \
                patch.object(mission.sys.stdin, "isatty", return_value=True), \
                patch.object(mission, "KeyReader", return_value=Mock(__enter__=lambda s: s, __exit__=lambda *a: False)), \
                patch.object(rospy.Time, "now", side_effect=clock.now):
            mission.run_mission(1.5, [_FakeDockStep()],
                                patrol={"speed_mps": 1.0}, patrol_step=_FakePatrolStep())

        # 巡逻只跑一次；停靠做完回手动后再次 T 直接重跑模式步骤，不再重启巡逻
        self.assertEqual(len(patrol_runs), 1)
        self.assertEqual(len(mode_runs), 2)
        self.assertEqual(manual_calls, [(True, ""), (False, "停靠做完了")])
        self.assertTrue(site_report["patrol_handed_off"])
        # 移交后第一步必须重锚到 goal，不能跳回起飞点 A；rear_origin=goal，origin[2]=z_ground
        p_hover, z_hold, rear_origin, origin, in_patrol = mode_runs[0]
        self.assertEqual(p_hover, goal)
        self.assertEqual(z_hold, goal[2])
        self.assertEqual(rear_origin, goal)
        self.assertEqual(origin, (0.0, 0.0, 0.3))
        self.assertFalse(in_patrol)

    def test_plan_dash_rear_origin_allows_360_patrol_reverse_direction(self):
        import gate_plan as gp
        C.derive()
        params = gp.params_from_globals(vars(C)).copy(
            GATE_XY_MAX=30.0, D_BACK=5.0, D_REAR=3.0, D_SIDE=4.0, DASH_V=2.0,
        )
        takeoff_origin = (0.0, 0.0, 0.0)
        patrol_wp = (20.0, 0.0, 1.5)
        # 红点在 (15, 0, 1.5)，法向 +X → 进入方向 -X（朝向起飞点 A）
        aim = (15.0, 0.0, 1.5)
        normal = (1.0, 0.0, 0.0)
        without_rear = gp.plan_dash(aim, aim, normal, patrol_wp, takeoff_origin, params)
        self.assertFalse(without_rear.ok)
        self.assertIn("D_REAR", " ".join(without_rear.errors))
        with_rear = gp.plan_dash(aim, aim, normal, patrol_wp, takeoff_origin, params, rear_origin=patrol_wp)
        self.assertTrue(with_rear.ok, with_rear.errors)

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
            vx = (patrol_step.STILL_SPEED + 0.10) if in_gust[0] else 0.02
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
            # 15 帧（0.50 s > UNSETTLE_GRACE_S）持续扰动，必须清空扰动前的观测
            vx = (patrol_step.STILL_SPEED + 0.10) if 20 <= idx < 35 else 0.0
            return Estimate((1.0, 0.0, 1.5), (vx, 0.0, 0.0), 0.0, 1.0, True, 0)

        def latest_status():
            tid = 7 if tick_idx[0] < 20 else 2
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

        # 悬停漂移超 PATROL_DRIFT_MAX_M 立即请求降落
        clock2 = _StepClock(start=200.0, dt=1.0 / 30.0)
        ctx2 = _FakeCtx((0.0, 0.0, 0.0), clock2, lambda: (None, float("inf")))
        drifted = Estimate((1.0 + patrol_step.PATROL_DRIFT_MAX_M + 0.1, 0.0, 1.5),
                           (0.0, 0.0, 0.0), 0.0, 1.0, True, 0)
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
            vx = (patrol_step.STILL_SPEED + 0.10) if in_gust else 0.0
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

        # P2-b：0.375 s 扰动（12 帧 * 0.03125s = 0.375s）在恢复首帧跨过 UNSETTLE_GRACE_S，必须清空旧观测
        clock2 = _StepClock(start=600.0, dt=0.03125)
        idx2 = [0]

        def nav_est2(_now):
            i = idx2[0]
            idx2[0] += 1
            # 18~29 共 12 帧不稳，第 30 帧恢复时 now - unsteady_since == 12 * 0.03125 == 0.375s > 0.35s
            vx = (patrol_step.STILL_SPEED + 0.10) if 18 <= i < 30 else 0.0
            return Estimate((1.0, 0.0, 1.5), (vx, 0.0, 0.0), 0.0, 1.0, True, 0)

        def latest_status2():
            tid = 7 if idx2[0] <= 18 else 2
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

    def test_review_rejects_conflict_and_escape_and_invalid_and_drains_stale(self):
        reader_fd, writer_fd = os.pipe()
        try:
            with patch("sys.stdin", SimpleNamespace(fileno=lambda: reader_fd)):
                keys = KeyReader()
            # 进入确认前已有残留输入，必须被清空，不能自动授权
            os.write(writer_fd, b"yes\n")
            keys.begin_review()
            self.assertEqual(keys.poll()[:2], (None, set()))
            # 短暂失联恢复后重新提示，不能使用期间积压的 yes 或吃掉安全键。
            os.write(writer_fd, b"yes\nxlmye")
            keys.begin_review()
            os.write(writer_fd, b"s\n")
            self.assertEqual(keys.poll()[:2], (None, {"x", "l", "m", "review_invalid:s"}))
            # ANSI 方向键转义序列不应污染后续 yes 输入
            os.write(writer_fd, b"\x1b[Ayes\n")
            self.assertEqual(keys.poll()[:2], (None, {"review_yes"}))
            # 无效输入应给出 review_invalid 标记而不是静默吞掉
            os.write(writer_fd, b"ok\n")
            self.assertEqual(keys.poll()[:2], (None, {"review_invalid:ok"}))
            keys.end_review()
            # 非确认模式下 n / c 控制键可识别
            os.write(writer_fd, b"nc")
            self.assertEqual(keys.poll()[:2], (None, {"n", "c"}))
        finally:
            os.close(writer_fd)
            os.close(reader_fd)

        # 冲突输入（yes + no 或多个 yes:<id>）绝不自动解释为同意
        self.assertEqual(patrol_step.PatrolObserve._parse_review({"review_yes", "review_no"})[0], "conflict")
        self.assertEqual(patrol_step.PatrolObserve._parse_review({"review_yes:3", "review_yes:9"})[0], "conflict")
        self.assertEqual(patrol_step.PatrolObserve._parse_review({"review_invalid:yy"})[0], "invalid")

    def test_review_does_not_silently_swap_default_track_when_candidates_change(self):
        goal = (1.0, 0.0, 1.5)
        route = {"speed_mps": 0.5, "turn_rate_deg_s": 30.0, "outbound": []}
        clock = _StepClock(dt=0.05)
        # 提示时默认选 9（分数最高），但用户按 yes 时 9 已消失、只剩 3：
        # 第一次 yes 不得静默改选 3，应刷新提示并等待再次确认；第二次 yes 才绑定 3。
        flag_seq = [
            {"review_yes", "review_no"},   # 冲突输入 → 忽略
            {"review_yes"},                 # 默认 9 已消失 → 不静默选 3，刷新默认=3
            {"review_yes"},                 # 再次确认新默认 3 → 成功绑定 3
        ]
        ctx = _FakeCtx((0., 0., 0.), clock, lambda: (
            {"t": clock.t, "pose": "ok", "cands": [
                {"id": 3, "hits": 5, "score": 0.70, "n_st": 3, "age": 0.0},
            ]}, 0.0
        ))
        ctx.keys = Mock()

        def tick():
            dt = clock.step()
            ctx.flags = flag_seq.pop(0) if flag_seq else set()
            return dt

        ctx.tick = tick
        step = patrol_step.PatrolObserve(route, reset_count=0, heading=0.0)
        with patch.object(rospy.Time, "now", side_effect=clock.now), \
                patch.object(patrol_step, "navigation_estimate",
                             return_value=Estimate(goal, (0., 0., 0.), 0., 0., True, 0)), \
                patch.object(patrol_step, "time", SimpleNamespace(monotonic=lambda: clock.t)), \
                patch.object(patrol_step, "telem_put"):
            chosen = step._review(ctx, goal, "P1", 1, {3, 9}, scores={3: 0.70, 9: 0.95})
        self.assertEqual(chosen, 3)
        self.assertEqual(flag_seq, [])
        self.assertEqual(ctx.gate_in.selected, [({"mode": "track", "trk_id": 3}, "巡逻终端确认")])

    def test_reanchor_rotates_waypoints_and_look_preserving_laser_height_and_resume(self):
        from vb09.flight.steps.base import StepBack
        route = dict(speed_mps=1., turn_rate_deg_s=30., height_range_m=[.5, 3.5], outbound=[
            dict(id="A", x_m=0., y_m=0., z_m=1.5),
            dict(id="P1", x_m=3., y_m=0., z_m=1.5, look_yaw_deg=45, scan_step_deg=90),
            dict(id="P2", x_m=3., y_m=3., z_m=1.7, scan_step_deg=90)])
        step = patrol_step.PatrolObserve(route, 4, heading=-.3, takeoff_z=11.75)
        ctx = _FakeCtx((10., 20., 10.), _StepClock(), None)
        est = Estimate((12., 21., 12.4), (0., 0., 0.), math.pi / 2, 0., True, 4)
        with patch.object(patrol_step, "navigation_estimate", return_value=est), \
                patch.object(step, "_leg") as leg, patch.object(step, "_scan") as scan, \
                patch.object(patrol_step, "telem_put"):
            step.reanchor(ctx.origin)
            self.assertFalse(leg.called)
            scan.side_effect = [StepBack("M"), None, None]
            with self.assertRaises(StepBack):
                step.run(ctx, None)
            # 手动移开并转头，恢复仍前往重设后的 P1，观察朝向也不随手动转动。
            moved = Estimate((11., 21., 12.), (0., 0., 0.), 0., 0., True, 4)
            with patch.object(patrol_step, "navigation_estimate", return_value=moved):
                step.run(ctx, None, resume=True)
            self.assertEqual(leg.call_args_list[0].args[1:3], (est.position, (12., 24., 11.75)))
            self.assertEqual(leg.call_args_list[1].args[1:3], (moved.position, (12., 24., 11.75)))
            self.assertEqual(leg.call_args_list[2].args[2], (9., 24., 11.95))
            self.assertAlmostEqual(scan.call_args_list[1].args[3], math.radians(135))
            self.assertAlmostEqual(abs(scan.call_args_list[2].args[3]), math.pi)
        self.assertEqual(ctx.origin, (10., 20., 10.))
        self.assertEqual(ctx.outcome, "patrol_complete")

    def test_reanchor_rejects_entire_invalid_route_motion_progress_and_navigation_reset(self):
        route = dict(speed_mps=1., turn_rate_deg_s=30., xy_limit_m=8., height_range_m=[.5, 3.5],
                     outbound=[dict(id=k, x_m=x, y_m=y, z_m=1.5) for k, x, y in
                               (("A", 0, 0), ("P1", 3, 0), ("P2", 3, 3))])
        step = patrol_step.PatrolObserve(route, 0, 0.)
        origin = (0., 0., 0.)
        def reanchor(x=4., z=1.5, speed=0., reset=0):
            est = Estimate((x, 0., z), (speed, 0., 0.), 0., 0., True, reset)
            with patch.object(patrol_step, "navigation_estimate", return_value=est):
                return step.reanchor(origin)
        with patch.object(C, "GATE_XY_MAX", 8.):
            good = reanchor()
            for kwargs, msg in [({"x": 5.}, "P2"), ({"z": 3.6}, "高度带"), ({"speed": .4}, "悬停")]:
                with self.assertRaisesRegex(ValueError, msg):
                    reanchor(**kwargs)
                self.assertEqual(step.anchor, good)
            step._progress = {"wp_idx": 2, "sector_idx": 2}
            with self.assertRaisesRegex(ValueError, "先按 C"):
                reanchor()
            self.assertEqual(step.paused_waypoint(), "P2")
            step.reset_progress()
            with patch.object(patrol_step, "request_land") as land, self.assertRaises(StepFail):
                reanchor(reset=1)
            land.assert_called_once()
            self.assertEqual(step.anchor, good)

    def test_manual_v_requires_separate_t_and_clears_handoff_only_on_success(self):
        from vb09.flight import mission
        clock = _StepClock(dt=.05)
        tele = _valid_telemetry(clock.t, clock.t)
        step = patrol_step.PatrolObserve(dict(speed_mps=1., turn_rate_deg_s=30.,
            outbound=[dict(id="A", x_m=0., y_m=0., z_m=1.5),
                      dict(id="P1", x_m=1., y_m=0., z_m=1.5)]), 0, 0.)
        gate = Mock(tracked=True)
        gate.latest_valid.return_value = gate.take_web_select.return_value = None
        gate.rej_since.return_value = (None, "")
        with patch.multiple(C, create=True, GATE_PRE_VEL_LIM=1.2, TELEOP_XY_MAX=8., TELEOP_DZ_MAX=3.5), \
                patch.multiple(F, tele=tele, setpoint=Mock(), gate_in=gate, height=None,
                            site_report={"patrol_handed_off": True}, sub_mode_ref=["gate"],
                            INITIAL_X=0., INITIAL_Y=0., INITIAL_Z=0., INITIAL_YAW=.7), \
                patch.object(rospy.Time, "now", side_effect=clock.now), \
                patch.object(mission, "telem_put") as publish, patch.object(mission, "set_phase"):
            run = mission.MissionCtx(1.5)
            run.keys = Mock()
            run._patrol_step = step
            run.origin = (0., 0., .2)
            run.rear_origin = (3., 1., 1.5)
            batches = iter([{"v", "t"}, {"v", "n"}, {"v"}, {"t"}])
            def tick():
                flags = next(batches)
                if flags == {"t"}:
                    self.assertTrue(run.patrol)
                    self.assertFalse(F.site_report["patrol_handed_off"])
                    self.assertIsNone(run.rear_origin)
                    self.assertEqual(run.origin, (0., 0., 0.))
                else:
                    self.assertIsNone(step.anchor)
                    self.assertTrue(F.site_report["patrol_handed_off"])
                run.flags, run.nkeys = flags, len(flags)
                return clock.step()
            run.tick = tick
            self.assertEqual(run.manual(), "start")
            self.assertEqual(step.anchor, ((0., 0., 1.5), 0.))
            self.assertEqual(F.INITIAL_YAW, .7)
            self.assertEqual(gate.send_select.call_args.args[0], {"mode": "none"})
            self.assertTrue(any(c.args[1].get("patrol_anchor") for c in publish.call_args_list))

    def test_patrol_pause_and_resume_continues_without_returning_to_origin(self):
        from vb09.flight.steps.base import StepBack

        route = {
            "speed_mps": 0.5, "turn_rate_deg_s": 30.0,
            "outbound": [
                {"id": "A", "x_m": 0., "y_m": 0., "z_m": 1.5},
                {"id": "P1", "x_m": 1., "y_m": 0., "z_m": 1.5, "scan_step_deg": 90, "dwell_s": 0.5},
                {"id": "P2", "x_m": 2., "y_m": 0., "z_m": 1.5, "scan_step_deg": 90, "dwell_s": 0.5},
            ],
        }
        clock = _StepClock(dt=0.05)
        position = [0., 0., 1.5]
        ctx = _FakeCtx((0., 0., 0.), clock, lambda: (None, float("inf")))
        paused_once = [False]

        def hold(point):
            position[:] = point
            ctx.holds.append(tuple(point))

        def tick():
            dt = clock.step()
            # 刚到达 P1 后按 M 暂停
            if not paused_once[0] and position[0] >= 0.99:
                paused_once[0] = True
                raise StepBack("操作员按了 M")
            return dt

        ctx.hold, ctx.tick = hold, tick
        step = patrol_step.PatrolObserve(route, reset_count=0, heading=0.0)
        with patch.object(rospy.Time, "now", side_effect=clock.now), \
                patch.object(patrol_step, "navigation_estimate",
                             side_effect=lambda _: Estimate(tuple(position), (0., 0., 0.), ctx.yaw_sp, 0., True, 0)), \
                patch.object(patrol_step, "telem_put"):
            with self.assertRaises(StepBack):
                step.run(ctx, None)
            self.assertTrue(step.has_progress())
            self.assertEqual(step.paused_waypoint(), "P1")
            # 保持在 P1 附近（不回 A），直接恢复巡逻并走完 P2 原地降落
            handoff = step.run(ctx, None, resume=True)
        self.assertIsNone(handoff)
        self.assertFalse(step.has_progress())
        self.assertEqual(ctx.outcome, "patrol_complete")
        self.assertEqual(ctx.holds[-1], (2.0, 0.0, 1.5))

    def test_run_mission_manual_switch_mode_and_restart_clears_stale_auth(self):
        from vb09.flight import mission
        from vb09.flight.height_control import RestartMission
        from vb09.flight.steps.base import Step

        goal = (4.0, 1.0, 1.5)
        mode_runs = []

        class _FakePatrol(Step):
            name = "patrol"

            def __init__(self):
                self.reset_called = False
                self._paused = False

            def has_progress(self):
                return self._paused

            def paused_waypoint(self):
                return "P1" if self._paused else None

            def reset_progress(self):
                self.reset_called = True
                self._paused = False

            def run(self, ctx, lock, *, resume=False):
                self._paused = True
                raise RestartMission()

        class _FakeModeStep(Step):
            name = "hold"
            vel_lim = "pre"

            def run(self, ctx, lock):
                mode_runs.append((ctx.p_hover, ctx.rear_origin, ctx.patrol))
                return lock

        clock = _StepClock(start=800.0, dt=0.05)
        pose = PoseStamped()
        pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = goal
        pose.pose.orientation.w = 1.0
        tele = Telemetry()
        tele.set_pose(pose)
        tele.set_velocity(TwistStamped())

        actions = ["start", "switch_mode"]
        fake_gate_in = Mock(tracked=True)
        fake_gate_in.latest_valid.return_value = None
        fake_gate_in.counters.return_value = (0, 0, {})
        fake_gate_in.latest.return_value = (None, float("inf"))
        fake_gate_in.take_web_select.return_value = {"mode": "track", "trk_id": 99}
        site_report = {"patrol_live": True}
        patrol_obj = _FakePatrol()

        with patch.multiple(F, tele=tele, setpoint=Mock(), gate_in=fake_gate_in,
                            site_report=site_report, INITIAL_X=0.0, INITIAL_Y=0.0, INITIAL_Z=0.0,
                            INITIAL_YAW=0.0, takeover=[None], height=None, writer_gate=None,
                            dash_tilt_on=[False], sub_mode_ref=["gate"],
                            abort_flag=Mock(is_set=lambda: False),
                            land_flag=Mock(is_set=lambda: False)), \
                patch.object(C, "GATE_HOLD_S", 0.0), \
                patch.object(mission, "set_phase"), \
                patch.object(mission, "stop_requested", return_value=True), \
                patch.object(mission.MissionCtx, "manual", lambda self, why="": actions.pop(0)), \
                patch.object(mission.sys.stdin, "isatty", return_value=True), \
                patch.object(mission, "KeyReader", return_value=Mock(__enter__=lambda s: s, __exit__=lambda *a: False)), \
                patch.object(rospy.Time, "now", side_effect=clock.now):
            mission.run_mission(1.5, [_FakeModeStep()], patrol={"speed_mps": 1.0}, patrol_step=patrol_obj)

        # RestartMission 后清空了待执行的网页旧选点，且 switch_mode 结束巡逻并清旧选点进入后续模式
        self.assertTrue(patrol_obj.reset_called)
        self.assertTrue(site_report["patrol_handed_off"])
        self.assertGreaterEqual(fake_gate_in.take_web_select.call_count, 1)
        self.assertTrue(any(call.args[0] == {"mode": "none"} for call in fake_gate_in.send_select.call_args_list))
        self.assertEqual(mode_runs, [(goal, goal, False)])

    def test_platform_modules_do_not_import_patrol_step(self):
        for rel in ("vb09/flight/preflight.py", "vb09/flight/runner.py", "vb09/flight/safety.py"):
            tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    self.assertFalse(
                        node.module.startswith("vb09.flight.steps"),
                        f"{rel} 不应反向依赖步骤插件 {node.module}",
                    )

    def test_fast_patrol_leg_uses_velocity_feedforward_and_faster_climb(self):
        clock = _StepClock(start=900.0, dt=0.05)
        pos = [0.0, 0.0, 1.5]
        move_calls = []

        class _FFCtx(_FakeCtx):
            def move_sp(self, p, vx_ff=0.0, vy_ff=0.0):
                move_calls.append((p, vx_ff, vy_ff))
                # 模拟飞控在 0.05 s 内朝 setpoint 推进（含速度前馈）
                pos[0] += max(-0.15, min(0.15, (p[0] - pos[0]) * 0.6 + vx_ff * 0.05))
                pos[1] += max(-0.15, min(0.15, (p[1] - pos[1]) * 0.6 + vy_ff * 0.05))
                pos[2] += max(-0.08, min(0.08, (p[2] - pos[2]) * 0.8))
                self.hold(p)

        def nav_est(_now):
            return Estimate(tuple(pos), (0.0, 0.0, 0.0), 0.0, 2.0, True, 0)

        route = {"speed_mps": 2.0, "turn_rate_deg_s": 45.0, "outbound": []}
        step = patrol_step.PatrolObserve(route, reset_count=0, heading=0.0)
        ctx = _FFCtx((0.0, 0.0, 0.0), clock, lambda: (None, float("inf")))
        with patch.object(rospy.Time, "now", side_effect=clock.now), \
                patch.object(patrol_step, "navigation_estimate", side_effect=nav_est):
            step._leg(ctx, (0.0, 0.0, 1.5), (4.0, 0.0, 2.3), "P1")
        self.assertTrue(any(vx > 0.5 for _, vx, _ in move_calls), "快巡逻航段应输出水平速度前馈")
        # 临近航点前速度前馈应已明显衰减，并在到位前切回零速 hold
        self.assertLess(move_calls[-1][1], max(vx for _, vx, _ in move_calls) * 0.5)
        self.assertEqual(ctx.holds[-1], (4.0, 0.0, 2.3))
        # 4 m 水平 + 0.8 m 爬升在 2.0 m/s 下远快于旧 0.3 m/s 竖直爬升（旧逻辑仅爬升就要 >2.7 s + 慢拉绳）
        self.assertLess(clock.t - 900.0, 4.5)

    def test_patrol_outdoor_yaw_swing_and_height_decoupling(self):
        import json
        from vb09.profile import patrol as patrol_profile

        clock = _StepClock(start=950.0, dt=1.0 / 30.0)
        idx = [0]

        def nav_est(_now):
            i = idx[0]
            idx[0] += 1
            # 室外 ±1.5°（总摆动 3.0° <= YAW_SWING_MAX_DEG=4.0°）慢速偏航漂移不应反复重置停留
            yaw = math.radians(1.5 * math.sin(i * 0.08))
            return Estimate((1.0, 0.0, 1.5), (0.05, 0.0, 0.0), yaw, 2.0, True, 0)

        def latest_status():
            return {"t": clock.t, "pose": "ok", "sim": False,
                    "cands": [{"id": 5, "hits": 10, "score": 0.9, "n_st": 5, "age": 0.02}]}, 0.02

        step = patrol_step.PatrolObserve({"speed_mps": 1.0, "turn_rate_deg_s": 30.0, "outbound": []}, 0, 0.0)
        ctx = _FakeCtx((0.0, 0.0, 0.0), clock, latest_status)
        with patch.object(rospy.Time, "now", side_effect=clock.now), \
                patch.object(patrol_step, "navigation_estimate", side_effect=nav_est):
            frames, tracks = step._look(ctx, (1.0, 0.0, 1.5), 0.0, 0.5)
        self.assertGreaterEqual(frames, 12)
        self.assertEqual(tracks, [5])

        # 起飞点 A = 1.5 m 与目标瞄点高度带 [1.8, 3.0] m 不同时应软警告放行，不再硬报错
        cfg = {
            "TARGET_KIND": "reddot", "MISSION_MODE": "dock", "GATE_XY_MAX": 10.0,
            "TELEOP_DZ_MIN": 0.5, "TELEOP_DZ_MAX": 3.5,
            "GATE_Z_MIN_DZ": 1.8, "GATE_Z_MAX_DZ": 3.0,
            "TAKEOFF_HEIGHT": 1.5, "GATE_PRE_VEL_LIM": 1.2, "GATE_YAW_RATE": math.radians(17.2),
        }
        plan_json = json.dumps({"version": 1, "heading_reference": "takeoff_heading",
                                "waypoints": [{"id": "P1", "x_m": 2, "y_m": 0, "z_m": 2.2}]})
        route, warns = patrol_profile.profile_preview(plan_json, cfg, return_warnings=True)
        self.assertEqual(route["height_range_m"], [0.5, 3.5])
        self.assertTrue(any("起飞点 A" in w and "瞄点高度带" in w for w in warns), warns)
        bad_json = json.dumps({"version": 1, "heading_reference": "takeoff_heading",
                               "waypoints": [{"id": "P1", "x_m": 2, "y_m": 0, "z_m": 0.3}]})
        with self.assertRaises(ValueError):
            patrol_profile.profile_preview(bad_json, cfg)


if __name__ == "__main__":
    unittest.main()
